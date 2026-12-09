"""Loopback fake model servers for offline checks (no external network).

Both servers keep time by the input audio they receive (``clock_s`` = samples / input rate), so
they behave the same at any streaming speed. A user utterance is detected with an energy VAD
(RMS >= 800 per frame); 0.5 s of quiet after speech ends the utterance and starts a reply tone.
``?drop_after_s=X`` in the URL makes the server close the connection once the clock passes X.

FakeRealtimeServer  OpenAI-Realtime-like events (session.created / session.update / ...); the reply
                    is sent as audio deltas at 2x real time (faster than playback, like the
                    realtime APIs); user speech during a reply -> input_audio_buffer.speech_started
                    and the rest of the reply is cancelled; conversation.item.truncate is recorded.
FakePcmServer       the reference raw-PCM protocol of adapters/template_adapter.py; streams the
                    reply in real time (one output frame per input frame, low noise when idle) and
                    stops by itself when the user talks over it (no barge-in events).
"""
from __future__ import annotations

import asyncio
import base64
import json
from urllib.parse import parse_qs, urlsplit

import numpy as np
import websockets

LOUD_RMS = 800.0


def tone(dur_s: float, sr: int, f: float = 330.0, amp: int = 6000) -> np.ndarray:
    t = np.arange(int(round(dur_s * sr))) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.int16)


class _Vad:
    def __init__(self, end_quiet_s: float = 0.5) -> None:
        self.speaking = False
        self.quiet_s = 0.0
        self.end_quiet_s = end_quiet_s

    def step(self, pcm: np.ndarray, dur_s: float) -> str | None:
        rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2))) if pcm.size else 0.0
        if rms >= LOUD_RMS:
            self.quiet_s = 0.0
            if not self.speaking:
                self.speaking = True
                return "start"
            return None
        self.quiet_s += dur_s
        if self.speaking and self.quiet_s >= self.end_quiet_s:
            self.speaking = False
            return "end"
        return None


class _BaseServer:
    def __init__(self, *, reply_s: float = 6.0) -> None:
        self.reply_s = reply_s
        self.server = None
        self.port = 0
        self.log: list[dict] = []  # one entry per connection

    async def __aenter__(self):
        self.server = await websockets.serve(self._handler, "127.0.0.1", 0, max_size=32 * 1024 * 1024)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        await self.server.wait_closed()

    @staticmethod
    def _drop_after(ws) -> float | None:
        q = parse_qs(urlsplit(ws.request.path).query)
        return float(q["drop_after_s"][0]) if "drop_after_s" in q else None


class FakeRealtimeServer(_BaseServer):
    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/realtime"

    async def _handler(self, ws) -> None:
        conn = {"sessions": [], "truncates": [], "dropped": False}
        self.log.append(conn)
        drop_after = self._drop_after(ws)
        in_sr = 24000
        out_sr = 24000
        clock = 0.0
        vad = _Vad()
        n_resp = 0
        reply: dict | None = None  # {"item": str, "resp": str, "pcm": np.ndarray, "pos": int}
        await ws.send(json.dumps({"type": "session.created", "session": {}}))
        try:
            async for raw in ws:
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "session.update":
                    sess = msg.get("session") or {}
                    conn["sessions"].append(sess)
                    fmt = ((sess.get("audio") or {}).get("input") or {}).get("format") or {}
                    in_sr = int(fmt.get("rate") or in_sr)
                    ofmt = ((sess.get("audio") or {}).get("output") or {}).get("format") or {}
                    out_sr = int(ofmt.get("rate") or out_sr)
                    await ws.send(json.dumps({"type": "session.updated", "session": sess}))
                elif kind == "conversation.item.truncate":
                    conn["truncates"].append(msg)
                    await ws.send(json.dumps({"type": "conversation.item.truncated",
                                              "item_id": msg.get("item_id"),
                                              "audio_end_ms": msg.get("audio_end_ms")}))
                elif kind == "input_audio_buffer.append":
                    pcm = np.frombuffer(base64.b64decode(msg.get("audio") or ""), dtype=np.int16)
                    dur = len(pcm) / in_sr
                    clock += dur
                    if drop_after is not None and clock >= drop_after:
                        conn["dropped"] = True
                        await ws.close()
                        return
                    ev = vad.step(pcm, dur)
                    if ev == "start":
                        await ws.send(json.dumps({"type": "input_audio_buffer.speech_started",
                                                  "audio_start_ms": int(clock * 1000)}))
                        if reply is not None:  # barge-in: the server cancels the response
                            await ws.send(json.dumps({"type": "response.done",
                                                      "response": {"id": reply["resp"],
                                                                   "status": "cancelled"}}))
                            reply = None
                    elif ev == "end":
                        await ws.send(json.dumps({"type": "input_audio_buffer.speech_stopped",
                                                  "audio_end_ms": int(clock * 1000)}))
                        n_resp += 1
                        reply = {"item": f"item_{n_resp}", "resp": f"resp_{n_resp}",
                                 "pcm": tone(self.reply_s, out_sr), "pos": 0}
                        await ws.send(json.dumps({"type": "response.created",
                                                  "response": {"id": reply["resp"]}}))
                        await ws.send(json.dumps({"type": "response.output_audio_transcript.delta",
                                                  "response_id": reply["resp"],
                                                  "item_id": reply["item"],
                                                  "delta": f"reply {n_resp} "}))
                    if reply is not None:  # 2x real time
                        n = int(round(2 * dur * out_sr))
                        piece = reply["pcm"][reply["pos"]: reply["pos"] + n]
                        reply["pos"] += n
                        if piece.size:
                            await ws.send(json.dumps({
                                "type": "response.output_audio.delta", "response_id": reply["resp"],
                                "item_id": reply["item"], "output_index": 0, "content_index": 0,
                                "delta": base64.b64encode(piece.tobytes()).decode("ascii")}))
                        if reply["pos"] >= len(reply["pcm"]):
                            await ws.send(json.dumps({"type": "response.done",
                                                      "response": {"id": reply["resp"],
                                                                   "status": "completed"}}))
                            reply = None
        except websockets.ConnectionClosed:
            pass


class FakePcmServer(_BaseServer):
    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/duplex"

    async def _handler(self, ws) -> None:
        conn = {"system_prompts": [], "interrupted": [], "dropped": False}
        self.log.append(conn)
        drop_after = self._drop_after(ws)
        in_sr, out_sr = 16000, 24000
        clock = 0.0
        vad = _Vad()
        reply: np.ndarray | None = None
        pos = 0
        rng = np.random.default_rng(0)
        try:
            async for msg in ws:
                if isinstance(msg, str):
                    ev = json.loads(msg)
                    if ev.get("type") == "session.start":
                        conn["system_prompts"].append(ev.get("system_prompt"))
                        in_sr = int(ev.get("input_sample_rate") or in_sr)
                        out_sr = int(ev.get("output_sample_rate") or out_sr)
                        await ws.send(json.dumps({"type": "session.ready"}))
                    elif ev.get("type") == "playback.interrupted":
                        conn["interrupted"].append(ev)
                    continue
                pcm = np.frombuffer(msg, dtype=np.int16)
                dur = len(pcm) / in_sr
                clock += dur
                if drop_after is not None and clock >= drop_after:
                    conn["dropped"] = True
                    await ws.close()
                    return
                v = vad.step(pcm, dur)
                if v == "start" and reply is not None:
                    reply = None  # the model yields by itself
                elif v == "end":
                    reply, pos = tone(self.reply_s, out_sr), 0
                    await ws.send(json.dumps({"type": "transcript", "text": "reply"}))
                n = int(round(dur * out_sr))
                if reply is not None:
                    frame = reply[pos: pos + n]
                    pos += n
                    if pos >= len(reply):
                        reply = None
                else:
                    frame = rng.normal(0, 30, n).astype(np.int16)  # continuous low-level output
                await ws.send(frame.tobytes())
        except websockets.ConnectionClosed:
            pass
