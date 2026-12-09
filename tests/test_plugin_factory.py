"""factory.build_adapter: "module:Class" plug-ins, the openai_realtime_compat adapter, and the
built-in adapter types (must be built exactly as before from the paper configs)."""
from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from fd_benchmark.adapters.factory import build_adapter
from fd_benchmark.pipeline import load_config
from tests._util import ROOT

SCRIPTED = "tests.fakes.fake_adapters:ScriptedAdapter"
COMPAT = "fd_benchmark.adapters.openai_realtime_compat:OpenAIRealtimeCompatAdapter"

PAPER = {
    "gpt_realtime": "GPTRealtimeAdapter", "grok_voice": "GrokVoiceAdapter",
    "qwen_omni_realtime": "QwenOmniRealtimeAdapter", "nemotron_voicechat": "NemotronVoiceChatAdapter",
    "minicpm_o": "MiniCPMOAdapter", "raon_speechchat": "RaonSpeechChatAdapter",
    "personaplex": "PersonaPlexAdapter", "moshi": "MoshiAdapter", "freeze_omni": "FreezeOmniAdapter",
    "vita": "VITAAdapter", "duplex_cascade": "DuplexCascadeAdapter",
}


def cfg(adapter_type, model=None, nested=None, **top):
    c = {"sample_rate": 16000, "chunk_ms": 80, "adapter": {"type": adapter_type}, **top}
    if model is not None:
        c["model"] = model
    if nested is not None:
        c["adapter"]["model"] = nested
    return c


class PluginTests(unittest.TestCase):
    def test_module_class_form(self):
        a = build_adapter(cfg(SCRIPTED, {"type": "ignored", "reply_s": 1.5}))
        self.assertEqual(type(a).__name__, "ScriptedAdapter")
        self.assertEqual((a.reply_s, a.sample_rate, a.chunk_ms), (1.5, 16000, 80))

    def test_nested_model_section_and_chunk_override(self):
        a = build_adapter(cfg(SCRIPTED, nested={"reply_s": 2.0, "chunk_ms": 40}))
        self.assertEqual((a.reply_s, a.chunk_ms), (2.0, 40))
        with self.assertRaises(ValueError):
            build_adapter(cfg(SCRIPTED, model={}, nested={}))

    def test_file_path_form(self):
        a = build_adapter(cfg(str(ROOT / "tests/fakes/fake_adapters.py") + ":ScriptedAdapter", {}))
        self.assertEqual(type(a).__name__, "ScriptedAdapter")

    def test_sample_rate_is_the_recorder_rate(self):
        with self.assertRaises(ValueError):
            build_adapter(cfg(SCRIPTED, {"sample_rate": 24000}))

    def test_missing_or_sync_methods_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_adapter.py"
            p.write_text(textwrap.dedent("""
                class NoDrain:
                    def __init__(self, **kw): pass
                    async def start_session(self, profile=None): pass
                    async def send_input(self, chunk): pass
                    async def end_session(self): pass
                class SyncDrain(NoDrain):
                    def drain_output(self): return []
            """))
            with self.assertRaisesRegex(TypeError, "drain_output"):
                build_adapter(cfg(f"{p}:NoDrain", {}))
            with self.assertRaisesRegex(TypeError, "async def"):
                build_adapter(cfg(f"{p}:SyncDrain", {}))

    def test_bad_spec(self):
        with self.assertRaises(ImportError):
            build_adapter(cfg("tests.fakes.fake_adapters:Nope", {}))


class CompatAdapterTests(unittest.TestCase):
    def test_alias_and_ga_session(self):
        a = build_adapter(cfg("openai_realtime_compat",
                              {"url": "wss://example.invalid/v1/realtime", "model": "m1",
                               "voice": "v1", "api_key_env": "UNSET_KEY_FOR_TEST",
                               "session_extra": {"audio": {"input": {"noise_reduction": None}}}}))
        self.assertEqual(type(a).__name__, "OpenAIRealtimeCompatAdapter")
        s = a.build_session()
        self.assertEqual(s["type"], "realtime")
        self.assertEqual(s["audio"]["input"]["format"], {"type": "audio/pcm", "rate": 24000})
        self.assertEqual(s["audio"]["input"]["turn_detection"],
                         {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 500})
        self.assertIn("noise_reduction", s["audio"]["input"])
        self.assertEqual(s["audio"]["output"]["voice"], "v1")
        self.assertTrue(s["instructions"].startswith("You are a helpful voice assistant."))
        self.assertIn("model=m1", a.ws_url)

    def test_beta_session_turn_detection_off_and_flags(self):
        a = build_adapter(cfg(COMPAT, {"url": "wss://x.invalid/rt?foo=1", "session_schema": "beta",
                                       "turn_detection": None, "supports_truncate": False,
                                       "barge_in_event_types": [], "auth_style": "query",
                                       "api_key": "k", "auth_query_param": "token",
                                       "input_audio_format": "pcm16"}))
        s = a.build_session()
        self.assertEqual((s["input_audio_format"], s["turn_detection"]), ("pcm16", None))
        self.assertEqual(s["modalities"], ["text", "audio"])
        self.assertFalse(a._supports_truncate)
        self.assertEqual(a._barge_in_event_types, frozenset())
        self.assertIn("foo=1", a.ws_url)
        self.assertIn("token=k", a.ws_url)

    def test_only_pcm(self):
        with self.assertRaises(ValueError):
            build_adapter(cfg(COMPAT, {"url": "wss://x.invalid", "output_audio_format": "g711_ulaw"}))


class BuiltinAdapterTests(unittest.TestCase):
    def test_paper_configs_build_the_same_adapters(self):
        for system, cls in PAPER.items():
            for suffix in ("", "_bc_noidle"):
                with self.subTest(config=system + suffix):
                    try:
                        a = build_adapter(load_config(ROOT / "configs" / f"{system}{suffix}.yaml"))
                    except ImportError as exc:  # optional client library not installed
                        self.skipTest(f"{system}: {exc}")
                    self.assertEqual(type(a).__name__, cls)

    def test_dummy_default(self):
        self.assertEqual(type(build_adapter({"adapter": {"type": "dummy"}})).__name__, "DummyAdapter")


if __name__ == "__main__":
    unittest.main()
