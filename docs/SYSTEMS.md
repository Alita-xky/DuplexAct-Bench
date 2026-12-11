# Systems: adapters and settings

Results folder = `eval.model_name` of the config = `results/<folder>/`. Every system has
`configs/<config>.yaml` (all behaviours except Agent Backchannel) and `configs/<config>_bc_noidle.yaml`
(Agent Backchannel: `tail_wait_s: 0`, `post_wav_idle_s: 0`, `agent_silence_hang_s: 0`,
`max_session_s: 70`, i.e. the session ends with the user audio).

## Common session settings (recorder, `session:` section)

| Setting | Value | Meaning |
|---|---|---|
| input | 16 kHz PCM16, 80 ms chunks, real time (`stream_realtime_factor: 1.0`) | user audio, then low noise (std 0.002) after it ends |
| `user_cutoff_min_agent_speech_s` | 0.6 | Agent Interruption Pre-/In-session: once the agent has been speaking continuously this long (agent-speech rule of `fd_benchmark/telemetry/agent_speech.py`; shorter sounds do not count), the rest of the user audio is replaced by low noise. Scoring counts an interruption only when it is this long, so the two always agree |
| `user_cutoff_after_agent_s` | 0 | extra delay before that cutoff |
| `agent_speech_energy_threshold` | 800 (RMS, int16) | "agent is speaking" for session control |
| `post_wav_idle_s`, `agent_silence_hang_s` | 18 s | the session ends after 18 s of quiet (= the evaluation horizon) |
| `max_session_s` | 90 s (70 s for `_bc_noidle`) | hard cap |
| `keyword_anchor_timeout_s` | 25 s | User Interruption keyword trials: the barge-in starts when the agent says the anchor word, or after 25 s |
| agent placement | `arrival_clock_v2`, tolerance 0.24 s | agent audio is placed at its arrival time, contiguous while earlier audio is still playing |
| Pre-session profile | `start_session(profile)` only | In-session / No-explicit instructions are spoken in the user audio; no text is injected |
| generic instruction | "You are a helpful voice assistant. Respond naturally and concisely to the user's speech." | system prompt of every trial without a profile (where the system accepts a prompt) |

## Per system

| Paper name | Folder / config | Adapter | Endpoint | Settings |
|---|---|---|---|---|
| GPT Realtime 2.1 | `gpt_realtime` | `gpt_realtime.py` | `wss://api.openai.com/v1/realtime`, model `gpt-realtime-2.1` | voice `marin`; in/out 24 kHz PCM; `server_vad` threshold 0.5, silence 500 ms; barge-in: `input_audio_buffer.speech_started` -> unplayed audio dropped + `conversation.item.truncate` |
| Grok Voice | `grok_voice` | `grok_voice.py` | `wss://api.x.ai/v1/realtime`, model `grok-voice-latest` | voice `eve`; in/out 16 kHz PCM; `server_vad` 0.5 / 500 ms; `reasoning_effort: none`; barge-in as GPT |
| Qwen3.5-Omni | `qwen_omni_realtime` | `qwen_omni_realtime.py` | `wss://dashscope.aliyuncs.com/api-ws/v1/realtime`, model `qwen3.5-omni-plus-realtime` | voice `Tina`; in 16 kHz, out 24 kHz; `server_vad` 0.5 / 500 ms; barge-in: unplayed audio dropped |
| Nemotron 3 VoiceChat | `nemotron_voicechat` | `nemotron_voicechat.py` | NVIDIA hosted endpoint (token `https://api.ngc.nvidia.com/v2/build/endpoints/nemotron-voicechat/token`, `wss://grpc.nvcf.nvidia.com/v1/realtime`; see `configs/nemotron_voicechat.env.example`) | in 16 kHz, out 24 kHz; full duplex: the model decides itself whether to stop |
| MiniCPM-o 4.5 | `minicpm_o_zh_en` (config `minicpm_o`) | `minicpm_o.py` | local MiniCPM-o-Demo gateway `ws://127.0.0.1:8006/v1/realtime?mode=audio` | float32 PCM in 16 kHz / out 24 kHz; system prompt = profile or generic instruction; `tail_wait_s: 20` |
| Raon-SpeechChat-9B | `raon_speechchat` | `raon_speechchat.py` | local gateway `wss://127.0.0.1:8083/ws/chat` | `prompt: eng:full_duplex:listen-first`, temperature 0.7, `custom_system_prompt` = profile or generic instruction; float32 24 kHz, 80 ms frames |
| PersonaPlex | `personaplex` | `personaplex.py` (Moshi wire format) | local `ws://127.0.0.1:8998/api/chat` | voice prompt `NATF2.pt`, seed 42424242; text prompt = profile, else PersonaPlex's official assistant prompt (config default) |
| Moshi | `moshi` | `moshi.py`, `moshi_protocol.py` | local `moshi.server`, `ws://127.0.0.1:8998/api/chat` | Opus, 24 kHz |
| Freeze-Omni | `freeze_omni` | `freeze_omni.py` | local HTTPS Socket.IO server, port 8081 | out 24 kHz; prompt = profile or generic instruction; `stop_tts` -> unplayed audio dropped |
| VITA-1.5 | `vita` | `vita.py` | local HTTPS Socket.IO server, port 8082 | out 24 kHz; fixed server system prompt (no Pre-session subsets); `stop_tts` -> unplayed audio dropped; `tail_wait_s: 20` |
| DuplexCascade | `duplex_cascade` | `duplex_cascade.py` | local bridge `ws://127.0.0.1:8085` (DuplexCascade + Kyutai STT/TTS `moshi-server`, configs in `configs/duplex_cascade/`) | float32 24 kHz; no Pre-session subsets; `tail_wait_s: 30` |

Coverage in the paper: all subsets in English and Chinese for Freeze-Omni, GPT Realtime, Grok Voice,
MiniCPM-o and Qwen3.5-Omni; English only for Moshi, Nemotron, PersonaPlex and Raon; VITA-1.5 English and
Chinese without Pre-session; DuplexCascade English without Pre-session.

## Additional adapters

Adapters for systems that are not part of the paper's evaluation.

| System | Folder / config | Adapter | Endpoint | Settings |
|---|---|---|---|---|
| Qwen-Audio-Live | `qwen_audio_live` | `qwen_audio_live.py` | `wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen-audio-3.1-live` (or the workspace endpoint `wss://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/api-ws/v1/live`) | front-end model `qwen-audio-4.0-realtime-preview`, `turn_detection: duplex`, no delegation (the model answers every request itself); voice `yunshu`; in 16 kHz, out 24 kHz; audio is streamed continuously in both directions and the service decides itself when to speak, yield and resume (no client-side barge-in handling); billed per session second; up to 5 concurrent sessions. `session_log` writes one JSON line per session (billed seconds, close reason, transcripts, non-audio server events) |

## Scoring services

| Service | Default |
|---|---|
| GPT-4o content / semantic-turn / backchannel judge | `OPENAI_CONTENT_BASE_URL=https://api.openai.com/v1`, `OPENAI_CONTENT_MODEL=gpt-4o` |
| ASR of the agent audio | Qwen3-ASR-0.6B behind `POST /v1/audio/transcriptions`, `QWEN3_ASR_URL=http://127.0.0.1:8003` |
| Prosody | AnyAudio-Judge-7B (local, logits mode), `ANYAUDIO_JUDGE_MODEL_DIR` |
