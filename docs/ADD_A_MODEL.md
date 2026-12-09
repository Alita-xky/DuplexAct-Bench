# Adding your model

You need: the repository and `pip install -r requirements.txt`, the data in `./data` (and the
annotation files in `./annotations` if you want BAS), your model reachable over a network
connection, and about an hour. You do not need to change any file of the benchmark.

## How a trial runs (what your model sees)

1. `start_session(profile)` - one session per trial. `profile` is the Pre-session profile text for
   Pre-session trials and `None` otherwise.
2. The recorder streams the trial's user audio: **16 kHz, 16-bit PCM, mono, 80 ms chunks, at real
   time** (`send_input`). After the audio ends it keeps streaming low-level noise while the agent
   may still talk.
3. After every chunk it calls `drain_output()` and places the returned audio on the session clock
   at the moment it arrives (contiguous while earlier audio is still playing, at its arrival time
   after a pause).
4. The session ends **18 s after the agent's last audio, or after 18 s of quiet** following the user
   audio (cap 90 s). Agent Backchannel trials use the `*_bc_noidle` variant of a config: the
   session ends with the user audio (cap 70 s).
5. `end_session()`; the recorder writes `user_input.wav`, `agent_output.wav`, `mixture.wav` (one
   16 kHz timeline) and `session_meta.json`.

`session_meta.json` records: trial id, scenario, language, stream mode (continuous / Agent
Interruption cutoff / User Interruption keyword two-phase), session settings, why the session
ended (`early_stop_reason`), the keyword barge-in start and trigger (`phase2_*`, `anchor_hit`),
the playback model (`arrival_clock_v2`, gap tolerance) and every barge-in event (time, dropped
audio, what the adapter did), the model transcript (`agent_model_transcript`) and the adapter name.

In-session and No-explicit instructions are **spoken in the user audio**. Never send the trial's
text instruction to the model; there is no text channel during a trial.

**System prompt.** On trials without a profile, send exactly the generic instruction used for all
systems: "You are a helpful voice assistant. Respond naturally and concisely to the user's speech."
On Pre-session trials, send the trial's profile instead (it is passed to `start_session`). Do not
add your own system prompt, persona or extra instructions; results are only comparable when every
system gets the same prompt. If your model cannot take a system prompt, run it without one and say
so when you report results.

## Option A - OpenAI-Realtime-compatible endpoint (config only)

If your server speaks the OpenAI Realtime WebSocket protocol (`session.update`,
`input_audio_buffer.append`, `response.output_audio.delta` or `response.audio.delta`, ...):

```bash
cp configs/examples/openai_realtime_compat.example.yaml configs/my_model.yaml
cp configs/examples/your_model.env.example configs/my_model.env.local   # export MY_MODEL_API_KEY=...
```

Edit the `model:` section: `url`, `model`, `api_key_env`, `auth_style` (`bearer`, `header`,
`query`, `none`), `session_schema` (`ga` for the current OpenAI session format, `beta` for the
older `modalities` / `input_audio_format` format), input / output sample rates, `turn_detection`
(dict sent as is, or `null`), `voice`, `session_extra`, `supports_truncate`,
`barge_in_event_types`. Set `eval.model_name` (the results folder). The config must be inside
`configs/` (trial audio paths are resolved against the repository root).

Barge-in: if your server sends audio faster than real time, keep
`barge_in_event_types: [input_audio_buffer.speech_started]`: when the server reports the user
started speaking, the recorder drops the agent audio that had not been played yet and the
adapter sends `conversation.item.truncate` (if `supports_truncate`). For a full-duplex model that
keeps generating and decides itself whether to stop, use `barge_in_event_types: []`.

## Option B - your own protocol (adapter class, no change to our code)

1. Copy `fd_benchmark/adapters/template_adapter.py` into your own package or folder and adapt the
   parts marked `ADAPT` (connection, how the system prompt is sent, input / output frame format).
   As shipped it is a working client for a small raw-PCM-over-WebSocket protocol (documented at the
   top of the file); `tests/fakes/fake_servers.py:FakePcmServer` is a server for it.
2. Point a config at it:

   ```yaml
   adapter:
     type: "my_team.my_adapter:MyDuplexAdapter"   # importable: export PYTHONPATH=/path/to/my_team_parent
     # or: type: "/abs/or/relative/path/my_adapter.py:MyDuplexAdapter"
   model:                                       # keyword arguments of MyDuplexAdapter(...)
     url: ws://127.0.0.1:9000/duplex
   ```

   The class is constructed with the `model:` section (a `type` key in it is dropped) plus the
   top-level `sample_rate` (16000, the recorder rate) and `chunk_ms` (80, unless the model section
   sets it). See `configs/examples/template_adapter.example.yaml`.

### Rules for adapters

| Method | Rule |
|---|---|
| `async start_session(profile=None)` | connect and configure; `profile` only on Pre-session trials; raise if the session cannot start |
| `async send_input(chunk)` | `chunk.pcm` is 16 kHz PCM16 (80 ms), forward right away (resample if needed); raise if the connection is gone |
| `async drain_output()` | return the audio received since the last call as `AudioChunk(pcm=<int16 bytes>, sample_rate=16000, t_ms=0)`; **resample to 16 kHz**; never pad silence, never time-stamp (the recorder places audio); **raise** if the connection dropped |
| `async end_session()` | close the connection |
| `get_agent_transcript()` (optional) | the model's text so far; lets User Interruption keyword trials start the barge-in when the agent says the keyword (otherwise it starts 25 s after the user audio) |
| `pop_barge_in_events()`, `async on_playback_interrupted(played_total_samples=...)` (optional) | only for servers that send audio faster than real time: report "user started speaking" events; the recorder then removes unplayed audio and tells you how much was played |
| `async force_disconnect()` (optional) | test hook used by `check_adapter.py` |
| `name` | short name, stored in `session_meta.json` |

A dropped connection must make the trial **fail** (it is retried by the batch scripts), never be
recorded as silence: silence would be scored as Active Silence success.

## 1. Check the adapter

```bash
python3 scripts/check_adapter.py --offline                          # framework self-test, no network
python3 scripts/check_adapter.py --config configs/my_model.yaml     # about 3 min against your model
```

The live check runs four short probes through the normal recorder (a spoken request with a
Pre-session profile; request + 12 s pause + second utterance; a user barge-in while the agent
talks; a connection dropped after 3 s) and prints PASS / FAIL / WARN / N/A for: session starts and
ends, output is 16 kHz PCM16, agent answers, timeline keeps pauses, barge-in handled, lost
connection fails the trial. The probe audio is a User Interruption trial from `data/`
(`--prompt-wav`, `--second-wav` to use your own 16 kHz files). Fix every FAIL before a full run.
Details per probe: `.cache/check_adapter/<config>/check_report.json`.

## 2. Run a small subset

```bash
mkdir -p .cache
python3 scripts/make_trial_list.py --per-subset 2 --lang en --exclude-behaviours backchannel_user > .cache/my_subset.txt
python3 scripts/make_trial_list.py --per-subset 2 --lang en --behaviours backchannel_user > .cache/my_subset_bc.txt
scripts/batch_model_from_list.sh scripts/run_trial.sh configs/my_model.yaml .cache/my_subset.txt my_model_subset
scripts/batch_model_from_list.sh scripts/run_trial.sh configs/my_model_bc_noidle.yaml .cache/my_subset_bc.txt my_model_bc
```

For Agent Backchannel make `configs/my_model_bc_noidle.yaml` from your config with
`tail_wait_s: 0`, `post_wav_idle_s: 0`, `agent_silence_hang_s: 0`, `max_session_s: 70` (same
`eval.model_name`). Listen to a few `mixture.wav` files before the full run.

## 3. Score

Follow [Computing the tables for a new system](PIPELINE.md#computing-the-tables-for-a-new-system)
with `M` = your `eval.model_name`. The nine steps give your system's Table 2 row (BCR of every
behaviour and condition) and Table 3 row (Content, latency L, BAS). Scoring needs a GPT-4o API key,
an ASR server and AnyAudio-Judge-7B (see the README, section Scoring).
