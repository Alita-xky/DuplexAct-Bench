# DuplexAct-Bench

**Broadening full-duplex speech evaluation toward proactive interaction across diverse behavioral requirements**

[Paper (arXiv 2609.39446)](https://arxiv.org/abs/2609.39446) ·
[Project page](https://alitaxky.icu/DuplexAct-Bench/) ·
[Dataset (Hugging Face)](https://huggingface.co/datasets/KeyueXing/DuplexAct-Bench)

DuplexAct-Bench tests whether a full-duplex speech-to-speech system **acts at the right moment**,
not only whether it says the right thing. Each trial streams prepared user audio into the system in
real time, records what the system says and when, and scores the response for Timing and Content.

## Overview

Six behaviours, in English and Chinese, each specified in up to three ways:
**Pre-session** (a profile given before the session), **In-session** (a spoken instruction inside
the user audio) and **No-explicit** (no instruction; the behaviour must be inferred from context).

| Behaviour | Folder | What the system should do |
|---|---|---|
| Agent Interruption | `interrupt_user` | cut in on the user at the right point (e.g. a false claim, an alarm) |
| Agent Backchannel | `backchannel_user` | give short listener responses ("mm-hm") at the right places |
| User Interruption | `interrupted_by_user` | stop when the user barges in, then address the interruption |
| Interruption Resistance | `not_interrupted_by_user` | keep its own activity going when the user talks over it (e.g. interpreting, singing along) |
| Active Silence | `active_silence` | stay silent when asked to |
| Proactive Initiation | `proactive_initiate` | speak first when the situation calls for it |

Metrics: **BCR** (Behavioural Correctness Rate: Timing success and Content >= 2.5),
**Content** (0-5: GPT-4o transcript score 0-4 + prosody 0-1), **latency L**, and the
**Backchannel Alignment Score (BAS)**. See [docs/METRICS.md](docs/METRICS.md).

## Installation

```bash
git clone https://github.com/Alita-xky/DuplexAct-Bench.git
cd DuplexAct-Bench
python3 -m venv .venv && . .venv/bin/activate      # Python >= 3.10
pip install -r requirements.txt
python3 scripts/check_adapter.py --offline        # self-test, no network needed
```

## Data

The user-side trial data is on Hugging Face. Download it into the repository root:

```bash
pip install -U huggingface_hub
hf download KeyueXing/DuplexAct-Bench --repo-type dataset --local-dir . \
    --include "data/**" --include "annotations/**" --include "trials.jsonl"
```

```
data/<behaviour>/<subset>/trials/<trial_id>.json   trial manifest (condition, profile, audio paths,
                                                   event markers, ground truth)
data/<behaviour>/<subset>/audio/*.wav              user audio, 16 kHz mono PCM16
data/<behaviour>/<subset>/vad_windows/*.json       user speech segments
annotations/                                       backchannel reference used by BAS
trials.jsonl                                       index of all trials
```

`<subset>` is the condition (`pre_session`, `in_session`, `no_explicit`, ...), with `_en` for
English. User Interruption **keyword** trials have two audio files: the request
(`user_audio_path`) and the barge-in (`interrupt_utterance_audio_path`), which the runner injects
when the agent says the anchor word.

## Quick start

Run one trial with GPT Realtime:

```bash
cp configs/gpt_realtime.env.example configs/gpt_realtime.env.local   # add your API key
python3 -m fd_benchmark.cli --config configs/gpt_realtime.yaml \
    --trial data/interrupted_by_user/keyword_en/trials/keyword_007_en.json --record-only
```

Run a list of trials:

```bash
mkdir -p .cache
python3 scripts/make_trial_list.py --lang en --exclude-behaviours backchannel_user > .cache/list.txt
scripts/batch_model_from_list.sh scripts/run_trial.sh configs/gpt_realtime.yaml .cache/list.txt gpt_en
```

Each trial writes `results/<model>/<behaviour>/<subset>/<trial_id>/` with `user_input.wav`,
`agent_output.wav`, `mixture.wav` (one shared 16 kHz timeline), `session_meta.json`,
`telemetry.json` and `scores.json`. Agent Backchannel trials use the `*_bc_noidle` config of a
system (the session ends with the user audio).

Locally deployed systems need their model server running first; see
[docs/SYSTEMS.md](docs/SYSTEMS.md) and the `scripts/install_*`, `scripts/download_*` and
`scripts/start_*_server.sh` scripts (machine paths in `configs/paths.env`, all overridable from the
environment).

## Evaluate your own model

No change to the benchmark code is needed:

* **OpenAI-Realtime-compatible endpoint:** write a config with
  `adapter.type: openai_realtime_compat` (start from `configs/examples/openai_realtime_compat.example.yaml`).
* **Any other protocol:** write an adapter class from `fd_benchmark/adapters/template_adapter.py`
  in your own package and point the config at it: `adapter.type: "your_package.module:YourAdapter"`.

Then check the integration and run:

```bash
python3 scripts/check_adapter.py --config configs/your_model.yaml
```

The check streams a few probe trials through the normal recorder and reports whether the session
starts and ends cleanly, the output format is right, pauses are kept on the timeline, barge-in is
handled and a lost connection fails the trial. Full guide: [docs/ADD_A_MODEL.md](docs/ADD_A_MODEL.md).

## Scoring

Scoring runs over `results/` in batch steps: agent transcripts (ASR), GPT-4o content judge,
AnyAudio-Judge-7B prosody, semantic onset, success rules, then aggregation into the paper's
tables. [docs/PIPELINE.md](docs/PIPELINE.md) lists every step in order with its command, inputs
and outputs. The last step, `python3 scripts/write_results.py --models <model>`, writes the
results: `results/<model>/results.jsonl` (one record per trial with the final verdicts under the
current rules) and `results/<model>/summary.json`; `scores.json` is the pipeline's working file.
Requirements:

* an OpenAI API key for GPT-4o (`configs/content_eval_openai.env.local`);
* an ASR server with `POST /v1/audio/transcriptions` at `QWEN3_ASR_URL`: `scripts/start_qwen3_asr.sh`
  starts the reference one (Qwen3-ASR-0.6B, `scripts/qwen3_asr_server.py`);
* AnyAudio-Judge-7B on a GPU: code from https://github.com/CuCl-2/AnyAudio-Judge
  (`ANYAUDIO_JUDGE_ROOT`), weights `cucl2/AnyAudio-Judge-7B` (`ANYAUDIO_JUDGE_MODEL_DIR`).

## Supported systems

| System | Config | Access |
|---|---|---|
| GPT Realtime | `gpt_realtime` | OpenAI Realtime API |
| Grok Voice | `grok_voice` | xAI Realtime API |
| Qwen3.5-Omni | `qwen_omni_realtime` | DashScope Realtime API |
| Nemotron 3 VoiceChat | `nemotron_voicechat` | NVIDIA hosted endpoint |
| MiniCPM-o 4.5 | `minicpm_o` | local |
| Raon-SpeechChat-9B | `raon_speechchat` | local |
| PersonaPlex | `personaplex` | local |
| Moshi | `moshi` | local |
| Freeze-Omni | `freeze_omni` | local |
| VITA-1.5 | `vita` | local |
| DuplexCascade | `duplex_cascade` | local |
| Qwen-Audio-Live (`qwen-audio-4.0-realtime-preview`)* | `qwen_audio_live` | DashScope Qwen-Audio-Live |

\* Not part of the paper's evaluation.

Session settings and per-system details: [docs/SYSTEMS.md](docs/SYSTEMS.md).

## Repository layout

```
fd_benchmark/   runner: cli, pipeline, recorder (recording.py), adapters/, scoring/, telemetry/, services/
scripts/        server / install scripts, batch runners, scoring and aggregation steps, check_adapter.py
configs/        one config per system (+ *_bc_noidle for Agent Backchannel), env templates, examples/
tests/          offline tests: python3 -m unittest discover -s tests -t .
docs/           METRICS, PIPELINE, ADD_A_MODEL, SYSTEMS
```

## Citation

```bibtex
@article{xing2026duplexact,
  title   = {DuplexAct-Bench: Broadening Full-Duplex Speech Evaluation toward Proactive Interaction across Diverse Behavioral Requirements},
  author  = {Xing, Keyue and Ding, Wentao and Wang, Mengmeng and Tu, Wenming and Zheng, Zilong and Kang, Yipeng},
  journal = {arXiv preprint arXiv:2609.39446},
  year    = {2026}
}
```

## License

Code: [MIT](LICENSE). Data: CC BY-NC-SA 4.0 (see the dataset card).

## Acknowledgements

We thank the authors of [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench),
of the evaluated systems, and of otoSpeech, GTSinger and ESC-50.
