# Pipeline: from trial audio to the tables

Every step in run order. Commands are run from the repository root. `M` = a results folder name
(`eval.model_name` of the config, e.g. `gpt_realtime`, `grok_voice`, `qwen_omni_realtime`,
`nemotron_voicechat`, `minicpm_o_zh_en`, `raon_speechchat`, `personaplex`, `moshi`, `freeze_omni`,
`vita`, `duplex_cascade`). Most scoring scripts take `--models`; their defaults are the systems of
the paper. Steps that call GPT-4o read `configs/content_eval_openai.env.local` (`OPENAI_API_KEY`,
`OPENAI_CONTENT_BASE_URL`, default `https://api.openai.com/v1`, `OPENAI_CONTENT_MODEL`, default
`gpt-4o`).

Per-trial outputs live in `results/M/<behaviour>/<subset>/<trial>/`; most steps merge their field
into that trial's `scores.json` and skip trials that already have it unless `--force` is given.

Wherever a step needs to know when the agent is speaking (telemetry, timing, stop/resume,
silence, latency, backchannel segments), it uses one rule,
[`fd_benchmark/telemetry/agent_speech.py`](../fd_benchmark/telemetry/agent_speech.py): 30 ms
frames with RMS >= 400 (int16), pauses up to 150 ms bridged, segments of at least 120 ms. Cached
segment lists record this rule and are rebuilt from the audio when they were made under another.

For a new system, the short version is the table in
[Computing the tables for a new system](#computing-the-tables-for-a-new-system).

### Scoring services

Two local services are needed besides the GPT-4o API.

* **ASR server** (agent transcripts, steps 2, 5a, 7). The paper used Qwen3-ASR-0.6B
  (`Qwen/Qwen3-ASR-0.6B`). Any ASR works that offers this HTTP interface at `QWEN3_ASR_URL`
  (default `http://127.0.0.1:8003`):
  * `GET /health` answers 200;
  * `POST /v1/audio/transcriptions` takes a multipart field `file` (16 kHz mono 16-bit wav) and
    a form field `language` (`en` or `zh`), and returns JSON `{"text": "<transcript>"}`.

  `scripts/qwen3_asr_server.py` is such a service: Qwen3-ASR-0.6B (`Qwen/Qwen3-ASR-0.6B-hf`)
  through transformers (a release that includes `Qwen3ASRForConditionalGeneration`, plus
  `fastapi`, `uvicorn`, `python-multipart`); long recordings are cut at quiet frames into pieces
  of at most 28 s; the language is detected by the model (the `language` field is a hint used
  only with `ASR_FORCE_LANGUAGE=1`), so an answer in the other language is transcribed as spoken.
  `scripts/start_qwen3_asr.sh` starts it in the background on card `ASR_GPU`
  (CUDA or Ascend; Python from `ASR_PY`, else `FD_PY`, else `python3`; local weights via
  `ASR_LOCAL_DIR`), or starts `$QWEN3_ASR_DIR/server.py` with its `.venv` when that exists.
* **AnyAudio-Judge-7B** (prosody part of Content, step 4): the `anyaudio_judge` package must be
  importable (installed, or a checkout of https://github.com/CuCl-2/AnyAudio-Judge at
  `ANYAUDIO_JUDGE_ROOT`), with the weights `cucl2/AnyAudio-Judge-7B` in `ANYAUDIO_JUDGE_MODEL_DIR`;
  one GPU.

Judge calls that fail (network, rate limit, unparsable answer) are retried and, if they still
fail, recorded with an error and redone on the next run; they never count as a judged result.

## Where the results are

After the last step, `scripts/write_results.py` writes the results: `results/<model>/results.jsonl`
(one record per trial: valid, Timing pass and L, Content parts and pass, BCR, the agent transcript,
the times the verdict rests on, the rule, the code version), `results/<model>/summary.json` (per
behaviour x condition) and the same record as `result.json` in each trial folder. They are rewritten
on every run. `scores.json` is the pipeline's working file: it also holds intermediate and
recording-time fields, so do not read verdicts from it.

## 1. Record

| Step | Command | Inputs | Outputs |
|---|---|---|---|
| 1a start the model server (local systems) | `scripts/start_<model>_server.sh` (after `install_*` / `download_*`); see docs/SYSTEMS.md | weights, `third_party/` code, `configs/paths.env` | local WebSocket / Socket.IO server |
| 1b record one trial | `scripts/run_with_<model>.sh configs/<model>.yaml <trial.json>` or `python3 -m fd_benchmark.cli --config ... --trial ... --record-only` | trial manifest + audio, config, API key (`configs/<model>.env.local`) | `user_input.wav`, `agent_output.wav`, `mixture.wav`, `session_meta.json`, `telemetry.json`, `scores.json` (timing only) |
| 1c batches | `scripts/batch_model_from_list.sh <run_script> <config> <list> <tag>` (2 attempts per trial), `batch_model_parallel.sh`, `batch_{grok,qwen,nemotron,minicpm,vita}_from_list.sh` | list of manifest paths (`scripts/make_trial_list.py`) | as 1b; logs in `.cache/logs/` |

Agent Backchannel trials (`backchannel_user/*`) are recorded with `configs/<model>_bc_noidle.yaml`
(the session ends with the user audio, max 70 s); all other behaviours with `configs/<model>.yaml`
(the session ends 18 s after the agent's last audio or after 18 s of quiet; max 90 s).
`--record-only` also runs the timing scorer of `fd_benchmark/telemetry/timing.py` (written to
`scores.json`); `--score-only` (or `scripts/rescore_timing_all.py`) recomputes it from the
recordings. `scripts/rescore_interrupted_by_user.py` re-applies the pause-or-semantic-turn rule to
User Interruption trials.

## 2. Agent transcripts

| Command | Inputs | Outputs |
|---|---|---|
| an ASR server with `POST /v1/audio/transcriptions` and `GET /health` at `QWEN3_ASR_URL` (default `http://127.0.0.1:8003`); `scripts/start_qwen3_asr.sh` starts a Qwen3-ASR-0.6B service from `$QWEN3_ASR_DIR` | | ASR server |
| `python3 scripts/batch_qwen3_asr_agent_output.py --models M` | `agent_output.wav` | `agent_asr_qwen3.json`; `session_meta.json` gets `agent_asr_transcript` |

## 3. Content, transcript part (GPT-4o judge, 0-4: semantic 0-2, constraint 0-1, context 0-1)

| Step | Command | Inputs | Outputs |
|---|---|---|---|
| 3a non-interrupted behaviours | `python3 scripts/batch_content_eval_opensource_asr.py --models M` (for `gpt_realtime` the same rubric is `batch_content_eval_gpt_asr.py`; `batch_content_eval_gpt_missing.py` fills gaps from the model transcript) | ASR text, manifest (profile, expected response) | `scores.json: content` |
| 3b User Interruption: stop / resume | `python3 scripts/annotate_interrupted_agent_response.py --models M` | agent VAD + ASR | `agent_interrupt_response_annot.json`, `scores.json: timing.interrupt_response_annot` (its `semantic_turn` is a keyword-match fallback, used only when 3c has no verdict) |
| 3c User Interruption content and semantic turn | `python3 scripts/batch_content_eval_interrupted_opensource.py --models M` | 3b, ASR server, GPT-4o | `scores.json: content`, `content_interrupted_meta` (incl. the GPT-4o semantic turn `semantic_turn_gpt`) |
| 3d correct-window timing | `python3 scripts/batch_correct_window_timing_opensource.py --models M` | `agent_output.wav` (energy VAD), manifest windows | `scores.json: timing.correct_window_eval / correct_window_pass` |
| 3e no verbal response -> content 0 | `python3 scripts/aggregate_with_extra_models.py --models M --zero-content` (paper systems: `scripts/zero_content_no_verbal.py --skip-tables`) | 3d | `scores.json: content.score = 0` where speech was required but none was produced |

## 4. Content, prosody part (AnyAudio-Judge-7B)

```bash
python3 scripts/build_tone_jobs.py --models M --out outputs/tone_jobs_M.jsonl
python3 scripts/batch_anyaudio_tone_eval.py --jobs outputs/tone_jobs_M.jsonl --out outputs/tone_results_M.jsonl
```

Needs `third_party/AnyAudio-Judge` and the model in `$ANYAUDIO_JUDGE_MODEL_DIR` (GPU). Writes
`scores.json: anyaudio_tone.tone_p_yes`. One job per recorded trial of the five behaviours with
Content (Active Silence has none): `{"model", "suite": "<behaviour>/<category>", "trial_id",
"agent_wav", "tone_target"}` (`tone_target` from the manifest ground truth).

Content (0-5) of a trial = GPT-4o content (0-4) + tone `p_yes` (0-1); it passes if >= 2.5.

## 5. Semantic onset and success rules

| Step | Command | Outputs | Used for |
|---|---|---|---|
| 5a | `python3 scripts/batch_on_time_semantic.py --models M` (ASR server + GPT-4o) | `scores.json: on_time_semantic`, `on_time_vad_segments.json` | semantic onset of Agent Interruption / Proactive Initiation |
| 5b | `python3 scripts/aggregate_on_time_semantic.py` | `annotations/on_time_semantic_tables.{json,md}` | diagnostic tables |
| 5c | `python3 scripts/batch_custom_success_v2.py --models M` | `scores.json: custom_success_v2` | User Interruption, Interruption Resistance (Pre-session), Active Silence success (a User Interruption trial without a clear pause needs a semantic-turn verdict, from step 3c (GPT-4o) or else the fallback of step 3b; without one it counts as a fail and the script prints a warning) |

## 6. Aggregation: BCR and latency

| Step | Command | Outputs | Feeds |
|---|---|---|---|
| 6a | `python3 scripts/aggregate_delay_metrics.py [--models ...]` | `annotations/delay_metrics_report.jsonl`, `delay_metrics_tables.{json,md}` | input of 6b |
| 6b | `python3 scripts/aggregate_timing_protocol.py` (paper systems), or `python3 scripts/aggregate_with_extra_models.py --models M [--with-paper-models]` (runs 6a + 6b for other folders) | `annotations/timing_protocol_report.jsonl` (per trial: success, L, `content05`, `tone_p_yes`, `bcr_success`), the same verdict in each trial's `scores.json: timing_protocol` (the final one; the other verdict fields of scores.json are its inputs and follow the same rules, `fd_benchmark/scoring/timing_rules.py`), `timing_protocol_tables.{json,md}`, `bcr_by_cell.{json,md}` | **Table 2** BCR of Agent Interruption, User Interruption, Interruption Resistance, Active Silence, Proactive Initiation (P / I / IInt / ISing / N); **Table 3** L |
| 6c | `python3 scripts/build_content05_table.py --models M` | `annotations/content_score_0_5_with_tone.{json,md}` | **Table 3** C |

## 7. Agent Backchannel: BCR and BAS

| Step | Command | Outputs | Feeds |
|---|---|---|---|
| 7a backchannel judge | `python3 scripts/batch_bc_segment_is_backchannel.py --models M` (GPT-4o decides per agent speech segment whether it is a backchannel; In-session trials also see the spoken instruction; segments and transcripts come from step 5a, or are transcribed with the ASR server) | `bc_segment_is_backchannel.json` per trial | 7b, 7c |
| 7b BCR | `python3 scripts/build_bc_bcr_table.py --models M` (success = at least one segment judged a backchannel AND Content (0-5) >= 2.5; In-session also needs the judged backchannels in more than half of the slot windows, see METRICS.md; writes `scores.json: bc_verdict`) | `annotations/bc_joint_table2_yes_and_content05.{json,md}`, `_details.jsonl` | **Table 2** Agent Backchannel |
| 7c system maps | `python3 scripts/build_bas_inputs.py --models M` | `annotations/bc_agent_yes_1s_windows_all_subcats.{json,jsonl,md}` | 7d |
| 7d BAS | `python3 scripts/compute_bas.py [--out DIR]` | `outputs/bas/bas_per_trial.csv`, `bas_by_model.csv`, `bas_summary.md` | **Table 3** BAS |

Reference files of 7d (in `annotations/`, distributed with the data):
`bc_pre_in_gt_1s_windows.json` (Pre-session / In-session positions; `scripts/build_bc_pre_in_gt.py`
rebuilds it from the trial manifests), `bc_210_trials_gt_annot_eval_windows.json` (No-explicit
windows and the three annotators' 1-s labels) and `bc_ne_opportunity_observed.jsonl` (No-explicit
dataset backchannels).

## Computing the tables for a new system

Order of the steps for one new results folder `M` (recordings in `results/M/...`, trial manifests
in `data/`):

| # | Command | Writes | Feeds |
|---|---|---|---|
| 1 | record all trials (section 1); `python3 scripts/batch_qwen3_asr_agent_output.py --models M` | recordings, `agent_asr_qwen3.json` | all |
| 2 | `batch_content_eval_opensource_asr.py`, `annotate_interrupted_agent_response.py`, `batch_content_eval_interrupted_opensource.py`, `batch_correct_window_timing_opensource.py` (each with `--models M`); then `python3 scripts/aggregate_with_extra_models.py --models M --zero-content` | `scores.json: content`, correct-window timing; content 0 where no verbal response | transcript part of Content |
| 3 | `python3 scripts/build_tone_jobs.py --models M --out outputs/tone_jobs_M.jsonl`; `python3 scripts/batch_anyaudio_tone_eval.py --jobs outputs/tone_jobs_M.jsonl --out outputs/tone_results_M.jsonl` | `scores.json: anyaudio_tone.tone_p_yes` | prosody part of Content |
| 4 | `python3 scripts/batch_on_time_semantic.py --models M`; `python3 scripts/batch_custom_success_v2.py --models M` | `scores.json: on_time_semantic`, `custom_success_v2` | Timing |
| 5 | `python3 scripts/aggregate_with_extra_models.py --models M` | `annotations/timing_protocol_report.jsonl`, `timing_protocol_tables.*`, `bcr_by_cell.*` | **Table 2** BCR (AI, UI, IR, AS, PI), **Table 3** L |
| 6 | `python3 scripts/build_content05_table.py --models M` | `annotations/content_score_0_5_with_tone.{json,md}` | **Table 3** C |
| 7 | `python3 scripts/batch_bc_segment_is_backchannel.py --models M` | `bc_segment_is_backchannel.json` in each Agent Backchannel trial | steps 8 and 9 |
| 8 | `python3 scripts/build_bc_bcr_table.py --models M` | `annotations/bc_joint_table2_yes_and_content05.{json,md}`, `_details.jsonl` | **Table 2** Agent Backchannel BCR |
| 9 | `python3 scripts/build_bas_inputs.py --models M`; `python3 scripts/compute_bas.py --out outputs/bas_M` | `annotations/bc_agent_yes_1s_windows_all_subcats.{json,jsonl,md}`; `bas_per_trial.csv`, `bas_by_model.csv` | **Table 3** BAS |
| 10 | `python3 scripts/write_results.py --models M` | `results/M/results.jsonl` (one record per trial), `results/M/summary.json`, `result.json` in each trial folder | **the results**: final verdicts under the current rules only |

What the table scripts compute:

* `build_content05_table.py`: mean Content (0-5) = GPT-4o content (0-4) + tone `p_yes` (0-1) per
  behaviour. User Interruption uses the Valid trials of `annotations/timing_protocol_report.jsonl`
  (step 5); the other behaviours use every trial.
* `build_bc_bcr_table.py`: an Agent Backchannel trial succeeds when at least one agent segment is
  judged a backchannel (step 7) and its Content (0-5) >= 2.5; the denominator is every trial of
  the condition.
* `build_bas_inputs.py`: per trial, the 1-s bins overlapped by segments judged a backchannel
  (`yes_window_mask_1s`) next to the reference windows of the trial.

Steps 6, 8 and 9 write to `annotations/` by default and replace the files there; `--out-dir`
writes elsewhere. `compute_bas.py` reads `annotations/bc_agent_yes_1s_windows_all_subcats.json`,
so step 9 writes that file in place; it contains only the systems given with `--models` (the BAS of
a system depends only on its own rows). Step 5 rewrites `annotations/timing_protocol_report.jsonl`
for the systems given with `--models`; run step 6 right after it.

## Data preparation (already applied to the distributed data)

| Script | Writes |
|---|---|
| `scripts/add_correct_window.py` | `correct_window(_s)` in Agent Interruption / Proactive Initiation manifests |
| `scripts/add_correct_window_interrupted_by_user.py` | windows of the User Interruption manifests |
| `scripts/add_correct_window_resist_backchannel.py` | windows / success criteria of Interruption Resistance and Agent Backchannel |
| `scripts/locate_sing_spans.py --write` | co-singing windows: finds the GTSinger clip in each user audio (cross-correlation) and takes the first and last sung word from its alignment; agent onsets count from the end of the spoken countdown |
| `scripts/annotate_user_vad_windows.py` | `data/<b>/<s>/vad_windows/<trial>.json` (Silero VAD of the user audio) |
| `scripts/build_bc_pre_in_gt.py` | `annotations/bc_pre_in_gt_1s_windows.json` |

Run them only when rebuilding the data.
