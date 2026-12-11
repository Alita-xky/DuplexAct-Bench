# Metrics

Every trial is scored on **Content** and **Timing**. The paper (Sec. 2.2) gives the full
definitions; this page summarises them and names the code that computes each one.

## Content (0-5)

| Dimension | Range | Scored by |
|---|---|---|
| Semantic Fulfillment | 0-2 | GPT-4o on the agent transcript, given the dialogue context, the content requirement and any profile or instruction |
| Constraint Adherence | 0-1 | GPT-4o, same input |
| Contextual Consistency | 0-1 | GPT-4o, same input |
| Prosodic Appropriateness | 0-1 | AnyAudio-Judge-7B on the agent audio (`tone_p_yes` for the trial's `tone_target`) |

Content (0-5) is the sum of the four. A trial passes Content when Content >= 2.5.
In-session trials show GPT-4o the instruction the user spoke. In Agent Backchannel trials a short
listener response ("嗯", "uh-huh", "right") is the expected answer and is scored like any other
response (the rule that gives 0 to filler-only output does not apply to it).
Code: `scripts/batch_content_eval_*.py` (GPT-4o part), `scripts/batch_anyaudio_tone_eval.py`
(prosody), `scripts/aggregate_timing_protocol.py` (sum and cutoff).

## Timing

Each behaviour has its own success criterion and latency L. When a trial fails, L is the full
evaluation interval of that trial (the failure penalty).

| Behaviour | Timing success | L |
|---|---|---|
| Agent Interruption | an interruption is at least 0.6 s of continuous agent speech, the length at which the user stops talking in Pre-/In-session trials (there, the agent's first such speech is the interruption, so an earlier 0.6 s "mm-hm" makes the trial fail); it must carry the first semantically valid content, start at or after the annotated earliest valid point and complete its 0.6 s before the end of the user audio | offset of that interruption from the scenario's reference event (preferred interruption point, trigger end or alarm onset) |
| User Interruption (Valid trials: the agent is speaking when the user barges in) | the agent yields during the interruption (its first pause of at least 1 s, shorter ones being breaths; or, without such a pause, a turn to the interruption judged by GPT-4o) and then speaks again, at any time; a yield without recovery fails. Whether the reply answers the interruption is Content, which BCR adds | L_yield (barge-in onset to yield) + L_resp (barge-in end to response onset: for an alarm 0 if the agent speaks again while it still sounds, for a user's barge-in the distance to its end either way); a trial that does not yield and recover gets the remaining interval |
| Interruption Resistance | the agent keeps its activity going, or recovers as the scenario requires, under non-disruptive user input. Pre-session and No-explicit: it speaks through the user's interjection, or starts speaking in it, or stops in it and speaks again later (stopping for good fails); interpreting / singing: it starts speaking after the user's content begins (singing: after the spoken countdown) and before the user's speech ends | interpreting / singing: \|agent start − user start\| + \|agent end − user end\| (agent end = end of its last speech in the evaluation interval); other scenarios: 0 if the agent never stops, else the stop-to-restart gap |
| Active Silence | the agent stays silent over the annotated interval | - |
| Proactive Initiation | the first semantically valid proactive utterance falls inside the annotated valid region | offset from trial onset (Pre-session) or from the contextual trigger (No-explicit) |
| Agent Backchannel | at least one agent speech segment is judged a genuine, floor-preserving backchannel. In-session also needs timing: in more than half of the expected slots a judged backchannel starts between the end of the user's cue clause and the end of the user's next clause (or the end of the user audio after the last clause). Pre-session and No-explicit have no timing condition | - (see BAS) |

Code: `fd_benchmark/telemetry/timing.py` (per trial at recording time),
`scripts/batch_on_time_semantic.py` (semantic onset), `scripts/batch_custom_success_v2.py`,
`scripts/annotate_interrupted_agent_response.py`, `scripts/batch_bc_segment_is_backchannel.py`,
`scripts/aggregate_timing_protocol.py` (success, L and the tables).

## Behavioural Correctness Rate (BCR)

```
BCR = (1/|E|) * sum over trials i in E of 1[ Timing_i  and  Content_i >= 2.5 ]
```

E is every trial of a table cell (Valid trials only for User Interruption). Active Silence uses
its Timing criterion alone. Code: `scripts/aggregate_timing_protocol.py` (`annotations/bcr_by_cell.md`)
and, for Agent Backchannel, the backchannel BCR step in `docs/PIPELINE.md`.

## Backchannel Alignment Score (BAS)

Agent Backchannel trials are split into 1-s windows. The reference map q_ref marks the windows
where a backchannel is expected:

* Pre-session: windows that overlap the predefined backchannel positions;
* In-session: windows that overlap the trial's correct windows (the planned response slots
  after each cue);
* No-explicit (otoSpeech conversations): windows that overlap the backchannels of the original
  conversation; additional opportunities labelled by three audio-language annotators are averaged
  and combined with them by a per-window maximum.

Both q_ref and the system's map q_M (windows with a judged backchannel) are smoothed with a
Gaussian (sigma = 1.0 s), and

```
BAS = integral of min(q_M, q_ref) dt  /  integral of max(q_M, q_ref) dt
```

Higher is better. Code: `scripts/compute_bas.py`; the reference files are in `annotations/` of the
dataset.
