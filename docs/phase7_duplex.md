# Phase 7 — Full-duplex streaming (toy stage)

## Why this belongs in a looped-Transformer project

Full-duplex spoken dialogue models listen and speak at the same time.
- **dGSLM** (Nguyen et al., 2022) and **Moshi** (Défossez et al., 2024) model the user and
  system audio-token streams jointly.
- **J-Moshi** (2025) adapts Moshi to Japanese.

Three properties of this setting match questions this project studies. (The details of
these systems are from memory; check the papers before citing.)

1. **A hard per-frame compute budget.**
   - Every frame (e.g. 80 ms at 12.5 Hz) must be answered in real time.
   - This is the "maximum compute budget" of adaptive thinking (`max_loops`).
2. **Uneven difficulty over time.**
   - Most frames are "keep listening" or "stay silent".
   - A few are decisions: take the turn, stop on a barge-in, or produce content.
   - Per-frame adaptive loops could spend compute only where it is needed.
3. **Repeated computation inside a frame.**
   - Moshi generates the codebooks of one frame with a small "depth transformer".
   - A weight-shared looped block with loop index = codebook level is a natural
     replacement (step 7.6, not done yet).

## Stage 1 (this document): no audio

Before involving audio we verify the streaming machinery and measure the trade-offs on a
synthetic task whose ideal behaviour is known exactly.

### KV-cache streaming inference (`models/cache.py`, `model.step`)

- A looped model attends at every loop with the same weights but a different hidden
  state. It therefore needs **one KV cache per (loop, shared layer)**, so its KV memory
  equals that of a standard model with the same FLOPs; weight sharing does not reduce it.
- `step()` processes a chunk (prefill) or one frame. Tests check that token-by-token
  output equals the full causal forward pass for every positional/looped variant.
- `halting.adaptive_step` runs a per-stream loop count per frame.
  - When a stream halts early, the K/V slots of the loops it skipped are filled from its
    last executed loop (KV sharing, as for early exit in Geiping et al. 2025).
  - A test checks that streams in a batch are exactly independent.

### Toy duplex task (`duplex/task.py`)

Two synchronous channels with one token per frame:

- **User channel:** silence or one of 8 "words". It is scripted and does not react.
- **System channel:** silence, a word, or a backchannel token `BC`.

At frame *t* the model reads `(a_t, b_{t-1})` and predicts `b_t`: it hears the user now,
plus its own last output. The ideal policy is a deterministic causal function of the user
channel:

| Rule | What it tests |
|---|---|
| Turn ends after **2** silent user frames; a 1-frame pause is not a turn end | turn-taking decision from temporal context |
| Response = the user's utterance **reversed**, starting at the 2nd silent frame | memory over the whole utterance |
| **Barge-in**: user speaks during the response → system is silent from that frame on | stop immediately, drop the rest |
| **Backchannel** `BC` at the user's 4th word | speaking while listening |

Difficulty *n* = maximum utterance length. A session has 4n + 16 frames. The model is
trained on n ≤ 8 and evaluated at n = 4, 8, 12, 16.

### Evaluation (`duplex/evaluate.py`, `scripts/duplex_eval.py`)

The evaluation is **free-running**: the model's own outputs are fed back through the KV
cache one frame at a time. Teacher-forced accuracy is only logged during training.

| Metric | Meaning |
|---|---|
| `response_exact` | responses (not interrupted, inside the session) reproduced exactly at the right frames |
| `onset_on_time` / `onset_missed` | response started exactly at the turn-end frame / never started |
| `talk_over_rate` | fraction of user-speech frames on which the system spoke a word |
| `barge_in_stop_rate` | system silent on the frame of a barge-in |
| `bc_precision` / `bc_recall` | backchannels |
| `mean_loops_by_category` | adaptive loops spent on user-speaking / turn-end / system-speaking / silence frames |
| `frame_ms_*`, `real_time_factor` | per-frame latency of one stream (batch 1) vs the 80 ms budget |

Results: section "Measured results" below (added after the runs finished).
