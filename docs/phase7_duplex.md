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


## Measured results

**Machine.** `f076352635`: Intel Xeon @ 2.10 GHz, 4 logical CPUs, L2 8 MB, **L3 260 MB**,
15 GB RAM, PyTorch 2.15.0+cpu. This is a different machine from the one in the Phase 1
report.

**Setup.**
- Sweep `configs/sweeps/phase7_duplex.yaml`: d_model 128, 2,000 steps, batch 64,
  teacher-forced training, 2 seeds.
- Free-running evaluation: 256 fixed sessions per *n*, 1 thread
  (`results/phase7_duplex/streaming.csv`, per-run `streaming.json`).

### 1. Turn-taking is easy; remembering the content is the hard part

All numbers are at *n* = 8 (training maximum), mean of 2 seeds.

| Model | Params | Response exact | Onset on time | Talk-over | Barge-in stop | BC recall / precision |
|---|---|---|---|---|---|---|
| std_L1 | 0.22 M | 0.81 | 1.00 | 0.00 | 1.00 | 0.98 / 1.00 |
| std_L4 | 0.82 M | **0.99** | 1.00 | 0.00 | 1.00 | 1.00 / 1.00 |
| std_L8 | 1.61 M | 0.98 | 1.00 | 0.00 | 1.00 | 1.00 / 1.00 |
| loop_1x4 | 0.22 M | **0.97** | 1.00 | 0.00 | 1.00 | 1.00 / 1.00 |
| loop_1x8 | 0.22 M | 0.93 | 1.00 | 0.00 | 1.00 | 1.00 / 1.00 |
| loop_1x8_sin | 0.22 M | 0.62 [0.86, 0.39] | 1.00 | 0.00 | 1.00 | 0.97 / 0.99 |
| loop_1x8_rand | 0.22 M | 0.76 | 1.00 | 0.00 | 1.00 | 1.00 / 0.99 |
| loop_1x8_sin_rand | 0.22 M | 0.67 | 1.00 | 0.00 | 1.00 | 0.97 / 0.98 |

- **The timing rules were learned perfectly by every model, even 1 layer.**
  - Turn-end detection (onset on time 1.00).
  - Never talking over the user (talk-over 0.00).
  - Stopping on barge-in (1.00).
  - Backchannels (≥ 0.97).
- What separates the models is the reversed response, which needs memory of the
  utterance.
- **Same parameters:** the looped models beat 1 layer (0.97 / 0.93 vs 0.81).
- **Same FLOPs:** they come close to the deep models with 4–7× fewer parameters
  (`loop_1x4` 0.97 vs `std_L4` 0.99; `loop_1x8` 0.93 vs `std_L8` 0.98).
- **Longer utterances:** no model generalises past the training length. At *n* = 16
  every model is at 0.32–0.50; `loop_1x4` (0.50) and `std_L8` (0.49) are the best.
- **The sinusoidal loop embedding did *not* help here.** It was the best Phase 1
  configuration for addition length generalisation. Here it is the worst variant and
  seed-unstable (0.86 / 0.39). The Phase 1 finding does not transfer to this causal
  streaming task.

Plot: `results/phase7_duplex/plots/duplex_free_running.png`.

### 2. Test-time loops degrade gracefully in the causal streaming setting

*n* = 8, response exact, mean of 2 seeds.

| Model (trained loops) | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|
| loop_1x4 (4) | 0.23 | 0.64 | **0.97** | 0.87 | — | 0.43 |
| loop_1x8 (8) | 0.29 | 0.56 | 0.76 | **0.93** | 0.92 | 0.90 |
| loop_1x8_rand (1–12) | 0.65 | 0.74 | 0.77 | 0.76 | 0.76 | 0.76 |

- Unlike the bidirectional Phase 1 tasks, where accuracy collapsed at any loop count other
  than the trained one, these causal models lose little when run 1.5–2× longer.
  - `loop_1x8` at 16 loops: 0.90.
  - `loop_1x4` at 8 loops: 0.87.
- Random-depth training again makes the model nearly insensitive to the loop count: 0.65
  at a single loop. The cost is a lower peak (0.76 vs 0.93).

### 3. Per-frame adaptive loops: compute goes to the content frames, but accuracy drops

*n* = 8, maximum budget = 2 × trained loops. "Loops by frame type" is the mean number of
loops spent on frames where the user is speaking / at the turn-end decision / while the
system speaks / in silence.

| Model, criterion | Response exact (fixed loops) | Response exact (adaptive) | Mean loops | Loops by frame type: user / turn end / system / silence |
|---|---|---|---|---|
| loop_1x4, output-KL 0.01 | 0.97 (4) | 0.85 | 3.2 | 3.3 / 2.1 / 3.8 / 2.9 |
| loop_1x8, output-KL 0.01 | 0.93 (8) | 0.74 | 3.8 | 3.5 / 2.8 / 4.8 / 3.8 |
| loop_1x8, confidence 0.99 | 0.93 (8) | 0.53 | 4.6 | 3.6 / 2.8 / 8.7 / 3.6 |
| loop_1x8_rand, output-KL 0.01 | 0.76 (8) | **0.76** | **2.3** | 2.3 / 2.1 / 2.8 / 2.1 |
| loop_1x8_rand, confidence 0.9 | 0.76 (8) | 0.54 | 2.0 | 1.6 / 1.0 / 4.3 / 1.2 |

- **Compute does go where the content is.** With the confidence criterion,
  system-speaking frames get 2–4× more loops than listening or silent frames. The
  turn-end decision frames get the fewest loops: deciding to take the turn is easy;
  producing the right word is hard.
- **Timing survives adaptive halting.** Barge-in stop stays 0.98–1.00, and onset is
  on time in 0.86–1.00 of turns for the non-`sin` models.
- **Content accuracy does not survive.** The fixed-depth models lost 12–56 points
  (all five criterion settings in `streaming.csv`).
- **The only lossless case was the random-depth model with the output-KL criterion:**
  0.76 at 2.3 loops instead of 8 (3.5× less compute). That model is equally good at a
  fixed 2 loops (0.74), so the halting rule adds little over simply running fewer loops.
- The `sin` variants spend many loops on turn-end frames (7–11) and fail (≤ 0.18).
- Plot: `results/phase7_duplex/plots/duplex_adaptive_loops.png`.

### 4. Per-frame latency: weight sharing helps streaming decode, not batch forward

Setup: random weights, one stream, 750 cached frames (~1 min at 12.5 Hz), median of 40
frames (`results/stream_latency/f076352635/`).

| d_model (std_L8 params) | Threads | std_L8 fp32 | loop_1x8 fp32 | std_L8 bf16 | loop_1x8 bf16 | KV cache (both) |
|---|---|---|---|---|---|---|
| 256 (6.4 M) | 1 | 7.3 ms | 5.1 ms | 5.6 | 5.4 | 12.4 MB fp32 |
| 512 (25 M) | 1 | 17.9 | 12.9 | 12.7 | 10.0 | 24.8 MB |
| 1024 (101 M) | 1 | 44.5 | **35.0** | 30.2 | **20.7** | 49.6 MB |
| 1024 (101 M) | 4 | 15.9 | 12.6 | 11.9 | 10.3 | 49.6 MB |

Same machine and models, 128-token context (`benchmarks/batch_vs_stream.py`,
`batch_vs_stream.txt`):

| | Whole-sequence forward, loop / std | One-frame KV decode, loop / std |
|---|---|---|
| 1 thread, d=512 / 1024 | 0.94 / 1.00 | **0.62 / 0.60** |
| 4 threads, d=512 / 1024 | 0.75 / 1.02 | **0.78 / 0.67** |

- **At the same FLOPs, the looped model decodes a frame 1.3–1.7× faster.** For a
  whole-sequence forward the two are equal, which reproduces the Phase 1 finding on this
  second machine.
- Per-frame decoding is matrix-vector work that re-reads all weights every frame. Reading
  one shared block 8 times moves far less memory than reading 8 distinct blocks.
  - This is consistent with a memory-traffic explanation.
  - It is not proven: cache-miss counters are unavailable in this container.
  - Note: std_L8 at d=1024 has 385 MB of fp32 weights, more than this CPU's 260 MB L3;
    loop_1x8 has 49 MB.
- **KV-cache memory is identical**: every loop keeps its own K/V, so sharing weights does
  not shrink the cache. Sharing K/V across loops is a possible next step, untested.
- Every configuration up to 101 M parameters met the 80 ms frame budget on 1 thread
  (≤ 45 ms median; one std_L8 d=256 frame spiked to 83 ms).
  - This is far from a full speech model, which also needs codec encoding and decoding
    and has billions of parameters.

Plot: `results/stream_latency/f076352635/stream_latency.png`.

### What this stage says, and what it does not

- The streaming machinery works and is tested:
  - KV-cache decode equals the full forward;
  - per-frame adaptive loops;
  - free-running metrics.
- Positive for looped models:
  - near deep-model quality at the same FLOPs with 4–7× fewer parameters;
  - graceful behaviour with extra test-time loops;
  - **1.3–1.7× faster per-frame decoding at the same FLOPs**, the setting that matters
    for real-time duplex.
- Negative:
  - per-frame adaptive halting costs content accuracy except for random-depth models,
    and those are weaker overall;
  - the sinusoidal loop embedding did not transfer;
  - nothing generalises to longer utterances;
  - KV memory is not reduced.
- This is a synthetic token task with a scripted user. It says nothing yet about audio,
  prosody or real conversational timing (steps 7.5–7.7).
