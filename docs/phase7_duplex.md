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

- **At the same FLOPs, the looped model decodes a frame 1.3–1.7× faster in single runs, 1.27–1.59× in the repeated measurement below.** For a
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

**Run-to-run variance.** A single 40-frame measurement drifts a lot on this shared VM. A
later single run measured loop_1x8 at 46 ms instead of 35 ms (d=1024, 1 thread, fp32).

The authoritative comparison is therefore the repeated, interleaved measurement
(`benchmarks/stream_latency_repeat.py` → `results/stream_latency/f076352635/repeat.txt`):
5 rounds, each building every model fresh, with 750 cached frames.

| Setting | std_L8 | loop_1x8 | loop_1x8_kvin (§5) | std / loop |
|---|---|---|---|---|
| d=1024, 1 thread, fp32 | 50.1 ms [48.6–53.9] | 39.5 [36.3–53.2] | 40.4 [33.6–47.3] | 1.27× |
| d=1024, 1 thread, bf16 | 34.8 [31.8–36.4] | 21.9 [21.4–26.2] | 21.7 [19.2–27.4] | 1.59× |
| d=1024, 4 threads, fp32 | 21.7 [19.0–25.4] | 15.9 [13.9–18.2] | 14.6 [13.6–15.0] | 1.37× |
| d=512, 1 thread, fp32 | 21.0 [18.0–22.4] | 15.2 [13.0–16.5] | 14.1 [12.4–14.4] | 1.39× |

Values are medians over rounds, with the min–max range in brackets. The per-frame speed-up
of the looped model is reproduced, at 1.27–1.59×.

## 5. KV sharing across loops (ROADMAP 7.4b)

The weak point of §4 was that the looped KV cache is as large as the deep model's: one
K/V per loop. We tried two ways to share it.

**A. Zero-shot, inference only** (`kv_slots`, Huginn-style): loop *t* reads and writes
cache slot *t* mod *k*. This was applied to the trained phase7_duplex checkpoints without
retraining (`scripts/kv_sharing_eval.py` → `results/phase7_duplex/kv_sharing.csv`).

| *n*=8 response exact | per-loop cache | *k*=4 | *k*=2 | *k*=1 |
|---|---|---|---|---|
| loop_1x4 | 0.97 | — | 0.01 | 0.01 |
| loop_1x8 | 0.93 | 0.00 | 0.00 | 0.00 |
| loop_1x8_rand | 0.76 | 0.01 | 0.01 | 0.01 |

**Zero-shot sharing destroys these models.** Even halving the slots drops accuracy to
about 0. At this scale the K/V of different loops are not interchangeable after the fact.

**B. Trained in** (`kv_source: input`): the shared core's attention takes its keys and
values from the loop-invariant input *e*, through the block's own projection. There are
no extra parameters.
- One KV cache serves all loops, so its size is 1/loops of the per-loop cache.
- Training and streaming inference compute exactly the same function (unit-tested).
- Sweep `configs/sweeps/phase7_kvshare.yaml`: same settings and seeds as §1–3.

| *n*=8, 2 seeds | Response exact (per seed) | *n*=16 | KV MB / 1k frames / stream (d=128, fp32) |
|---|---|---|---|
| std_L8 (§1) | 0.98 (0.99, 0.98) | 0.49 | 7.8 |
| loop_1x8, per-loop K/V (§1) | 0.93 (0.96, 0.90) | 0.43 | 7.8 |
| **loop_1x8_kvin** | **0.99** (0.99, 0.99) | 0.47 | **1.0** |
| loop_1x4, per-loop K/V (§1) | 0.97 (0.98, 0.97) | 0.50 | 3.9 |
| **loop_1x4_kvin** | **0.99** (0.99, 0.99) | 0.46 | **1.0** |
| loop_1x8_rand, per-loop K/V (§1) | 0.76 (0.77, 0.75) | 0.38 | 7.8 |
| **loop_1x8_rand_kvin** | **0.98** (0.97, 0.99) | 0.44 | **1.0** |

- **Trained-in sharing does not cost accuracy: it improved it.** All three kvin models
  reach 0.98–0.99, on par with std_L8 and above their per-loop counterparts.
  - This uses 1/8 (loop_1x8) or 1/4 (loop_1x4) of the KV memory and 1/7 of std_L8's
    parameters.
  - The largest gain is for random depth: 0.76 → 0.98.
- All timing metrics stay perfect: onset 1.00, talk-over 0.00, barge-in stop 1.00,
  backchannel recall and precision ≥ 0.98.
- No length generalisation change: *n*=16 is 0.44–0.47.
- KV memory with random weights (`stream_latency_kvin.csv`, 750 frames, fp32):
  4.65 MB vs 37.2 MB at d=1024, and 2.3 MB vs 18.6 MB at d=512.
- Per-frame latency with K/V recomputed at every loop equals the per-loop looped model
  (table above, 0.92–1.02×). Projecting them once per frame is faster; see the next
  paragraph.

**Projecting the shared K/V once per frame** (`LoopedTransformer.core_kv`). With
kvin, the core's K/V depend only on *e*, so they can be projected once per forward/frame
and written to the cache once instead of at every loop. This is the default now; the old
per-loop path is still available (`precompute_kv = False`).
- Logits, gradients (with and without checkpointing), streaming and adaptive outputs are
  identical (unit-tested).
- The accuracy results above, trained with the per-loop path, therefore still apply.

Measured forward FLOPs at d=512 and 128 tokens: std_L8 and loop_1x8 6.72 GFLOP,
loop_1x8_kvin **5.78 GFLOP (−14%)**.

Per-frame latency, one repeated interleaved run (5 rounds, 750 cached frames;
`results/stream_latency/f076352635/repeat_precompute.txt`):

| Setting | std_L8 | loop_1x8 | kvin, per-loop K/V | **kvin, once per frame** | once / per-loop | std / once |
|---|---|---|---|---|---|---|
| d=1024, 1 thread, fp32 | 38.5 ms | 23.0 | 20.4 | **17.9** | 0.88 | 2.15× |
| d=1024, 1 thread, bf16 | 23.8 | 14.8 | 13.3 | **11.5** | 0.86 | 2.08× |
| d=1024, 4 threads, fp32 | 14.6 | 9.2 | 8.6 | **7.2** | 0.83 | 2.03× |
| d=512, 1 thread, fp32 | 12.9 | 9.6 | 7.8 | **6.9** | 0.89 | 1.86× |

- Absolute times are lower than in the earlier repeated run (std_L8 38.5 vs 50.1 ms in
  the same setting), so the VM got faster between sessions. Compare only within a run.
- **Within this run, kvin with once-per-frame K/V decodes a frame 1.9–2.2× faster than
  the FLOP-matched std_L8.** It also uses 1/8 of the KV memory and has the same or
  better accuracy on the toy task.
- Training-time savings from the same precomputation were not measured.

**Random depth + kvin makes per-frame adaptive loops work.** *n*=8, max 16 loops:

| Model | Fixed loops: 1 / 2 / 4 / 8 / 16 | Adaptive confidence 0.99 | Loops: user / turn end / system / silence |
|---|---|---|---|
| loop_1x8_rand (per-loop K/V) | 0.65 / 0.74 / 0.77 / 0.76 / 0.76 | 0.50 at 3.4 loops | 3.0 / 1.4 / 7.5 / 1.6 |
| **loop_1x8_rand_kvin** | 0.59 / 0.89 / 0.98 / 0.98 / 0.98 | **0.98 at 1.8 loops** | 1.3 / 1.0 / 3.5 / 1.4 |
| loop_1x8_kvin (fixed-depth training) | 0.18 / 0.36 / 0.72 / 0.99 / 0.97 | 0.45 at 1.6 loops | 1.4 / 1.3 / 2.2 / 1.5 |

- `loop_1x8_rand_kvin` with confidence halting keeps full accuracy (0.98) with **1.8
  instead of 8 loops on average (4.5× less core compute)**. It stays fully correct on
  timing (onset 1.00, barge-in stop 1.00).
- Compute concentrates on the frames where the system speaks (3.5 loops). Listening,
  silence and turn-end frames mostly use 1.0–1.4 loops.
- Unlike in §3, this beats any fixed budget with the same mean: fixed 2 loops give 0.89.
- Fixed-depth training still breaks under adaptive halting (0.45). Random depth is the
  ingredient that makes per-frame halting usable; kvin is what keeps random depth
  accurate.

## 6. Depth decoder for multi-codebook frames (ROADMAP 7.6)

Audio codecs such as Mimi emit Q residual-VQ codes per frame. Moshi generates them with a
small *depth* Transformer that runs once per frame, level by level. 7.6 asks whether that
depth model can be a loop, in particular with **loop index = codebook level** (`recur`).

**Setup** (`duplex/rvq.py`, `models/depth_decoder.py`, `scripts/train_rvq.py`).
- Synthetic codec frames:
  - an 8-D latent made of oscillators;
  - a hidden mode switches with probability 0.1 per frame, so the next frame is multimodal;
  - residual VQ with Q=4 levels of K=16 codes (k-means, fixed seed).
- `FrameLM`: a 2-layer causal temporal Transformer (d=128) gives a context z_t. A depth
  decoder then emits the 4 codes of frame t.
- Depth decoders compared:

  | Variant | What it is |
  |---|---|
  | `parallel` | Q independent heads, no depth model |
  | `std_dN` | N distinct causal blocks over the level positions |
  | `loop_1xN` | 1 block applied N times, input injection |
  | `recur` | 1 block applied once per level to a carried state: h_q = Block(h_{q-1} + emb(c_{q-1}) + pos_q), no attention over levels |

- Training: 3000 steps, batch 32 × 64 frames, AdamW 1e-3, 2 seeds, 1 thread per job,
  4 jobs in parallel on `f076352635`.
- Evaluation: 256 fixed sequences, true past frames.
  - NLL is teacher-forced within the frame.
  - MSE is the latent error of a frame generated level by level (sampled at T=1, or
    greedy). The oracle is the quantisation error of the true codes.
  - Latent variance is 0.325.

Results (`results/phase7_depth/f076352635/*/result.json`, mean of 2 seeds; seeds in brackets):

| Depth decoder | Depth params | Depth FLOPs/frame | NLL bits/frame | Acc. L1 / L2 / L3 / L4 | MSE sample | MSE greedy |
|---|---:|---:|---:|---|---:|---:|
| parallel | 17k | 16k | 7.51 (7.50 / 7.53) | 0.81 / 0.66 / 0.45 / 0.28 | 0.154 | 0.102 |
| std_d1 | 215k | 4.0M | 4.35 (4.37 / 4.34) | 0.82 / 0.77 / 0.69 / 0.61 | 0.072 | 0.057 |
| std_d2 | 414k | 7.9M | 4.32 (4.28 / 4.35) | 0.81 / 0.77 / 0.70 / 0.62 | 0.072 | 0.057 |
| std_d4 | 810k | 15.8M | **4.21** (4.18 / 4.23) | 0.82 / 0.78 / 0.70 / 0.63 | 0.071 | 0.056 |
| loop_1x2 | 215k | 7.9M | 4.35 (4.38 / 4.33) | 0.81 / 0.77 / 0.69 / 0.62 | 0.072 | 0.057 |
| loop_1x4 | 215k | 15.8M | 4.34 (4.36 / 4.32) | 0.81 / 0.77 / 0.70 / 0.62 | 0.071 | 0.057 |
| recur | 215k | **1.6M** | 4.43 (4.43 / 4.42) | 0.81 / 0.77 / 0.69 / 0.61 | 0.072 | **0.055** |
| (oracle: true codes) | | | | | 0.036 | 0.036 |

FLOPs are for greedy generation of one frame, counted with `FlopCounterMode`. `std` and
`loop` re-run the stack on the growing level prefix; there is no KV cache inside the frame.

**Per-frame depth latency at a Mimi-like size** (`benchmarks/depth_latency.py`,
`results/phase7_depth/f076352635/depth_latency.txt`).
- Setup: Q=8, K=1024, d=512, random weights, batch 1, greedy, median of 100 frames.
- This is a single run on the idle machine. §4 showed run-to-run drift of this size, so
  read these as rough ratios.

| Depth decoder | Depth params | FLOPs/frame | 1 thread | 4 threads |
|---|---:|---:|---:|---:|
| parallel | 8.4M | 8.4M | 0.89 ms | 0.31 ms |
| std_d2 | 14.7M | 462M | 23.3 ms | 7.6 ms |
| std_d4 | 21.0M | 916M | 41.9 ms | 15.9 ms |
| loop_1x4 | 11.6M | 916M | 37.3 ms | 16.2 ms |
| recur | 11.6M | 59M | **6.7 ms** | **3.1 ms** |

The per-frame decode times in `result.json` (`depth_decode_ms_median`) were measured while
the other 3 training jobs were running. They are not used here.

**With an intra-frame KV cache (fair comparison).**
- The table above re-runs the `std`/`loop` stack on the whole level prefix at every level.
- `sample_frame(..., cached=True)` keeps one KV cache per block application over the level
  positions and processes only the new level. It is tested to give the identical codes,
  greedy and sampled.
- `benchmarks/depth_latency_repeat.py` measures at the same size: 5 rounds in random
  order, each the median of 50 frames.
- It ran on another host, `b1c37d2713` (Xeon @2.30 GHz, 4 CPUs, L3 260 MB; the container
  moved), so compare within the table only.
- Absolute times drifted between two runs of the script on that host (recur 6.4 vs
  9.0 ms on 1 thread). The ratios to `recur` within a round were stable, so those are the
  numbers to read.
- File: `results/phase7_depth/b1c37d2713/depth_latency_cached.txt`, second run.

| Depth decoder | Block applications per level | GFLOPs/frame | 1 thread, × recur | 4 threads, × recur |
|---|---:|---:|---:|---:|
| parallel | 0 | 0.008 | 0.11 | 0.09 |
| std_d1, no cache | 1 (whole prefix) | 0.235 | 1.57 | 1.33 |
| **std_d1, KV cache** | 1 | **0.059** | **1.05** | **1.06** |
| std_d2, no cache | 2 (whole prefix) | 0.462 | 2.97 | 2.22 |
| std_d2, KV cache | 2 | 0.109 | 1.85 | 1.80 |
| std_d4, no cache | 4 (whole prefix) | 0.916 | 6.27 | 4.25 |
| std_d4, KV cache | 4 | 0.210 | 3.92 | 3.39 |
| loop_1x4, no cache | 4 (whole prefix) | 0.916 | 5.22 | 4.27 |
| loop_1x4, KV cache | 4 | 0.210 | 3.53 | 3.37 |
| recur | 1 | 0.059 | 1.00 (6.4–9.8 ms) | 1.00 (2.8–5.3 ms) |

- The KV cache cuts depth FLOPs about 4× and decode time 1.25–1.7× for every `std`/`loop`
  variant.
- Once cached, cost is set by the number of block applications per level. A cached 1-block
  depth Transformer (`std_d1`) has the same FLOPs as `recur` and decodes within 5–6% of it.
- The earlier "`recur` is 3.5× faster than `std_d2`" compared against an uncached
  baseline. Against cached `std_d2` the gap is 1.8×, which is simply 2 block applications
  per level against 1.
- A cached `loop_1x4` is still a little faster than a cached `std_d4` on 1 thread (3.53
  vs 3.92 × recur), as in §4. On 4 threads they are equal.

**What this says**
- Modelling the within-frame dependence is essential. With no depth model (`parallel`)
  the NLL is 3.1–3.3 bits/frame worse, level-4 accuracy is 0.28 instead of about 0.62, and
  generated frames have about twice the latent error.
- On this small task the size of the depth model barely matters. Every model with a depth
  decoder is within 0.22 bits:
  - 4 distinct blocks (`std_d4`) are best, at 4.21 bits;
  - looping the single block (`loop_1x2`, `loop_1x4`) gives the same as one block applied
    once (`std_d1`): 4.34–4.35 bits. Extra loops bought nothing here.
- `recur` (loop index = codebook level) costs 0.08 bits/frame against `std_d1` and
  0.22 bits against `std_d4`. It has the same depth parameters as `std_d1`. Greedy
  generation error is no worse (0.055 vs 0.056–0.057).
  - It is cheap: one block application per level. Without an intra-frame cache, that
    looked like a large speed win.
  - **Against a KV-cached 1-block depth Transformer it has no advantage.** Cached `std_d1`
    has the same FLOPs and latency (1.05×) and 0.08 bits lower NLL. The recurrence
    over levels is not better than attention over levels here.
- `loop_1x4` has the FLOPs of `std_d4` with the depth parameters of 1 block (11.6M vs
  21.0M). It was about 11% faster on 1 thread, the same small-weights effect as in §4. On
  4 threads it was no faster.
- Limits:
  - synthetic latent, Q=4/K=16 for training;
  - latency measured with random weights;
  - the cached comparison was measured on a different host from the training runs;
  - 2 seeds.

## 7. Real codec tokens: Mimi tokens of LibriSpeech (ROADMAP 7.5, first part)

**Data**
- Audio: LibriSpeech (Panayotov et al. 2015, CC BY 4.0, openslr.org/12).
- Codec: Kyutai's Mimi (`kyutai/mimi`, weights CC BY 4.0), run offline on CPU with
  `scripts/tokenize_librispeech.py`. Audio is resampled 16 → 24 kHz. The codec gives
  12.5 frames/s; the first Q=8 codebooks of 2048 codes are kept.
- dev-clean: 5.39 h and 2703 utterances, encoded in 705 s on 4 threads of `b1c37d2713`
  (27× faster than real time).
- Neither audio nor tokens are committed to the repository.
- Unigram entropy is 9.9–10.2 bits per level on the training split, so about 80 bits/frame
  for a model that ignores all context.
- This is single-speaker read speech, not dialogue. The 2-stream duplex part of 7.5
  still needs two-channel conversational data (see the end of this section).

**Model**
- `FrameLM` with d=128, 4 heads and a 4-layer temporal Transformer.
- Depth decoders: `parallel`, `std_d1`, `std_d2`, `loop_d1x2`, `recur`, all as in §6.
- Temporal comparison, with a 1-block `std` depth decoder:
  - `t_std_L1`: 1 temporal layer;
  - `t_loop_1x4`: 1 shared temporal block applied 4× with input injection.
- Training: crops of 64 frames (5.1 s), batch 16, 3000 steps, 2 seeds, 1 thread per job,
  4 jobs in parallel. `scripts/train_codec.py`.

### 7A. dev-clean only: the model overfits, so the comparison is not usable

- Setup: train on 32 speakers of dev-clean (4.3 h, 195k frames); test on 426 windows from
  the 8 other speakers.
- With about 7M parameters, 4.2M of them in code embeddings and heads, every variant
  overfits. Test NLL in bits/frame, mean of 2 seeds (`results/phase7_codec/devclean_only/`):

| Variant | Step 500 | 1000 | 1500 | 2000 | 2500 | 3000 (last) | Train loss at 3000 (nats/code) |
|---|---:|---:|---:|---:|---:|---:|---:|
| parallel | 74.6 | 79.3 | 85.4 | 89.9 | 92.1 | 92.4 | 3.04 |
| std_d1 | 71.0 | 74.4 | 80.9 | 85.6 | 87.6 | 88.0 | 2.44 |
| std_d2 | 71.0 | 74.3 | 80.7 | 85.4 | 87.5 | 87.8 | 2.39 |
| loop_d1x2 | 71.1 | 74.6 | 81.1 | 85.8 | 87.9 | 88.2 | 2.45 |
| recur | 71.3 | 73.1 | 78.7 | 83.3 | 85.4 | 85.8 | 2.45 |
| t_std_L1 | 71.4 | 75.8 | 82.7 | 87.5 | 89.5 | 89.8 | 2.37 |
| t_loop_1x4 | 71.3 | 75.8 | 82.8 | 87.5 | 89.4 | 89.7 | 2.42 |

- Test NLL is lowest at the first evaluation (step 500), then rises above the
  no-context level of about 80 bits/frame while the training loss keeps falling.
- The last-step numbers measure how fast each variant overfits, not how well it models
  speech. They are kept only as a record.
- At step 500 the variants with a depth decoder are within 0.4 bits of each other, and
  `parallel` is 3.6 bits worse.
- Fix (7B): train on train-clean-100, 100 h from 251 speakers disjoint from dev-clean.
  Select the checkpoint on half of the dev-clean speakers and report on the other half.

### 7B. train-clean-100: depth decoders on real codec tokens

**Setup**
- Training data: LibriSpeech train-clean-100, 100.6 h, 251 speakers disjoint from
  dev-clean, 4.5M frames. Tokenised in 4 single-thread shards, about 21,000 s each.
  26,567 utterances of at least 64 frames are used.
- dev-clean speakers are split alternately:
  - validation: 20 speakers, 1249 windows;
  - test: 20 speakers, 1135 windows.
- The checkpoint with the best validation NLL is reported on test, evaluated every 500
  steps.
- Training: 5000 steps, batch 16 × 64 frames, so 5.1M frames, about 1.1 epochs. Other
  settings as in 7A. 2 seeds; 40–74 min per run on `b1c37d2713`.
- The best validation step was 5000, the last step, for every run. No run had converged,
  so all numbers are for this fixed budget.

Results (`results/phase7_codec/b1c37d2713/*/result.json`, mean of 2 seeds; seeds in
brackets). The no-context level is about 80 bits/frame.

| Variant | Depth decoder | Temporal | Params | Test NLL bits/frame | Level 1 / 2 / 8 NLL bits | Acc. L1 / L2 / L8 |
|---|---|---|---:|---:|---|---|
| parallel | none | 4 layers | 7.09M | 67.78 (67.80 / 67.76) | 4.98 / 7.61 / 9.47 | 0.266 / 0.078 / 0.031 |
| std_d1 | 1 block | 4 layers | 7.28M | 61.50 (61.48 / 61.53) | 4.92 / 6.25 / 8.94 | 0.269 / 0.123 / 0.042 |
| std_d2 | 2 blocks | 4 layers | 7.48M | 60.99 (61.03 / 60.95) | 4.92 / 6.21 / 8.87 | 0.269 / 0.124 / 0.044 |
| loop_d1x2 | 1 block × 2 | 4 layers | 7.28M | 61.23 (61.23 / 61.23) | 4.91 / 6.23 / 8.91 | 0.269 / 0.124 / 0.043 |
| **recur** | 1 block, once per level | 4 layers | 7.28M | **60.73** (60.74 / 60.72) | 4.95 / 6.35 / **8.77** | 0.267 / 0.117 / **0.051** |
| t_std_L1 | 1 block | 1 layer | 6.69M | 61.54 (61.54 / 61.54) | 4.92 / 6.26 / 8.95 | 0.266 / 0.122 / 0.040 |
| t_loop_1x4 | 1 block | 1 shared layer × 4 | 6.69M | 61.47 (61.46 / 61.48) | 4.91 / 6.28 / 8.94 | 0.267 / 0.121 / 0.042 |

Seed differences are at most 0.08 bits/frame. The gaps below are larger than that, but
there are only 2 seeds per variant.

**What this says**
- Modelling the within-frame dependence of the 8 Mimi codebooks is worth about 6.3–7 bits
  per frame: `parallel` 67.8 against 60.7–61.5 for every variant with a depth decoder.
- **At 5000 steps, `recur` (loop index = codebook level) is the best depth decoder on real
  tokens.** With longer training `std_d2` overtakes it (§7C).
  - It reaches 60.73 bits/frame: 0.77 below `std_d1`, which has the same parameters, and
    0.26 below `std_d2`, which has 2 blocks and 2× the depth FLOPs.
  - It is slightly worse on the first two levels and better on the fine levels (level 8:
    8.77 vs 8.87–8.95 bits).
  - Its validation curve is below all others from step 1500 on.
  - §6 measured its latency as equal to a KV-cached 1-block depth Transformer. So on
    real tokens it gives better NLL at the same cost.
  - This reverses the synthetic result of §6, where it was the worst depth decoder by
    0.08–0.22 bits. The synthetic RVQ data did not predict the real-token ranking.
- Looping the depth block twice (`loop_d1x2`) recovers about half of the gain of a second
  distinct block: 61.23 vs 61.50 (1 block) and 60.99 (2 blocks), at the parameters of
  1 block.
- The temporal side shows nothing at this scale.
  - 1 layer (61.54), 4 distinct layers (61.50) and 1 shared layer looped 4× (61.47) are
    within 0.07 bits.
  - Temporal depth beyond one layer is not what limits this model after 5000 steps, so
    the looped temporal backbone cannot be judged from this run.
- Limits:
  - read speech (single speaker per utterance);
  - d=128 models;
  - 1.1 epochs, not converged;
  - 2 seeds;
  - only teacher-forced NLL, with no audio-quality or listening evaluation of generated
    tokens.

**Still open for 7.5: two-stream dialogue.**
- The 2-stream (dGSLM / Moshi-style) model needs two-channel conversational speech.
- The freely downloadable candidates found are non-commercial (CC BY-NC 4.0) and/or gated
  behind accepting terms with an account. Examples: the J-CHAT Japanese dialogue corpus
  and recent English two-speaker full-duplex sets.
- Fisher and Switchboard are LDC-licensed.
- These need the repository owner's decision and account. Nothing has been downloaded
  for them.

### 7C. Longer training (12000 steps): does `recur` stay ahead?

**Setup**
- Same data, split, model size (d=128) and batch as 7B.
- Only `recur`, `std_d1` and `std_d2` were trained, for 12000 steps: 12.3M frames,
  about 2.7 epochs.
- The OneCycle schedule spans the 12000 steps, so validation values at step 5000 here are
  not comparable to the 5000-step runs of 7B.
- Validation every 1000 steps; the best validation checkpoint is reported on test.
- 2 seeds; 2.3–2.9 h per run on `b1c37d2713`, 4 runs in parallel.
- Two runs (`std_d1` s1, `std_d2` s1) were interrupted by a container restart and resumed
  from their step checkpoints (`resumed: 1` in `result.json`). Interrupt + resume was
  tested to give the same result as an uninterrupted run.
- The best validation step was 12000, the last step, for every run.

Results (`results/phase7_codec_long/b1c37d2713/*/result.json`, mean of 2 seeds; seeds in
brackets):

| Variant | Params | Test NLL bits/frame | 5000-step run (7B) | Level 1 / 2 / 8 NLL bits | Acc. L1 / L2 / L8 |
|---|---:|---:|---:|---|---|
| std_d1 | 7.28M | 58.14 (58.12 / 58.15) | 61.50 | 4.68 / 5.98 / 8.58 | 0.287 / 0.136 / 0.054 |
| recur | 7.28M | 57.81 (57.85 / 57.76) | 60.73 | 4.71 / 6.04 / 8.48 | 0.284 / 0.134 / 0.060 |
| **std_d2** | 7.48M | **57.62** (57.69 / 57.56) | 60.99 | 4.66 / 5.95 / 8.50 | 0.287 / 0.139 / 0.057 |

Validation NLL during training (mean of 2 seeds, bits/frame):

| Step | 2000 | 4000 | 6000 | 7000 | 8000 | 10000 | 12000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| std_d1 | 64.49 | 61.75 | 60.03 | 59.48 | 59.03 | 58.49 | 58.36 |
| recur | 64.03 | 61.07 | 59.53 | 59.05 | 58.65 | 58.13 | 58.00 |
| std_d2 | 64.09 | 61.17 | 59.54 | 58.99 | 58.54 | 57.96 | 57.83 |
| std_d2 − recur | +0.06 | +0.10 | +0.01 | −0.06 | −0.11 | −0.17 | −0.17 |

**What this says**
- **`recur` does not stay the best depth decoder with longer training.**
  - `std_d2` (2 distinct blocks, 2× the depth FLOPs, +0.2M parameters) is ahead of `recur`
    on validation from step 7000 on, and 0.19 bits/frame better on test at 12000 steps.
  - The seeds do not overlap: `std_d2` 57.56–57.69 against `recur` 57.76–57.85.
  - In 7B, after 5000 steps, `recur` had been 0.26 bits better than `std_d2`. That
    advantage was an early-training effect.
- **`recur` stays better than the 1-block depth Transformer at the same parameters and
  latency:** 0.33 bits/frame (58.14 → 57.81), down from 0.77 at 5000 steps.
  - Its gain is again on the fine levels (level 8: 8.48 vs 8.58 bits); it is slightly
    worse on levels 1–2.
- All three are still improving at step 12000 (best step = last step), so the final
  ranking at convergence is not known. The `std_d2 − recur` gap stopped growing after
  step 10000 (−0.17 at 10000, 11000 and 12000).
- Limits as in 7B: d=128, 2 seeds, teacher-forced NLL only.

### 7D. Two streams: pseudo-dialogues from LibriSpeech (ROADMAP 7.5, second part)

The 2-stream model (§7B, "still open") needs two-channel conversational speech, and the
free candidates are non-commercial or gated. In their place this section builds
**pseudo-dialogues** from LibriSpeech (CC BY 4.0) with `scripts/make_pseudo_dialogue.py`.

**Data**
- Two speakers per dialogue, one per channel, 512 frames (41 s) per dialogue.
- Turns alternate and who starts is random. A turn is one utterance with its leading and
  trailing silence trimmed by energy. If it is longer than a random 1.5–6 s, it is cut at
  the quietest 20 ms in the last second before that length.
- Gaps between turns are uniform 0.2–1.0 s. There is no overlap and there are no
  backchannels.
- Noise at 1e-3 (about −60 dBFS) is added to both channels, and each channel is encoded
  with Mimi (Q=8). The dialogue is mixed as audio, not spliced as tokens: Mimi codes
  digital silence as an almost constant code, which spliced silence would turn into a
  trivial shortcut.
- 2000 training dialogues (22.8 h) from train-clean-100. Validation and test have 250
  dialogues each (2.8 h each), from the two halves of the dev-clean speakers used in 7B.
- Encoding took 6734 s of wall time for training, in 4 single-thread processes.
- **This is not conversation.** The two speakers' content is unrelated and turn timing is
  random. Only "who speaks when" is a dialogue property.

**Models** (d=128, 4 temporal layers, 5000 steps, batch 4 × 256 frames)
- In every window one channel is the *agent* and the other the *user*. Training draws the
  role at random; evaluation uses both roles of every window, 1000 test windows.
- The reported number is always the agent NLL: the sum of the agent's 8 codes, in bits per
  frame.

| Model | Hears the user | Predicts the user | Params |
|---|---|---|---:|
| `mono_recur` | no | no | 7.28M |
| `listen_recur` | yes (both streams summed into the temporal input) | no (loss on agent codes only) | 13.58M |
| `duplex_*` | yes | yes: 16 levels per frame, agent's 8 then user's 8 (Moshi order) | 13.58M (std_d2: 13.78M) |

The extra parameters of `listen` / `duplex` are almost all the user-level embeddings and
heads (2048 codes × 8 levels).

Results (`results/phase7_duplex_codec/f076352635/*/result.json`; test, best validation
checkpoint, mean of 2 seeds, seeds in brackets). Frame types are for the agent:
- speech: inside an agent turn, 105,370 frames;
- silence: not in a turn, 150,630 frames;
- onset: first frame of an agent turn, 3047 frames;
- onset4: first 4 frames of a turn;
- pre-onset4: the 4 silent frames before a turn.

| Model | Agent NLL, all frames | speech | silence | onset | onset4 | pre-onset4 | User NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| mono_recur | **32.62** (32.66 / 32.58) | **65.32** | **9.74** | 59.60 | 62.14 | **11.22** | — |
| listen_recur | 32.85 (32.89 / 32.80) | 65.43 | 10.05 | **58.19** | **61.91** | 11.33 | — |
| duplex_std_d1 | 33.74 (33.74 / 33.73) | 67.06 | 10.43 | 59.81 | 63.52 | 11.94 | 34.16 |
| duplex_recur | 33.19 (33.24 / 33.15) | 66.16 | 10.13 | 58.69 | 62.60 | 11.49 | 33.37 |
| duplex_std_d2 | 33.10 (33.10 / 33.10) | 65.95 | 10.11 | 58.56 | 62.45 | 11.54 | 33.28 |

The best validation step was 5000, the last step, for every run.

Run notes:
- The sweep ran through several container restarts and moved between machines
  `b1c37d2713` and `f076352635`. It resumed from step checkpoints (`resumed` in
  `result.json`), and one run (`listen_recur` s0) briefly ran as two identical copies from
  the same checkpoint.
- The validation NLL at step 500 was identical on both machines (39.599 for
  `duplex_std_d2` s0), so the numbers do not depend on the machine.
- `train_time_s` mixes machines and contention, so it is not a clean timing.

**What this says**
- **Hearing the other speaker helps only where the agent's turn starts.**
  - At the first frame of an agent turn, `listen` is 1.41 bits/frame better than `mono`
    (58.19 vs 59.60) and `duplex_recur` 0.91 bits better. Both seeds agree.
  - Over the first 4 frames of a turn the gain shrinks to 0.23 bits.
- **Everywhere else, hearing the user costs.**
  - On silence frames `listen` is 0.31 bits worse than `mono`, and on speech frames 0.11
    bits worse.
  - Overall `listen` is 0.23 bits/frame worse and `duplex_recur` 0.57 bits worse.
  - The user stream here carries no information about the agent's content: it is
    unrelated speech. A model of the same width that has to read it pays for that within
    5000 steps.
- **Predicting the user as well costs another 0.34 bits** on the agent stream
  (`duplex_recur` 33.19 vs `listen_recur` 32.85), at the same parameters and width.
- **The turn-onset gain is small compared with the onset frame's NLL** (about 59 bits).
  - Most of it is the content of the new turn, which neither model can know.
  - The random 0.2–1.0 s gap limits how well even a listening model can time the onset.
  - A real turn-taking signal (prosody, questions, short gaps) is absent from this data
    by construction.
- **Depth decoders with 16 levels rank as in §7C:** `std_d2` (33.10) < `recur` (33.19) <
  `std_d1` (33.74).
  - `recur`, one shared block applied 16 times, is 0.55 bits better than one distinct
    block at the same parameters.
  - It is 0.09 bits behind 2 distinct blocks, which cost 2× the depth FLOPs per level.
  - The user stream follows the same order: 33.28 / 33.37 / 34.16.
- Limits: pseudo-dialogue, d=128, 5000 steps (not converged), 2 seeds, teacher-forced
  NLL only, no generation or listening test.

### 7E. Does a prosodic turn-end cue make listening pay off?

§7D found that hearing the user helps only at the first frame of the agent's turn (1.41
bits/frame), and noted that its data had no turn-taking cue. This section adds one and
compares against a matched control.

**Data** (`scripts/make_pseudo_dialogue.py --style pause_cue | pause_nocue`)
- Each turn is 2–7 s of one speaker. It is the *end* of an utterance (the start is cut at
  the quietest 20 ms in its first second), so every turn ends sentence-finally.
- With probability 0.5 (turns ≥ 2.5 s) a turn is split into two parts by a **mid-turn
  pause**. Pauses and gaps between turns are both uniform 0.3–1.0 s, so their length does
  not tell them apart.
- `pause_cue`: the two parts are one utterance split at the quietest 20 ms near a random
  30–70 % point. The speech before a mid-turn pause ends **mid-sentence**, the speech
  before a turn change ends **sentence-finally**. A listener can tell them apart by how
  the speech ends.
- `pause_nocue`: the two parts are the ends of two different utterances. Speech before a
  pause and before a turn change both end sentence-finally, so there is no such cue.
- Both styles use the same seeds, so speakers, turn lengths, pause/gap lengths and timing
  match dialogue by dialogue; only the audio differs.
  - Train: 1500 dialogues (17.1 h) from train-clean-100.
  - Validation and test: 250 dialogues each, as in §7D.
- The cue is whatever differs between a mid-utterance cut and an utterance end. That
  includes prosody, but also anything else, e.g. the trimmed utterance end keeps a short
  natural tail.

**Models and frame types**
- `mono_recur` and `listen_recur` as in §7D (d=128, 5000 steps, 2 seeds each, best
  validation step = 5000 for every run).
- Additional agent frame types:
  - resume: first frame after the agent's own mid-turn pause;
  - user_pause: the user is inside a mid-turn pause, the agent is silent;
  - gap: nobody speaks and nobody is inside a mid-turn pause (after a turn has ended).
- For the agent to start at the right time it has to tell `user_pause` from `gap`. The
  cue is in the user's audio, so only `listen` can use it.

Results (`results/phase7_turn_cue/{pause_cue,pause_nocue}/b1c37d2713/*/result.json`;
test, mean of 2 seeds). Δ = listen − mono in bits/frame, negative = hearing the user
helps; per-seed Δ in brackets.

All 8 levels:

| Frame type (cue / nocue frames) | cue: mono | cue: listen | **cue Δ** | nocue: mono | nocue: listen | **nocue Δ** |
|---|---:|---:|---:|---:|---:|---:|
| all frames | 31.55 | 31.85 | +0.31 | 31.52 | 31.83 | +0.31 |
| onset (2490 / 2444) | 61.34 | 59.90 | **−1.44** (−1.46 / −1.41) | 61.08 | 59.74 | **−1.34** (−1.39 / −1.30) |
| onset4 | 65.46 | 65.14 | −0.31 | 65.69 | 65.39 | −0.30 |
| resume (1045 / 1022) | 58.64 | 58.50 | −0.14 (−0.00 / −0.28) | 59.77 | 59.19 | −0.58 (−0.45 / −0.71) |
| user_pause (8528 / 8340) | 8.76 | 9.03 | +0.27 | 8.84 | 9.11 | +0.27 |
| gap (39456 / 39042) | 11.16 | 11.28 | +0.12 | 11.16 | 11.28 | +0.12 |
| silence | 9.70 | 10.18 | +0.48 | 9.66 | 10.13 | +0.47 |

Level 1 only (the coarsest code, closest to "speech or not"):

| Frame type | cue: mono | cue: listen | **cue Δ** | nocue: mono | nocue: listen | **nocue Δ** |
|---|---:|---:|---:|---:|---:|---:|
| onset | 9.55 | 8.04 | **−1.51** (−1.57 / −1.45) | 9.40 | 7.99 | **−1.42** (−1.44 / −1.40) |
| onset4 | 7.18 | 6.77 | −0.40 | 7.16 | 6.77 | −0.40 |
| resume | 8.23 | 7.94 | −0.29 | 8.81 | 8.17 | −0.65 |
| user_pause | 0.66 | 0.73 | +0.07 | 0.68 | 0.78 | +0.10 |
| gap | 1.13 | 1.14 | +0.01 | 1.14 | 1.14 | +0.00 |

Run notes: all runs resumed from step checkpoints 1–3 times across container restarts,
with `LT_MACHINE_ID` pinned; §7D showed the NLL does not depend on the machine.

**What this says**
- **The cue barely changes what listening buys.**
  - At the turn onset, listening gains 1.44 bits with the cue and 1.34 without (level 1:
    1.51 vs 1.42). The cue adds about 0.1 bit.
  - The per-seed values of the two styles do not overlap, but 2 seeds are few and the
    difference is small next to the onset frame's NLL (about 60 bits).
- **In the silences that the cue should separate, listening does not help in either
  style.**
  - In `gap` frames Δ is +0.12 (level 1: +0.00 to +0.01).
  - In `user_pause` frames Δ is +0.27 (level 1: +0.07 to +0.10).
  - So within 5000 steps the listening model does not turn the user's turn ending into a
    better "the agent starts now" prediction during the silence. The only gain stays at
    the onset frame itself.
- **At the agent's own resume, listening helps more without the cue** (−0.58 vs −0.14;
  level 1: −0.65 vs −0.29).
  - With the cue, `mono` already predicts the resume better (58.64 vs 59.77). The agent's
    own mid-sentence stop tells it that it will continue, so hearing the user adds less.
  - Without the cue, `mono` cannot tell its own pause from its own turn end. Hearing that
    the user stays silent helps.
  - This is the cue at work, but in the agent's own stream, which `mono` hears too.
- Overall, listening costs 0.31 bits/frame in both styles, mostly on silence frames
  (+0.47), as in §7D.
- Limits: pseudo-dialogue, a cue defined by how the audio was cut, d=128, 5000 steps, 2
  seeds, teacher-forced NLL only.

### What this stage says, and what it does not

- The streaming machinery works and is tested:
  - KV-cache decode equals the full forward;
  - per-frame adaptive loops;
  - free-running metrics.
- Positive for looped models:
  - near deep-model quality at the same FLOPs with 4–7× fewer parameters;
  - graceful behaviour with extra test-time loops;
  - **1.27–1.59× faster per-frame decoding (repeated, interleaved measurement) at the same FLOPs**, the setting that matters
    for real-time duplex;
  - **with trained-in KV sharing (§5): 1/8 the KV memory at equal or better accuracy;
    with K/V projected once per frame, 1.9–2.2× faster per-frame decoding than std_L8;
    with random depth, adaptive per-frame loops at 4.5× less core compute and no
    accuracy loss.**
- Negative:
  - with per-loop K/V, per-frame adaptive halting costs content accuracy (fixed by
    kvin + random depth, §5);
  - the sinusoidal loop embedding did not transfer;
  - nothing generalises to longer utterances;
  - zero-shot KV sharing fails completely (§5A);
  - looping the depth decoder bought no accuracy over one block (§6);
  - "loop index = codebook level" (`recur`) was no faster than a KV-cached one-block
    depth Transformer (§6). Its apparent 3.5× speed-up came from comparing against an
    uncached baseline.
- On real Mimi tokens of 100 h of LibriSpeech, `recur` beats a 1-block depth Transformer
  at the same parameters and latency: 0.77 bits/frame after 5000 steps (§7B), 0.33 after
  12000 steps (§7C).
  - Its lead over 2 distinct depth blocks was temporary: 0.26 bits better at 5000 steps,
    0.19 bits worse at 12000 steps (§7C).
  - On synthetic RVQ data (§6) it had been 0.08 bits worse than 1 block, so synthetic
    results did not transfer.
- On two-stream pseudo-dialogues (§7D), hearing the other speaker helped only at the
  first frame of the agent's own turn: 1.4 bits/frame. It cost 0.2–0.6 bits/frame
  overall.
  - That data has no real turn-taking cues.
  - With 16 depth levels `recur` again sat between 1 and 2 distinct depth blocks.
  - Adding a turn-end cue (mid-sentence pause vs sentence-final turn end, §7E) raised that
    onset gain by only about 0.1 bit (1.44 vs 1.34). Listening did not help in the
    silences before the agent starts in either case.
- Temporal looping (1 shared layer × 4) was indistinguishable from 1 or 4 layers on real
  tokens at this scale (§7B).
- This is a synthetic token task with a scripted user. It says nothing yet about audio,
  prosody or real conversational timing (steps 7.5–7.7).
