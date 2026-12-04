# Related work and how it shaped this repository

This survey was written from the author's knowledge of the literature up to 2025;
arXiv identifiers are given where known and should be double-checked before citing.
"→" lines state the concrete design decision taken here.

## Weight-shared / recurrent depth

| Work | Key idea | Relevance |
|---|---|---|
| **Universal Transformer** — Dehghani et al., ICLR 2019 (arXiv:1807.03819) | One block applied repeatedly with a per-step timestep signal; optional ACT halting per position | Implemented as `arch: universal` (sinusoidal loop signal, no input injection) |
| **Adaptive Computation Time** — Graves, 2016 (arXiv:1603.08983) | Learned halting probability with ponder cost | Phase 3 (learned halting); heuristic halting criteria already in `halting/` |
| **PonderNet** — Banino et al., 2021 (arXiv:2107.05407) | Probabilistic halting with geometric prior, unbiased gradient | Phase 3 candidate |
| **ALBERT** — Lan et al., 2019 (arXiv:1909.11942) | Cross-layer parameter sharing to shrink BERT | Shows sharing cuts parameters with modest quality loss at equal compute |
| **Deep Equilibrium Models** — Bai et al., 2019 (arXiv:1909.01377) | Iterate one layer to a fixed point, implicit gradients | Motivates the *hidden-state convergence* halting criterion and O(1)-memory training |
| **Looped Transformers as Programmable Computers** — Giannou et al., ICML 2023 (arXiv:2301.13196) | Constructive proof: a looped shallow Transformer can emulate a computer | Theoretical motivation: depth through iteration |
| **Looped Transformers are Better at Learning Learning Algorithms** — Yang et al., ICLR 2024 (arXiv:2311.12424) | In-context regression; looped matches deep model with ~10% params; **input injection** matters | → input injection (`input_injection: add`) is on by default |
| **Looped Transformers for Length Generalization** — Fan et al., 2024 (arXiv:2409.15647) | Loop count scaled with problem size; output-slot format; strong length generalisation on parity/copy/addition | → output-slot task format; test-time loop sweep (`eval.eval_loops`) |
| **Transformers Can Do Arithmetic with the Right Embeddings** — McLeish et al., 2024 (arXiv:2405.17399) | "Abacus" per-digit position ids; also used looped/recurrent blocks | → `task.positions: segment` (segment-relative position ids). Measured effect in docs/phase1_report.md |
| **Reasoning with Latent Thoughts: On the Power of Looped Transformers** — Saunshi et al., ICLR 2025 (arXiv:2502.17416) | A k-layer model looped L times nearly matches a kL-layer model on reasoning; worse on memorisation | → we compare both *same-params* and *same-FLOPs* baselines, and include memorisation-like tasks (associative recall) |
| **Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach** ("Huginn") — Geiping et al., 2025 (arXiv:2502.05171) | Prelude / recurrent core / coda; random initial state; concat-adapter injection; log-normal-Poisson random depth; truncated BPTT through last k iterations; KL-based early exit at inference | → prelude/core/coda layout, `input_injection: concat`, `loop_sampling: lognormal_poisson`, `bptt_loops`, `criterion: output` |
| **Relaxed Recursive Transformers** — Bae et al., 2024 (arXiv:2410.20672) | Convert pretrained LLMs into shared-layer models + per-loop LoRA | Phase 6/LLM direction |
| **Mixture-of-Recursions** — Bae et al., 2025 | Token-level routing to different recursion depths | Phase 3/6 (token-adaptive depth) |
| **Sparse Universal Transformer** — Tan et al., EMNLP 2023 (arXiv:2310.07096); **MoEUT** — Csordás et al., NeurIPS 2024 (arXiv:2405.16039) | Recover parameter capacity of shared layers with MoE experts | Phase 6 (Looped MoE) |
| **Hierarchical Reasoning Model** (Wang et al., 2025) and **Tiny Recursive Model** (Jolicoeur-Martineau, 2025) | Very small recursive networks with deep supervision solving Sudoku/Maze/ARC | Motivates *intermediate supervision* (implemented) and maze tasks (Phase 2) |

## JEPA / world models (Phase 5)

* **I-JEPA** — Assran et al., CVPR 2023 (arXiv:2301.08243): predict target-encoder latents
  of masked regions; EMA target encoder. **V-JEPA** (Bardes et al., 2024) extends to video.
* World models planning in latent space (e.g. DINO-WM, V-JEPA 2) motivate an
  action-conditioned looped predictor whose number of iterations = imagination horizon.

## What we take away for a CPU-first project

1. Every positive result above was obtained on GPUs with long training. Our question is
   different: **at a CPU-sized budget (minutes, ≤ a few M parameters), which of these
   effects survive?** Phase 1 therefore always reports cost (time, memory, FLOPs, latency)
   next to accuracy.
2. Two baselines are needed to avoid a strawman: *same parameters* (looped wins by
   construction if compute matters) and *same FLOPs* (looped can only win via better
   inductive bias / generalisation).
3. Data format and positional encoding can dominate architecture effects
   (we observed this ourselves; see the report).
