Single-seed pilot (seed 0, 1500 steps, d128, 1 thread) run before phase1_main to choose the
position-id scheme for addition and copy. Runs used `task.positions` absolute (default, no
override) vs `segment` (position ids restart per operand, "Abacus"-style). Only
result.json / config.yaml / train_log.csv are kept (checkpoints were not retained).
