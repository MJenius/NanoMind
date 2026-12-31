# NanoMind model card

The frozen Tiny Chess Networks checkpoints (8k, 16k, 123k) come from Akrit Woranithiphong. See [source hashes](../configs/sources.json) and [attribution](THIRD_PARTY.md). The CPU adapter reads legal policy scores at each shared transformer cycle. The native final output matched bitwise for 16k (4 cycles) and 123k (16 cycles). The 8k checkpoint has no parity claim. See [measurements and repetition handling](STATUS.md).

No controller has been trained. Playing strength, intermediate policy quality and browser parity remain unmeasured.

## Phase 1 inference

The adapter now exposes initialize, step, decode and best_indices. Each step
returns a separate state retaining the initial embedding and momentum. Empty
legal masks map to None in best_indices. Both checkpoint tiers reproduced native
final logits on every pilot batch. See [CPU profiles](PHASE_1_METRICS.md).
No learned controller or live teacher access was added.
