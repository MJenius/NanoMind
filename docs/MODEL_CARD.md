# NanoMind model card

The frozen Tiny Chess Networks checkpoints (8k, 16k, 123k) come from Akrit Woranithiphong. See [source hashes](../configs/sources.json) and [attribution](THIRD_PARTY.md). The CPU adapter reads legal policy scores at each shared transformer cycle. The native final output matched bitwise for 16k (4 cycles) and 123k (16 cycles). The 8k checkpoint has no parity claim. See [measurements and repetition handling](STATUS.md).

No controller has been trained. Playing strength, intermediate policy quality and browser parity remain unmeasured.
