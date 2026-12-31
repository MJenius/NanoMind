# Phase 2 validation measurements

See [protocol and interpretation](PHASE_2_RESULTS.md). General scores are expected scores, puzzles use first-move match, endgames use preserved WDL. All are development data.

## 123k

Joint and halt use penalty 0.1 and seed 17. Joint uses a 16-unit value head and pairwise ranker with two memory slots. Halt uses the same neural architecture with memory disabled. The last columns compare joint with randomized adjacent fixed depths at equal mean cycles. Intervals condition on the observed mean cost.

| Suite | Cap | N | Fixed | Confidence | Halt | Joint | Cycles | Recall helpful / harmful / total | Joint minus matched [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| game | 8 | 300 | 0.4798 | 0.4802 | 0.4748 | 0.4765 | 5.82 | 0 / 0 / 0 | +0.0115 [-0.0021, +0.0280] |
| game | 16 | 300 | 0.5109 | 0.5120 | 0.5100 | 0.5120 | 12.97 | 0 / 0 / 2 | -0.0010 [-0.0096, +0.0069] |
| puzzle | 8 | 150 | 0.6467 | 0.6267 | 0.5800 | 0.5667 | 5.45 | 0 / 0 / 0 | +0.0036 [-0.0467, +0.0552] |
| puzzle | 16 | 150 | 0.7600 | 0.7733 | 0.7400 | 0.7200 | 11.99 | 0 / 0 / 0 | +0.0005 [-0.0659, +0.0670] |
| exact | 8 | 500 | 0.9880 | 0.9880 | 0.9940 | 0.9940 | 3.57 | 0 / 0 / 0 | -0.0034 [-0.0114, +0.0029] |
| exact | 16 | 500 | 1.0000 | 0.9920 | 0.9960 | 1.0000 | 6.25 | 0 / 0 / 1 | +0.0055 [+0.0010, +0.0125] |

## 16k

Joint and halt use penalty 0.1 and seed 17. Joint uses a 16-unit value head and pairwise ranker with two memory slots. Halt uses the same neural architecture with memory disabled. The last columns compare joint with randomized adjacent fixed depths at equal mean cycles. Intervals condition on the observed mean cost.

| Suite | Cap | N | Fixed | Confidence | Halt | Joint | Cycles | Recall helpful / harmful / total | Joint minus matched [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| game | 2 | 300 | 0.4605 | 0.4604 | 0.4467 | 0.4471 | 1.52 | 0 / 0 / 0 | +0.0098 [-0.0028, +0.0221] |
| game | 4 | 300 | 0.4948 | 0.4947 | 0.4801 | 0.4792 | 3.12 | 0 / 0 / 0 | -0.0056 [-0.0183, +0.0065] |
| puzzle | 2 | 150 | 0.3400 | 0.3400 | 0.3200 | 0.3200 | 1.55 | 0 / 0 / 0 | +0.0223 [-0.0134, +0.0568] |
| puzzle | 4 | 150 | 0.5133 | 0.5133 | 0.4600 | 0.5067 | 3.08 | 0 / 0 / 0 | +0.0608 [+0.0229, +0.1032] |
| exact | 2 | 500 | 0.9940 | 0.9900 | 0.9940 | 0.9940 | 1.48 | 0 / 0 / 0 | +0.0052 [+0.0010, +0.0094] |
| exact | 4 | 500 | 0.9940 | 1.0000 | 0.9960 | 0.9940 | 2.37 | 0 / 0 / 0 | -0.0022 [-0.0107, +0.0051] |

## 123ks4

Joint and halt use penalty 0.1 and seed 17. Joint uses a 16-unit value head and pairwise ranker with two memory slots. Halt uses the same neural architecture with memory disabled. The last columns compare joint with randomized adjacent fixed depths at equal mean cycles. Intervals condition on the observed mean cost.

| Suite | Cap | N | Fixed | Confidence | Halt | Joint | Cycles | Recall helpful / harmful / total | Joint minus matched [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| game | 8 | 300 | 0.4798 | 0.4798 | 0.4541 | 0.4651 | 5.00 | 0 / 0 / 0 | +0.0085 [-0.0087, +0.0258] |
| game | 16 | 300 | 0.5109 | 0.5109 | 0.4985 | 0.5026 | 11.20 | 0 / 0 / 0 | +0.0164 [+0.0069, +0.0278] |
| puzzle | 8 | 150 | 0.6467 | 0.6333 | 0.5067 | 0.5067 | 4.80 | 0 / 0 / 0 | -0.0387 [-0.0973, +0.0187] |
| puzzle | 16 | 150 | 0.7600 | 0.7600 | 0.6800 | 0.7000 | 10.13 | 0 / 0 / 0 | +0.0431 [-0.0209, +0.1089] |
| exact | 8 | 500 | 0.9880 | 0.9880 | 1.0000 | 1.0000 | 4.13 | 0 / 0 / 0 | +0.0003 [+0.0000, +0.0008] |
| exact | 16 | 500 | 1.0000 | 0.9900 | 0.9900 | 0.9920 | 7.37 | 0 / 0 / 0 | +0.0027 [-0.0083, +0.0140] |

## Full-depth 123k puzzle specialist

| Seed | Match | Helpful | Harmful | Total recalls |
|---|---:|---:|---:|---:|
| 17 | 0.7933 | 5 | 0 | 6 |
| 31 | 0.8000 | 7 | 1 | 11 |
| 47 | 0.7933 | 6 | 1 | 9 |

## Live single-position latency

64 validation games, twice per setting, randomized order within each position. Times in milliseconds. Tail estimates have limited precision.

| Model | Threads | Policy | Mean cycles | Median | p95 | p99 |
|---|---:|---|---:|---:|---:|---:|
| 123k | 1 | adaptive | 12.33 | 34.52 | 42.02 | 44.07 |
| 123k | 1 | native | 16.00 | 27.82 | 32.28 | 36.13 |
| 123k | 1 | short | 13.00 | 21.94 | 26.25 | 28.24 |
| 123k | 2 | adaptive | 12.33 | 27.68 | 37.48 | 48.52 |
| 123k | 2 | native | 16.00 | 20.68 | 26.62 | 29.71 |
| 123k | 2 | short | 13.00 | 16.71 | 21.95 | 23.88 |
| 16k | 1 | adaptive | 3.08 | 7.31 | 10.80 | 12.44 |
| 16k | 1 | native | 4.00 | 6.43 | 8.80 | 9.89 |
| 16k | 1 | short | 3.00 | 5.09 | 7.44 | 7.77 |
| 16k | 2 | adaptive | 3.08 | 5.78 | 9.20 | 9.79 |
| 16k | 2 | native | 4.00 | 5.05 | 7.32 | 9.02 |
| 16k | 2 | short | 3.00 | 3.86 | 5.93 | 6.54 |
| 123ks4 | 1 | adaptive | 10.44 | 20.13 | 36.21 | 43.53 |
| 123ks4 | 1 | native | 16.00 | 28.88 | 38.09 | 41.41 |
| 123ks4 | 1 | short | 10.00 | 17.67 | 23.34 | 27.69 |
| 123ks4 | 2 | adaptive | 10.44 | 16.77 | 27.17 | 33.10 |
| 123ks4 | 2 | native | 16.00 | 21.14 | 26.57 | 36.57 |
| 123ks4 | 2 | short | 10.00 | 13.44 | 17.60 | 20.84 |

## Direct oracle imitation and score calibration

Separate offline challenger. Mean squared error across all cycles, with position-level folds. The calibration diagnostic concerns the ridge scorer only.

| Suite | Raw MSE | Calibrated MSE | Classifier quality at full cap, penalty 0.1 | Mean cycles |
|---|---:|---:|---:|---:|
| 123kgame | 0.17376 | 0.17384 | 0.5036 | 10.26 |
| 123kpuzzle | 0.18987 | 0.18975 | 0.7600 | 12.90 |
| 16kgame | 0.17609 | 0.17613 | 0.4840 | 2.83 |
| 16kpuzzle | 0.19735 | 0.19725 | 0.5200 | 3.69 |

## Local artifact SHA-256

- inputs.json `b976e28db899e31b301d76a9a3ff94cfcb0002fb7968774db63d8cf7e10fc799`
- split.json `5d8b0a70ac649198784a53a2771b880187b1d219d7f416324260bd51bc49503a`
- results.json `bc03153b69920a3dc5ced830a946dfe51bfb551e0feb52a60df55c5db507425b`
- challenger.json `a6746f87e5265b6b458235f9be1398d36a5e4bb0820976a7759a23583cce0cbd`
- profile.json `4f05e49238b69f6c35df604903f6de108f6f6b0f00d60b9537c192eda3f25b58`
- sparse_isolated.json `8d40bc4f0df3320c324c5951788522790b6c5e7e38e573cd7bfb330e8a5536bd`
- verified.json `9d41b4e6dfbe619fbcc08212b9e08f81a784ee124d17a79f43802f3f29bb3936`
