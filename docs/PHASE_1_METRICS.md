# Phase 1 pilot measurements

All quality values use a 0 to 1 scale. Intervals use 2,000 paired bootstrap samples over unique source records. Each game contributes one position.

| Suite and network | N | Final | Best in hindsight | Mean gap [95% CI] | Earlier better [95% CI] |
|---|---:|---:|---:|---:|---:|
| exact123k | 500 | 1.0000 | 1.0000 | 0.0000 [0.0000, 0.0000] | 0 (0.0%) [0.0%, 0.0%] |
| exact16k | 500 | 0.9940 | 1.0000 | 0.0060 [0.0000, 0.0140] | 3 (0.6%) [0.0%, 1.4%] |
| game123k | 1000 | 0.5097 | 0.5302 | 0.0205 [0.0144, 0.0265] | 80 (8.0%) [6.3%, 9.6%] |
| game16k | 1000 | 0.4897 | 0.5113 | 0.0216 [0.0153, 0.0286] | 75 (7.5%) [5.9%, 9.2%] |
| puzzle123k | 500 | 0.7680 | 0.8880 | 0.1200 [0.0920, 0.1480] | 60 (12.0%) [9.2%, 14.8%] |
| puzzle16k | 500 | 0.5920 | 0.6900 | 0.0980 [0.0740, 0.1260] | 49 (9.8%) [7.4%, 12.6%] |

## Baselines at the full horizon

| Suite and network | Max confidence | Majority | Mean logits | Random legal expectation |
|---|---:|---:|---:|---:|
| exact123k | 0.9920 | 0.9980 | 1.0000 | 0.9385232813085841 |
| exact16k | 1.0000 | 0.9920 | 0.9980 | 0.9385232813085841 |
| game123k | 0.5095 | 0.4865 | 0.5009 | unscored |
| game16k | 0.4904 | 0.4537 | 0.4867 | unscored |
| puzzle123k | 0.7740 | 0.6780 | 0.7100 | 0.0553105554269156 |
| puzzle16k | 0.5940 | 0.4320 | 0.4900 | 0.0553105554269156 |

## Single-position CPU measurements

Milliseconds from 100 positions per horizon, including encoding and legal move conversion. Each fixed run decodes only at its last cycle. Tail estimates have limited precision.

| Network | Threads | Parameters | Nonzero | Checkpoint bytes | Native p50 / p95 / p99 |
|---|---:|---:|---:|---:|---:|
| 16k | 1 | 83726 | 16498 | 343246 | 9.64 / 15.86 / 17.02 |
| 16k | 2 | 83726 | 16498 | 343246 | 7.06 / 10.80 / 11.75 |
| 123k | 1 | 609152 | 123204 | 2445097 | 29.52 / 40.21 / 49.22 |
| 123k | 2 | 609152 | 123204 | 2445097 | 23.99 / 34.97 / 40.81 |

Peak process working set was 223.0 MiB.

## Quality and cost by cycle

Each column reports final policy quality at that cycle. Times are median milliseconds on one thread.

### 16k

| Cycle | Time | Exact WDL preserved | Puzzle match | Game expected score |
|---|---:|---:|---:|---:|
| 1 | 2.41 | 0.9840 | 0.2280 | 0.3897 |
| 2 | 3.91 | 0.9940 | 0.3740 | 0.4368 |
| 3 | 5.52 | 1.0000 | 0.4500 | 0.4754 |
| 4 | 9.64 | 0.9940 | 0.5920 | 0.4897 |

### 123k

| Cycle | Time | Exact WDL preserved | Puzzle match | Game expected score |
|---|---:|---:|---:|---:|
| 1 | 1.89 | 0.9860 | 0.1660 | 0.3821 |
| 2 | 3.86 | 0.9920 | 0.3100 | 0.4105 |
| 3 | 4.94 | 0.9940 | 0.3860 | 0.4354 |
| 4 | 8.03 | 1.0000 | 0.4440 | 0.4488 |
| 5 | 9.38 | 0.9980 | 0.4940 | 0.4587 |
| 6 | 10.81 | 0.9960 | 0.5360 | 0.4659 |
| 7 | 13.52 | 0.9900 | 0.5980 | 0.4776 |
| 8 | 14.46 | 0.9880 | 0.6280 | 0.4797 |
| 9 | 16.01 | 0.9880 | 0.6220 | 0.4755 |
| 10 | 16.87 | 0.9880 | 0.6500 | 0.4821 |
| 11 | 19.09 | 0.9900 | 0.6620 | 0.4869 |
| 12 | 21.79 | 0.9920 | 0.6880 | 0.4960 |
| 13 | 24.16 | 1.0000 | 0.7080 | 0.5058 |
| 14 | 28.99 | 1.0000 | 0.7400 | 0.5079 |
| 15 | 29.56 | 1.0000 | 0.7480 | 0.5096 |
| 16 | 29.52 | 1.0000 | 0.7680 | 0.5097 |

## Local SHA-256 digests

- rows.json `cf329f8b96ce83a24fc5f3fb3fd62f1b258c8c0f0fea957b0e6978b457891b25`
- metrics.json `2fce57911b547fc4eb785b39d2ed3396c40e88a55dc5c27bb4058a40a0df6b81`
- profile.json `338bee360bada9622926147d7c576a463750f8032ada1d128e92375241eea62f`
- audit.json `d0c31f9f9fa4371a90e9c40e4aa59134b06b445483f3f89e62e6aa17de9c402e`
- verification.json `b1e0675552171ee956c7627ab4b212bc3a269109fe2bc0c5060d8cc741dac710`
- checksums.json `02eec47c0f859cfafeb207cb781f1ceb8497789c4372ee8072ea633269e887a0`
