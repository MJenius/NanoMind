# Data card — Phase 0

ChessBench smoke fixture acquired, copied from exact upstream revision with attribution in THIRD_PARTY.md. It is not labeled as a held-out research set, and no training has occurred. Future dataset tiers and split protocol are in data/README.md and NANOMIND_PLAN.md. Record exact source versions, counts, filtering, licensing, sampling, group/split leakage checks and limitations before reporting any benchmark values.


## Phase 0 endgame pilot

[Offline setup instructions](../docs/STATUS.md) cover the local python-chess subset and Syzygy references. Two runs generated identical bytes for 500 unique legal positions (250 KQvK and 250 KRvK). All 6,088 legal successor scores agreed with root WDL under best play (maximum mover score per root). The pilot assumes fresh draw counters and no prior history. It measures data consistency only.

Local output `data/processed/endgames-pilot.jsonl` has SHA-256 `c1c2dbf9c511e4f25d3709f702f4071c35b1bf6497e45aa29ec5276649e89ff6`.

The [Lichess manifest](../configs/lichess-subset-manifest.json) records 20,000 puzzles and 2,000 games sampled from stream prefixes. All 12 smoke IDs recur in the puzzle sample. Reserve both samples for development until overlap checks are complete.

## P1-01 development data

The [pilot protocol and limitations](PHASE_1_RESULTS.md) describe selection,
position identity, exclusions and scoring. Manifest SHA-256
`cf329f8b96ce83a24fc5f3fb3fd62f1b258c8c0f0fea957b0e6978b457891b25`.
Reserve all 2,200 positions and their source groups for development. Future
split generation must exclude overlaps with this manifest from final evaluation.

## P2-01

Source groups and normalized board keys are unique in Phase 1. Stratified
development folds in artifacts/phase2/split.json keep both networks and every
cycle together. Game 700/300, puzzle 350/150, exact 500 evaluation only,
stress 200 excluded from quality experiments. All are development data.
