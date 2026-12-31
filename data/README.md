# Data acquisition and immutable provenance

The initial fixture is the attributed ChessBench smoke CSV in tests/fixtures. It is not a train, validation, or final evaluation dataset. 

## Local destinations

| Asset | Location | Preparation |
|---|---|---|
| Puzzle sample | data/raw/puzzles/lichess-puzzles.csv | Bounded sampled rows from documented CC0 Lichess snapshot, keep source checksum and sampling method |
| Game sample | data/raw/games/sample.pgn | Bounded legal standard-game sample from official exports or verified API subset; game IDs and dates retained |
| Exact tables | data/raw/syzygy/ | Selected small WDL/DTZ table files; checksums and material dependencies |
| Processed position manifest | data/processed/positions.jsonl | Validated positions, groups, splits, labels (no future labels as features) |
| Cached trajectories | data/cache/ | One frozen-model run per position/checkpoint/encoder version; separate labels |

Full archive downloads are deliberately not required. If a compressed source is obtained, stream using zstandard and enforce byte/row caps and deterministic sampling; stop rather than unpacking a multi-GB archive. For a later-date sample prefer positions after known upstream training cutoff only when dates establish that; otherwise explicitly unknown overlap.

Lichess official puzzle CSV contains a *pre-setup* FEN and Moves where the first move is the opponent setup move, second starts the solution. ChessBench smoke fixture instead contains the position at which the solver is to act and the solution line. These are two different schemas. Retain moves as UCI and use python-chess to validate position and entire solution.

## Manifest fields

- source URL, immutable revision or acquisition date, SHA-256 of source or exact sampled bytes, license, source/game/puzzle ID, sampling seed and method, exclusions;
- normalized position ID, full FEN, available history / missing-history flag, related game/transposition group, split (pilot/train/validation/test), label kind and version;
- independent teachers: Stockfish binary hash, nodes, threads, hash size, score perspective, mate mapping, candidate, label; Syzygy table hash and WDL/DTZ with known draw history; puzzle exact answer vs accepted alternatives.

Do not mark a raw file verified merely because it exists. Freeze final split after pilots, keep game and position groups co-located, validate no overlaps across held-out data, and document unknown pretraining overlap. No labels or future iterations are ever features at inference.

Use configs/sources.json as the initial asset registry. Once exact bytes are acquired, verify their source and fill hashes and revisions. Store per-run manifests separately in artifacts. Do not replace previously frozen manifests silently.


## Phase 0 endgame pilot

[Offline setup instructions](../docs/STATUS.md) cover the local python-chess subset and Syzygy references. Two runs generated identical bytes for 500 unique legal positions (250 KQvK and 250 KRvK). All 6,088 legal successor scores agreed with root WDL under best play (maximum mover score per root). The pilot assumes fresh draw counters and no prior history. It measures data consistency only.

Local output `data/processed/endgames-pilot.jsonl` has SHA-256 `c1c2dbf9c511e4f25d3709f702f4071c35b1bf6497e45aa29ec5276649e89ff6`.

The [Lichess manifest](../configs/lichess-subset-manifest.json) records 20,000 puzzles and 2,000 games sampled from stream prefixes. All 12 smoke IDs recur in the puzzle sample. Reserve both samples for development until overlap checks are complete.
