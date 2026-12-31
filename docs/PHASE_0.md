# Phase 0 — research infrastructure and readiness

This phase makes the experiment executable, not impressive-looking. Keep the research specification in [NANOMIND_PLAN.md](../NANOMIND_PLAN.md).

## Deliverables and gates

| Gate | Required evidence |
|---|---|
| 0.1 Environment | Recorded CPU, OS, RAM and Python; isolated CPU-only dependencies and lockfile; dependency/legality checks. |
| 0.2 Upstream | Pinned source commit, pinned weights revision and per-file hashes, license/notice review, verified native prerequisites. |
| 0.3 Data/teacher | Small legal fixture, bounded independently sourced pilot, source/hash manifest, local Stockfish UCI handshake, Syzygy probe. |
| 0.4 Adapter | Exact upstream rules/repetition features, policy indexing, legal masking, state and momentum recurrence. Verify reference logits at native depth. |
| 0.5 Handoff | Reproducible commands, measured pilot runtime and memory, ready-to-run test suite; explicit blockers. |

Do not start controller training, full-game leagues, or frontend development until native inference works.

## Model selection

Source commit [c1a19e395d33448cb474be54bfa4f423257572f7](https://github.com/AkritW/tiny-chess-networks/commit/c1a19e395d33448cb474be54bfa4f423257572f7) was verified via GitHub. The [release recipes](https://github.com/AkritW/tiny-chess-networks/tree/c1a19e395d33448cb474be54bfa4f423257572f7/configs/release) describe square transformers with one shared block, later-pass signal, momentum dynamics and rule features (attacks, pins, moves, counts, material).

| Candidate | Nonzero / total released weights (upstream) | Recipe cycles | Intended role |
|---|---:|---:|---|
| 16k | 16,498 / 83,726 | 4 | Fast smoke and secondary comparator |
| 123k | 123,204 / 609,152 | 16 | Primary trajectory pilot; more opportunities for reversals |

These are upstream numbers and recipe settings, not measured local checkpoint inventories. Checkpoint states/configs, repetition marks, actual recurrence count, mask format and decoding need verification. No upstream value head is promised: these recipes set value_hidden=0, and native export is policy-only. Learned quality estimation belongs to NanoMind.

The original Python environment requires 3.13, PyTorch 2.14.*, NumPy >=2.5.4, Rust/Cargo and a maturin-built extension for legal moves and features. See [pinned pyproject](https://github.com/AkritW/tiny-chess-networks/blob/c1a19e395d33448cb474be54bfa4f423257572f7/pyproject.toml). Do not assume python-chess is a drop-in for upstream feature encoding. First reproduce native path and only then replace or port verified pieces.

## Technology choices

| Technology | Phase 0 role |
|---|---|
| Python 3.13 + uv | Intended pinned isolated environment; Python 3.14 temporary setup audit only |
| PyTorch CPU | Reference native recurrent inference (no CUDA); eventual adapter |
| Rust/Cargo + PyO3/maturin | Upstream native feature encoder, if building source; separate environment |
| python-chess (distribution chess) | Independent legal move / PGN / UCI / Syzygy reference |
| NumPy, scikit-learn | Cache arrays and later train small controller |
| zstandard | Stream compressed database samples; do not decompress huge archives |
| psutil | Record process RSS, hardware and resource constraints |
| pytest, Ruff | Automated correctness/lint checks |
| JSON/TOML/CSV, SHA-256 | Lightweight configs, fixtures, immutable source/run tracking |
| ONNX + ONNX Runtime | Deferred export/parity; optional dependency group, not Phase 0 requirement |
| TypeScript/React/Vite + WASM | Planned Lab only; no npm install yet |

## Acquisition sequence

1. Resolve the clean environment from root (README), record uv.lock, check strict CPU-only PyTorch; no global package installs. If network or Python 3.13 installation is blocked, keep local audit status separate.
2. Clone the upstream into ignored vendor/tiny-chess-networks once network is allowed:

   ```powershell
   git clone https://github.com/AkritW/tiny-chess-networks vendor/tiny-chess-networks
   git -C vendor/tiny-chess-networks checkout --detach c1a19e395d33448cb474be54bfa4f423257572f7
   ```

   Review code/license first. Native environment requires compatible uv, Python 3.13, Cargo and Windows Rust build toolchain; use the upstream lock inside that clone, CPU torch wheels, and record any necessary deviations. Do not blindly sync its CUDA default or install system toolchains without checking what's needed. Actual checkpoint loading must be CPU-mapped, with safe weights-only deserialization where supported. If checkpoint format requires arbitrary pickle execution, inspect and approve explicitly.
3. Inspect [HF model files](https://huggingface.co/akritw/tiny-chess-networks/tree/main) and resolve immutable HF commit, exact filenames, size, and LFS SHA-256. Download only 16k and 123k candidate files into models/; the names in registry are desired local paths. Record release hash and license, compare measured hash, never take a mutable main as a reproducible identifier.
4. Acquire Stockfish from its [official releases](https://github.com/official-stockfish/Stockfish/releases), select CPU-compatible Windows binary, pin version (16 is upstream's reference; select exact release after review), hash and verify executable + UCI handshake. It is offline only. Acquire just small Syzygy tables from a verified mirror and verify checksums before probing; begin KQvK/KRvK, then complementary 3–4-piece sets including material dependencies only as needed. Never use tablebases in deployed move selection.
5. Acquire a bounded, attributed tactic/game subset following data/README.md. Do not download full ChessBench, full Lichess archives, or full 7-piece tables. Smoke fixture is real upstream data but not independent evidence. Use independent exact and later-date game positions, document overlap limits.
6. Record acquired sources in configs/sources.json (manifest revision / SHA-256 or individual distribution checksums) and run scripts/phase0_check.py --require-ready. Audit presence does not replace legal/semantic validation.
7. Adapter spike: reference native initialization, inspect recurrent block/loop signal/momentum, hook each cycle with exact decoder. Test identical final result to native path at native T, compare logits tolerances, verify legal mask and terminal handling before trace collection. Cache once, independently label distinct moves.

## Data contract and storage

Use relative paths only, raw inputs read-only by convention; never commit full datasets, binaries, weights or run outputs. Small manifests, protocol, fixtures and later explicitly reviewed result summaries are tracked. Position manifests include id, FEN, full relevant move history or explicit absence, source/group, dataset date/revision, license, split, and label provenance; trajectory prefixes must not contain labels. Reserve separate pilot and final test, group all transpositions/source game-related positions before splits. Training data is generated from frozen backbone trajectories, not massive upstream training data.

## Release hygiene

README, .gitignore, .gitattributes, dependency config, source registry, docs and automated tests established. No publishing or commits/push without authorization. Add CI once a clean locked environment is verified; CI should run deterministic fast tests without downloading assets. Decide project license before publishing; preserve upstream and dataset notices. Do not add an empty CI badge or benchmark chart.

## Known current blockers

None for Phase 0 gates as of 2027-01-01; see STATUS for limitations and open items.

## Phase 0 endgame pilot

[Offline setup instructions](../docs/STATUS.md) cover the local python-chess subset and Syzygy references. Two runs generated identical bytes for 500 unique legal positions (250 KQvK and 250 KRvK). All 6,088 legal successor scores agreed with root WDL under best play (maximum mover score per root). The pilot assumes fresh draw counters and no prior history. It measures data consistency only.

Local output `data/processed/endgames-pilot.jsonl` has SHA-256 `c1c2dbf9c511e4f25d3709f702f4071c35b1bf6497e45aa29ec5276649e89ff6`.
