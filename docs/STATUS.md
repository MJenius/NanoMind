# Current status — 2027-01-01

**Phase 0 gates 0.1–0.5 met (setup/readiness only).** Phase 2 controller trained on development data only. Phase 1 development gates A and B passed.

## Gate evidence

| Gate | Evidence (local artifacts under `artifacts/setup/`, ignored) |
|---|---|
| 0.1 Environment | Python 3.13.12 (uv-managed), `uv.lock` (36 pkgs), torch 2.14.1+cpu (no CUDA build), chess 1.11.2 from PyPI. `phase0_check.py --require-ready` exits 0, 0 gaps. NanoMind tests 6 passed / 1 skipped; Ruff clean. |
| 0.2 Upstream | Clone `vendor/tiny-chess-networks` at `c1a19e3…` (pinned). HF revision `8b053e57b5135e542a5fd02bf06f0659a4654da3`; 16k/123k/8k `.pt` and ONNX SHA-256 match upstream `SHA256SUMS.txt` and HF LFS metadata. Apache-2.0 LICENSE/NOTICES downloaded to `models/`. Rust 1.101.0 (rustup, user-local) + MSVC 2019 Build Tools built `tiny_chess_rust` via `uv sync --frozen`. |
| 0.3 Teacher/data | Stockfish 19 (`sf_19`, x86-64 universal), archive SHA-256 equals GitHub release digest; UCI handshake + back-rank mate found. Syzygy KQvK/KRvK WDL/DTZ probes pass. Lichess puzzles: 20,000-row prefix, 0 illegal lines. Lichess games: 2,000 games from 2026-11 export, 133,094 plies, 0 parse errors. Manifest: `configs/lichess-subset-manifest.json`. |
| 0.4 Adapter | `src/nanomind/adapter.py` decodes policy after every recurrent cycle. Final cycle **bitwise equal** to native forward for 16k (4 cycles) and 123k (16 cycles); legal masks equal python-chess legal moves; every per-cycle argmax legal; cycles beyond native rejected. `tests/test_adapter_parity.py` 8/8 in upstream env. |
| 0.5 Handoff | Runtime, 256 puzzle positions, 1 thread: 16k 8.9 ms/pos native, 8.9 ms/pos traced; 123k 41.7 / 43.6 ms/pos; process RSS 0.61 / 0.79 GB. Argmax changed across cycles in 190/256 (16k) and 229/256 (123k) positions — a descriptive smoke count, not a research result. |

## Findings and limitations (keep)

- **Puzzle subset is not independent of upstream.** All 12 ChessBench smoke IDs appear in the Lichess puzzle prefix; ChessBench derives from Lichess puzzles, so wider overlap with upstream training/eval data is likely. Phase 1 must not use this prefix as an independent test set without de-duplication against ChessBench or a different source.
- Upstream treats claimable draws (threefold) as terminal with an empty legal mask; python-chess does not by default. Adapter/labelling must follow upstream semantics.
- Upstream fast suite on Windows: 138 passed, 16 failed, 9 errors, 8 skipped. All failures are POSIX-only training/ladder tooling (`resource` module, `faulthandler.register`, subprocess paths), not the inference path. Not patched.
- `psutil` and `pytest` were added to the upstream venv (beyond its lock) for diagnostics only.
- Game sample is a stream prefix (first games of the month), not a random sample. Upstream data cutoff vs 2026-11 not yet verified.
- Syzygy limited to KQvK/KRvK. Endgame pilot hash `c1c2dbf9…` reproduced with PyPI chess.

## Reproduce

```powershell
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
uv sync                                               # NanoMind env (Python 3.13)
.\.venv\Scripts\python.exe scripts/phase0_check.py --require-ready --report artifacts/setup/phase0-audit.json
.\.venv\Scripts\python.exe scripts/phase0_gates.py    # Stockfish, Syzygy, puzzle/game legality
.\.venv\Scripts\python.exe -m pytest -q; .\.venv\Scripts\python.exe -m ruff check scripts tests src
.\.venv\Scripts\python.exe scripts/acquire_lichess.py --puzzles 20000 --games 2000 --month 2026-11   # re-acquire

# Upstream native env (needs Rust on PATH: $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH")
Push-Location vendor/tiny-chess-networks; uv sync --frozen --python 3.13; Pop-Location
$py = "vendor\tiny-chess-networks\.venv\Scripts\python.exe"; $env:PYTHONPATH = "src"
& $py -m pytest -q tests/test_adapter_parity.py
& $py scripts/phase0_gates.py --model
```

## Open items before independent evaluation

- Owner review of licenses (Stockfish GPL-3.0 used offline only; Apache-2.0 upstream; CC0 Lichess) and project license.
- Decide independent puzzle source / de-dup strategy; verify upstream data cutoff for game positions.

## Phase 1 complete for development

[Protocol](PHASE_1.md), [findings and commands](PHASE_1_RESULTS.md),
[measured baselines](PHASE_1_METRICS.md). Local tests 11 passed and one
upstream-only skip. Upstream integration 10 passed. Ruff clean.

## Phase 2 development implementation and evaluation

[Design](PHASE_2.md), [results and commands](PHASE_2_RESULTS.md),
[validation and live timing](PHASE_2_METRICS.md). P2-01 covers 57 model
files, 768 matching live/replay decisions and three decision schedules.
Local tests 15 passed with one upstream-only skip, upstream integration
10 passed, Ruff clean. No confirmed general advantage. Keep fixed references
and the experimental policies separate. Before Phase 3, freeze the cost and
quality criteria, improve rare stress coverage and establish new independent
groups. Leave all current data in development.
