# NanoMind

**Learning when to think, stop, and recall under limited computational budgets.**

NanoMind is a CPU-first research project studying whether adaptive recurrent inference and learned decision retention can improve a compact, searchless chess policy at matched compute. It is not a traditional chess engine and does not call Stockfish or tablebases to choose moves at runtime.

> **Phase 0 complete.** CPU setup, data validation and per-cycle inference are verified. See [gate evidence](docs/STATUS.md). Controller training and chess strength evaluation are pending.

## Research architecture

```mermaid
flowchart LR
    P[Legal position] --> E[Position / rule encoder]
    E --> R[Shared recurrent neural block]
    R --> D[Legal-masked policy]
    D --> C[Learned controller]
    M[Retained prior candidates] <--> C
    C -->|Think more| R
    C -->|Keep current| A[Return legal move]
    C -->|Recall earlier| A
    D --> T[Observed trajectory]
    C --> T
    T --> L[Local visual research lab]
    T --> B[Offline benchmark]
    O[Stockfish / Syzygy / curated puzzles] --> B
```

- **Core:** per-cycle decoding, candidate retention, learned continuation and selection under explicit cost constraints.
- **Bench:** independent labels, matched-cost baselines, leakage-safe splits, statistical comparisons and reproducibility.
- **Lab:** planned browser-local CPU inference and faithful iteration traces; no server-side model calls.

## Getting started (Windows PowerShell)

Use Python 3.13 with uv for the intended reproducible environment. Python 3.14 is supported for setup tools only until upstream compatibility is verified. No GPU or paid services required.

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.uv-python'

uv python install 3.13 --no-bin
uv sync --frozen --python 3.13
uv run --no-sync python scripts/phase0_check.py
uv run --no-sync pytest
```

The first sync needs network access. See [setup](docs/PHASE_0.md) for external assets and [reproduction commands](docs/STATUS.md) for the separate native environment. For the default local environment run the following checks.

```powershell
.\.venv\Scripts\python.exe scripts/phase0_check.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check scripts tests
```

The audit deliberately reports missing assets/dependencies. Add `--require-ready` to fail on these setup gaps; even a passing audit does not establish model parity. Run `--help` for report options.

## Research artifacts

| Path | Purpose |
|---|---|
| [NANOMIND_PLAN.md](NANOMIND_PLAN.md) | Canonical project scope, methodology, benchmark gates |
| [docs/PHASE_0.md](docs/PHASE_0.md) | Setup sequence, technology decisions and data acquisition |
| [docs/STATUS.md](docs/STATUS.md) | Verified current state and blockers |
| [configs/sources.json](configs/sources.json) | Source registry, candidate revisions, local expected locations |
| [data/README.md](data/README.md) | Data contracts and provenance workflow |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Experiment ledger |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Architecture and research decisions |
| [tests/fixtures](tests/fixtures) | Small attributed smoke-only input, never final-test evidence |

## Roadmap

- [x] Phase 0: pin and verify assets, environment and recurrent adapter prerequisites
- [ ] Phase 1: baseline parity, trajectory pilot and oracle headroom
- [ ] Phase 2: learned retention and adaptive computation
- [ ] Phase 3: held-out evaluation and ablations
- [ ] Phase 4: browser-local Lab and runtime parity
- [ ] Phase 5: reproducible research release

## Attribution and publication

Primary backbone source: Akrit Woranithiphong, [Tiny Chess Networks Without Explicit Search](https://arxiv.org/abs/2612.45989), 2026; [upstream repository](https://github.com/AkritW/tiny-chess-networks) and [released weights](https://huggingface.co/akritw/tiny-chess-networks). Upstream assets are attributed, not presented as NanoMind's own training. See [third-party provenance](docs/THIRD_PARTY.md).

Original project licensing is pending owner/release review. Third-party licenses remain independently applicable; no blanket license over those assets is implied. Do not publish until the license/notice requirements and tracked file contents have been reviewed.


## Phase 0 endgame pilot

[Offline setup instructions](docs/STATUS.md) cover the local python-chess subset and Syzygy references. Two runs generated identical bytes for 500 unique legal positions (250 KQvK and 250 KRvK). All 6,088 legal successor scores agreed with root WDL under best play (maximum mover score per root). The pilot assumes fresh draw counters and no prior history. It measures data consistency only.

Local output `data/processed/endgames-pilot.jsonl` has SHA-256 `c1c2dbf9c511e4f25d3709f702f4071c35b1bf6497e45aa29ec5276649e89ff6`.
