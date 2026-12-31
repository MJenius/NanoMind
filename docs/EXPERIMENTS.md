# Experiment ledger

No model-quality, latency, overthinking, Elo, controller experiments have run.

## Setup checks (not research results)

- Upstream commit and recipe metadata reviewed; no checkpoint loaded.
- Existing Python 3.14.7 PyTorch 2.13.0+cpu successfully performed a trivial CPU matrix multiplication. This is an environment check only.
- GitHub clone/ls-remote and local PyPI package install blocked by DNS. See STATUS.

For future runs record date, ID, phase, config hash, code revision, model/dataset hashes, seed, hardware/threads, sample counts/exclusions, outputs, command, outcome (pass/fail/blocked), limitations, and whether pilot or frozen evaluation.


## Phase 0 endgame pilot

[Offline setup instructions](../docs/STATUS.md) cover the local python-chess subset and Syzygy references. Two runs generated identical bytes for 500 unique legal positions (250 KQvK and 250 KRvK). All 6,088 legal successor scores agreed with root WDL under best play (maximum mover score per root). The pilot assumes fresh draw counters and no prior history. It measures data consistency only.

Local output `data/processed/endgames-pilot.jsonl` has SHA-256 `c1c2dbf9c511e4f25d3709f702f4071c35b1bf6497e45aa29ec5276649e89ff6`.

## P0-gates — 2027-01-01 (setup checks, not research results)

- Env: Python 3.13.12, torch 2.14.1+cpu, i5-1240P, 1 thread for timing. Upstream commit c1a19e3, HF rev 8b053e5; checkpoint hashes in configs/sources.json.
- Commands: `scripts/phase0_gates.py`, `scripts/phase0_gates.py --model`, `tests/test_adapter_parity.py` (see STATUS).
- Outcome: pass. Stockfish 19 UCI + mate probe; Syzygy probes; 20,000 puzzles 0 illegal; 2,000 games 0 parse errors; adapter final cycle bitwise equal to native (16k T=4, 123k T=16); 8/8 parity tests.
- Timing (256 puzzle positions): 16k 8.9 ms/pos, 123k 41.7 ms/pos native; RSS 0.61 / 0.79 GB.
- Negative finding: Lichess puzzle prefix contains all 12 ChessBench smoke IDs; not independent of upstream data.

## P1-01 development pilot, 2027-01-01

Base c4a3df2 with local Phase 1 edits. [Commands and limitations](PHASE_1_RESULTS.md)
and [measurements](PHASE_1_METRICS.md). Seed 20270101. Windows i5-1240P, CPU,
one thread for traces and Stockfish, one and two for single-position profiles.
All 2,200 selected rows traced on both models. Verified 44,000 cycle outputs,
6,088 exact move labels, 3,933 shallow and 222 deeper candidate evaluations.
The first verification attempt encountered an unfinished trace batch. The
complete verifier passed after extraction finished. Local output in
`artifacts/phase1/`. The initial setup audit and both environment tests passed
with the upstream-only skip in the NanoMind environment. No final evaluation.

## P2-01 development, 2027-01-01

Base ca64d63 plus local edits. [Execution, limitations and results](PHASE_2_RESULTS.md).
[Tables and hashes](PHASE_2_METRICS.md). The first K=0 replay failed on empty
memory and the first evaluation passed a wrapper to the scorer. Both were
corrected before the full sweep. MLP iteration warnings retained as a limitation.
The preliminary sparse profile overlapped another task. The separate timing
run supersedes it. No final test. All 768 live decisions agreed with replay.
