# Phase 1 development pilot

Run P1-01, 2027-01-01. See [measurements](PHASE_1_METRICS.md) and [protocol](PHASE_1.md).
Base revision c4a3df2 plus local Phase 1 changes. Seed 20270101. The source
hashes in verification.json identify the analysis and inference implementation.
No controller training or final test access occurred.

## Gate decision

Gate A passed on both frozen models. Gate B quantified opportunities on all
three quality suites. Proceed to a small Phase 2 controller experiment.

The 123k checkpoint improved from 16.6% first-move accuracy at cycle 1 to
76.8% at cycle 16. On 60/500 puzzles it had already predicted the solution
and lost it by the end. Perfect hindsight reaches 88.8%, a 12-point gap
(95% bootstrap interval 9.2 to 14.8 points). Selecting the most confident
cycle yielded 77.4%, only three additional correct answers overall. Phase 2
should compare learned selection with this baseline and count harmful recalls.

On 1,000 general positions 80 had a prior candidate better by more than 0.02
expected score, 63 by over 0.05 and 50 by over 0.10. Mean hindsight gap
was 0.0205 (95% interval 0.0144 to 0.0265). Teacher uncertainty warrants
separate reporting. The 123k model preserved exact WDL on all 500 simple
endgames, leaving no measurable retention opportunity there. The smaller
network lost earlier correct answers on 49 puzzles and three endgames.

![Quality and CPU cost curves](phase1-curves.svg)

## Reproduction

Run from the NanoMind root with Phase 0 assets and environments. Use a fresh
artifacts/phase1 directory for a new run. Preserve existing artifacts by choosing
a separate checkout for independent repetitions. Stop on any nonzero exit.
The trace and label commands resume completed batches or positions. Keep the
same input files, adapter, upstream revision, and scoring procedure when resuming.
The profile records new measurements and refuses to replace an existing file.

```powershell
$env:PYTHONPATH="src"
$n=".\.venv\Scripts\python.exe"
$p="vendor\tiny-chess-networks\.venv\Scripts\python.exe"
& $n scripts/phase0_check.py --require-ready
& $n -m pytest -q
& $p -m pytest -q tests/test_adapter_parity.py
& $n scripts/phase1.py manifest
& $p scripts/phase1.py trace 0 32
& $p scripts/phase1.py trace 32 224
& $n scripts/labels.py audit
& $n scripts/audit_p1.py
& $p scripts/phase1.py trace 224 2200
& $n scripts/labels.py full
& $n scripts/verify_p1.py complete
& $p scripts/profile_p1.py
& $n scripts/report_p1.py
& $n scripts/summary_p1.py
& $n scripts/plot_p1.py
& $n -m ruff check scripts tests src
```

## Sampling and scoring

- All 2,200 source IDs and normalized position keys are unique within this
  development sample. Board keys include turn, castling and legal en passant.
  Replay uses game history or the puzzle setup move. Puzzle history before the
  supplied FEN is unknown. No independent upstream membership claim is possible.
- General games contribute one random position per selected game. Ply ranges
  12-23, 24-59 and 60+ contribute 200, 500 and 300 positions. Longer games fill
  the later quota first. These bins approximate game progress.
- Each puzzle rating band contributes 100 examples, with boundaries 1200, 1500,
  1800 and 2100. A correct prediction matches the first solution after setup.
  Other strong moves can score zero. The puzzle prefix overlaps ChessBench.
- Exact scores indicate whether the chosen move preserves the best available
  mover-relative WDL with fresh counters. Only 148 positions distinguish moves
  by WDL. The other 352 contribute ties. All 6,088 legal successors were checked.
- Stress positions contribute legality evidence only. The first qualifying event
  per selected game yielded 195 castling, three promotion and two en passant
  positions. This is weak coverage of rare events. Repetition and terminal
  positions have separate integration tests.
- Both models use the same positions. Each trace stores legal indices, moves,
  logits, entropy, margin and total variation drift. Argmax changes, stability
  and confidence can be reconstructed from the ordered logits. Score tables
  are consulted offline only. The manifest contains targets, so future training
  should consume explicitly selected causal features from traces.
- For game scores, Stockfish 19 searches one restricted root move at a time,
  with a new game token per candidate, one thread, 64 MiB hash and 10,000
  requested nodes. Expected score equals win probability plus half draw
  probability from the mover's perspective. Tolerance is 0.02. The first
  32 games and 32 puzzles in shuffled order were re-scored at 100,000 nodes.
  Mean absolute candidate differences were 0.01985 and 0.018. Respectively
  4/73 and 2/100 pairs reversed among pairs separated by over 0.02 at both
  depths. Each suite had one position where the shallow winner lost over
  0.02 against the deeper best candidate. The deeper search is approximate too.
- Confidence chooses the cycle with largest top legal probability. Majority
  and mean logits break ties by legal index. The random legal expectation
  is exact for endgames and puzzles. General random moves remain unscored.
- Earlier-better frequency counts positions where any earlier top move beats
  the last by more than tolerance (zero for exact and puzzle labels). Mean gap
  includes all positions and uses the raw difference. Hindsight uses only the
  sequence of top moves. Mean logits may introduce a different move.
  The cost envelope uses normalized cycles and perfect future knowledge.
  Bootstrap intervals reflect sampling variability conditional on these
  labels. They exclude systematic teacher error and upstream data overlap.
- Batch times include encoding and all decodes. Single-position profiles
  measure fixed horizons on the same 100 positions, plus separate per-cycle
  timelines for those positions. First calls include warm-up effects within
  a loaded process. No clean process startup benchmark was taken.
  The pilot does not establish live controller savings or playing strength.

