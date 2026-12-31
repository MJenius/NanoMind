# Phase 1 - baseline and feasibility

**Status:** planned, not executed (2027-01-01). Starting revision: `c4a3df2`.
This operational plan implements Phase 1 of [NANOMIND_PLAN.md](../NANOMIND_PLAN.md).
It does not change the canonical research question, constraints, or acceptance gates.

## 1. Question and evidence we have

Does the frozen searchless policy sometimes improve and subsequently discard a better
move during its trained recurrent cycles? Is the recoverable quality large enough to
justify investing compute in learned retention and halting in Phase 2?

Phase 0's local setup artifact (`artifacts/setup/phase0-model-runtime.json`) records:

| Backbone | Native horizon | Native batch ms/position | Traced batch ms/position | Argmax changed at least once |
|---|---:|---:|---:|---:|
| 16k | 4 | 8.944 | 8.928 | 190/256 |
| 123k | 16 | 41.683 | 43.588 | 229/256 |

These are batch smoke timings at one thread and raw FENs from a puzzle prefix, not
single-position latency or puzzle correctness. A move change is not evidence of
overthinking. Both backbones already have native final-cycle bitwise parity on the
Phase 0 fixtures. The upstream names denote nonzero-weight tiers, not total
parameters. Keep both frozen, use 123k as primary and 16k as independent backbone
comparison (not an independent dataset). 8k is optional, not needed for this gate.

## 2. Work packages, in dependency order

### 1.1 - Trustworthy recurrent inference (Gate A)

- Re-run Phase 0 asset/hash and native parity checks in the documented environments.
- Factor the existing adapter into initialize, single step, and decode without
  changing operation order, loop embedding, momentum, input injection or legal mask.
  Keep the full-trace API as a reference wrapper; reject cycles outside 1..native T.
- Audit parameter counts (total/nonzero), checkpoint bytes and model hashes.
- Unit/integration cases: bitwise full-horizon parity with native, prefix parity,
  interleaved/reset states, legal move-index round trips including castling, en
  passant and underpromotion; terminal empty masks must yield no move, not argmax
  of sentinel logits. Preserve upstream claimable-draw semantics and history.
- Run single-position warm/cold profiling at one and two threads, repeated with
  fixed settings, and batch trajectory extraction profiling separately. Capture
  encode, recurrent computation, decode, bookkeeping, end-to-end p50/p95/p99,
  batch throughput and peak process RSS. Fixed-depth reference should decode only
  its final cycle; full-trajectory extraction decodes all cycles. Do not conflate
  their costs. Compare all supported horizons on identical positions.

### 1.2 - Pilot manifests and provenance

Use existing local assets before considering any new downloads. Freeze seeded
sampling and IDs before evaluating neural outputs. Suggested counts are caps,
not achieved results.

| Suite | Pilot target | Labels / purpose |
|---|---:|---|
| Exact endgames | 500 existing positions | KQvK/KRvK; existing all-legal-move Syzygy WDL, independently validate root and child labels |
| Tactics | 500 | Seeded stratified sample of local puzzle prefix; apply setup ply; first solution move match as a separate objective |
| General positions | 1,000 | Seeded sample across games, opening/middle/endgame bins; fixed-node offline teacher |
| Stress | 200 | Rule edge cases (incl. history/repetition, promotions, castling, en passant), legality/robustness; quality labels only where suitable |

Smoke first on 32 across suites; then label a 64-position general/tactics subset
to profile and audit the teacher. All observed rows in these pilots are **development
only** (including the 500 existing endgames); no final test claims or tuning there.
The 20,000 puzzle and 2,000 game prefixes are local, not representative random
samples of Lichess. Stratification within a prefix does not fix prefix bias.

- Reconstruct puzzle positions after the first listed move; preserve game replay
  and draw history rather than round-tripping all positions through FEN.
- Record source identity (game/puzzle ID or generator seed), ply, sampling strata,
  normalized board identity, full FEN, history or history reconstruction record,
  eligibility/exclusion reason, source digest, split role and manifest hash.
- Audit cross-suite duplication/transpositions conservatively using board identity
  (placement, turn, castling, legal en passant), and keep additional history/
  draw-state identity for correct inference/label caching. Connect records sharing
  a source game or transposition group before future split assignment; no groups
  crossing train/validation/final holdout. Consider endgame symmetry grouping.
  Report actual unique counts, not target counts, and dedup effects.
- Upstream docs describe training on >103M Lichess evaluation positions and a
  separate rated PGN repetition dataset but do not identify a usable cutoff or
  full membership manifest. ChessBench overlaps our puzzle prefix already. Audit
  available upstream metadata and known benchmark IDs/positions; never equate
  removing known overlaps with proven pretraining independence.
- Propose a new held-out source for Phase 3: later-than-verified-upstream-release
  games when available with provenance, plus fresh separately seeded exact
  endgames. Check against development groups, and explicitly report residual
  generic position overlap with unknown upstream training. If cutoff/membership
  remains unverifiable, classify Lichess evidence accordingly, do not promote it
  to independent test. Avoid acquiring full archives. Final test remains unopened
  for model development; Phase 2 uses group-disjoint development train/validation.

### 1.3 - Cache actual trajectories

Both networks, same pilot positions, every supported cycle. Store per-position
and per-cycle rows in versioned, immutable local artifacts with schemas and hashes.
Use compressed arrays for full legal logits aligned to move indices so aggregation
and future causal feature experiments are possible; do not retain full hidden
states by default. Record rank/top candidates, current move (UCI), probabilities
over legal moves, margin, entropy, changes/stability, distribution drift, cycle
and cumulative measured cost. Handle terminal positions separately. Label tables
are separate from inference traces. Preserve enough information to reconstruct a
prefix without future cycles. Store explicitly whether profiling is batch or
single-position. Validate finite values, probability normalization, legality,
cycle completeness, deterministic moves, decode parity and trace/label joins.

### 1.4 - Label candidate quality offline once

- Union distinct per-cycle argmax moves from both models per position. Reuse
  labels for duplicate candidates only if the complete evaluation position and
  history, teacher config, and label method match. Also include all additional
  moves selected by planned vote/aggregation baselines before finalizing label
  coverage. No teacher calls in the inference module.
- Endgames: mover-relative exact WDL, use the child score with sign reversed,
  check root best WDL, terminal and draw handling. Keep DTZ separately (not a
  comparable quality unit); interpret 50-move and cursed/blessed outcomes
  explicitly. Existing fresh counters/history are a limitation, not a guarantee.
- Tactics: exact match to first intended solving move after setup; audit
  alternative good moves with independent teacher when available. Do not call
  first-move accuracy full puzzle solving.
- General: Stockfish 19 binary hash, one thread, 64 MiB hash, provisional 10,000
  nodes per restricted-root candidate; clear search state between candidates
  (verify actual UCI behavior), fixed settings and candidate ordering, save UCI
  score/PV, WDL perspective and actual nodes, failure status and version. Prefer
  expected score (W+0.5D, normalized from mover-relative WDL); handle mate/terminal
  cases and test color reversal. Keep centipawn/mate values for diagnostics.
  Do not claim exact game-theoretic truth from Stockfish.
- On a seeded stratified subset (initial 64 positions, or smaller if cap binds)
  repeat at 100,000 nodes; quantify ranking flips, expected-score differences
  and label disagreement. Pilot teacher epsilon starts at 0.02 expected score,
  explicitly provisional; revisit using the audit and record all versions.
  Exact WDL and binary puzzle correctness use epsilon=0.
- Cache incremental completed jobs by source/config hash; resume without
  overwriting completed evidence. Fail or record exclusions for incomplete
  labels, never substitute missing values with losses/draws.

### 1.5 - Fixed baselines and retrospective headroom (Gate B)

For each suite/model/horizon separately, calculate:
- fixed last iterate at every t (headline t=1,2,4,8,16 when supported);
  legal random sanity baseline, confidence-selected previous answer, majority
  vote and mean legal logits at fixed horizon (deterministic ties);
- label quality curve by t, change frequency, improvement and degradation
  transitions, harmful and neutral changes, lost-then-recovered trajectories;
- overthinking prevalence: max(q_1,...,q_(T-1)) - q_T > epsilon;
  severity: max(q_1,...,q_T) - q_T; regret and best-vs-last differences;
- unrestricted hindsight oracle quality at each horizon, plus offline
  cost/quality envelope maximizing q_t - lambda * normalized cycle cost across
  prefixes. These are unattainable upper bounds with future information, **not**
  a learned controller or feasible live policy. No oracle-driven memory update
  presented as a runtime result. Memory-limited learned comparisons in Phase 2.
- Compare actual paired differences with 95% group-bootstrap intervals
  (seeded 2,000 resamples initially), N positions and independent groups, ties,
  exclusions and separate suite/model results. No pooling exact WDL, puzzle
  accuracy and teacher expected score. Exploratory pilot intervals, not final
  confirmatory evidence. Include successes, failures and neutral trajectories.

Produce per-cycle fixed quality and cost plots, overthinking frequency/severity,
oracle-vs-final headroom, by-suite/phase sensitivity, and representative honest
trace examples. Do not infer adaptive wall-time savings from oracle cycle counts.

## 3. CPU budget and execution policy

Use one teacher process, one thread; model inference can use 1-2 threads initially.
Run sequentially rather than competing for laptop CPU; cap process RSS at ~8 GiB
and total project artifact budget at ~5 GiB as specified in the canonical plan.
Measure free disk before expansion. No paid APIs, cloud, GPU, new large datasets,
or backbone fitting. For 2,200 positions the Phase 0 traced batch rate implies
roughly 116 seconds of combined model tracing alone (2,200 x 52.516 ms), assuming
the same throughput; not a full Phase 1 runtime prediction. Actual I/O, history,
serialization, teacher labeling and profile runs add overhead. Labeling is likely
the main cost: theoretical max 20 distinct argmax moves across both backbones
per position before dedup, plus aggregation moves. Measure seconds/candidate on
the 64-position subset; estimate remaining time using actual unique candidate
count and observed throughput. Use resumable labeling chunks, initially <=30
minutes each; checkpoint and report before expanding. Scale down pilot strata
transparently if runtime, quality, RAM, or disk gates bind; never silently drop
hard examples. Aim for a few coding sessions and laptop-local measured runs,
not a guaranteed completion date.

## 4. Proposed implementation and outputs

Names below are proposed, not existing commands/files. Reuse existing script
patterns and two environments. Use only local dependencies unless a demonstrated
need justifies a pinned free dependency.

| Component | Deliverable |
|---|---|
| `src/nanomind/adapter.py` | step/resume state plus unchanged reference trace |
| `src/nanomind/bench/` | manifest/sampling, trace schema, offline labels, metrics/baselines |
| `configs/phase1.toml` | seed, suites, teacher parameters, models, profiles, analysis version |
| `scripts/phase1_manifest.py`, `phase1_trace.py` | deterministic manifests, cached neural traces/profile |
| `scripts/phase1_label.py`, `phase1_report.py` | offline reference job/resume and paired analysis |
| `tests/` | parity/edge cases, split leakage, trace prefix invariance, quality perspective, cache and metric checks |
| `artifacts/phase1/<run-id>/` | config, manifest hashes, raw traces, label coverage, latency/RSS, metrics and plots |
| `docs/PHASE_1_RESULTS.md` | measured findings, limits, Gate A/B decision, reproduce commands |
| `docs/STATUS.md`, `EXPERIMENTS.md`, cards | current blockers/outcomes and append-only run history |

Use the native upstream env for trace/parity and NanoMind env for sampling,
teacher/metrics. Write actual reproducible invocations as scripts are added.
Record code revision or dirty-tree hash, source/model/data/config hashes, threads,
machine, seed, timing settings, N, exclusions, and artifact hashes in every run.
Raw local datasets, weights, and large artifacts remain ignored; retain compact
reproducibility summaries and checksums in tracked docs.

## 5. Exit decision

**Gate A:** native parity preserved, causal step prefixes match, all eligible
outputs legal, terminal behavior correct, profiles and artifact provenance present.

**Gate B:** quality-labeled pilot across required suites, complete candidate
coverage for reported policies, teacher audit, overthinking and oracle headroom
quantified with paired intervals and limitations. Gate B measures the phenomenon;
a null result is legitimate. Never manufacture headroom.

For the Phase 2 investment decision use the canonical target (1 percentage-point
absolute quality improvement at matched compute, or 10% compute decrease without
meaningful quality loss) as a practical scale check, not a Phase 1 result or
new threshold on all metrics. If oracle headroom is appreciable and credible
on a suite, proceed to a small learned controller; if weak/uncertain, examine
label noise, horizon and second backbone before deciding. If neither backbone
offers meaningful headroom under credible labels, document the negative finding
and discuss with owner before expanding scope. Phase 1 does not prove that
retention works, make Elo claims, or train a controller. No frontend, full matches,
quantization/export or resume edits in this phase.

**First executable step:** re-run parity and audit, refactor adapter into a
true incremental step API while preserving reference behavior, then establish
manifest and 32-position smoke run. Do not start a large labeling job before the
small end-to-end pilot and teacher-cost audit pass.
