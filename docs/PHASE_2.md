# Phase 2 - learned metareasoning and decision retention

**Status:** original design, 2027-01-01. See [implementation and deviations](PHASE_2_RESULTS.md). Starting revision: ca64d63.
This is an operational proposal under [NANOMIND_PLAN.md](../NANOMIND_PLAN.md).
Keep the canonical question, three actions, frozen searchless backbone,
CPU-only and zero additional spend. Phase 3 owns final test and efficacy gates.

## 1. Evidence and design implications

Verified Phase 1 artifact hashes match [the published pilot metrics](PHASE_1_METRICS.md).
The 2,200 development positions, 44,000 cycle predictions and local label
cache already exist, occupying about 14.4 MB in artifacts/phase1.

Primary backbone: 123k nonzero weights (609,152 total), 16 native cycles.
Secondary: 16k nonzero weights, 4 cycles. Use the same controller design but
fit separately before trying cross-backbone transfer.

| 123k horizon | Puzzle first-move match, fixed / hindsight | Game expected score, fixed / hindsight |
|---|---|---|
| 4 | 44.4% / 52.6% | 0.4488 / 0.4807 |
| 8 | 62.8% / 75.0% | 0.4797 / 0.5088 |
| 12 | 68.8% / 81.0% | 0.4960 / 0.5190 |
| 16 | 76.8% / 88.8% | 0.5097 / 0.5302 |

All are development-pilot results. Hindsight uses future labels; an agent
cannot know the best move in advance. Full-horizon confidence selection
reached 77.4% puzzle match and 0.5095 game expected score. On general positions
80/1,000 earlier candidates beat the last by more than 0.02 expected score;
63 by more than 0.05, 50 by more than 0.10. The final 123k exact endgame
baseline preserved WDL on all 500 simple positions. Protect that behavior.
The pilot shows room for learning but also how easily harmful recalls could
offset gains, especially on general games. Most positions benefit from later
cycles overall, so indiscriminate early halting is a poor default.

## 2. Competing ideas and recommendation

| Candidate | Benefit | Risk / decision |
|---|---|---|
| Fixed-horizon learned retention | Directly tests whether better prior decisions can be identified | Cannot save recurrence by itself; implement first to isolate the effect |
| Confidence/stability adaptive exit | Cheap interpretable baseline | Confidence was weak at full horizon; may stop much too early |
| Separate learned ranker and continuation value | Interpretable scores, cost-aware and feasible on cached trajectories | Continuation targets can be optimistic; calibrate on actual rollouts. Recommended core |
| Direct three-action oracle imitation | Simple small classifier with masked actions | Class imbalance, hindsight bias and dependence on memory state; compare as challenger |
| Small recurrent controller over feature history | Can learn temporal patterns without many handcrafted statistics | Few independent positions and extra latency; try only after simpler methods plateau |
| Online RL/self-play or backbone fine-tuning | Could eventually improve policy and compute allocation | Confounds frozen-backbone research, CPU cost; defer |

The recommended method is **learned candidate ranking + bounded candidate
memory + learned continuation utility**. It explicitly exposes THINK_MORE,
KEEP_ANSWER and RECALL_ANSWER in real inference. Train compact linear/ridge
models first and compare 16/32/64-unit MLPs. More complex models must earn
their cost against the same validation protocol.

## 3. Data, isolation and training targets

- Verify Phase 1 checksums, trace-to-manifest alignment and label coverage.
  Never overwrite the Phase 1 run. Store immutable Phase 2 manifests and outputs.
- Make a seeded 70/30 development-train/validation split by source game,
  normalized board identity and transposition groups. Keep both backbones,
  every cycle, pair and budget of a position together; identify exact endgame
  symmetry groups where feasible. Stratify by suite and coarse source strata
  within grouping constraints; report actual counts. Rough expected counts
  before grouping: game 700/300, puzzle 350/150, exact 350/150. No final test
  yet. Validation has been exposed to aggregate Phase 1 results and is only
  for developmental selection. Stress data are legality checks.
- Grouped 3-fold cross-fitting inside training for candidate scores used to
  build action-training memory states. Each training position's trajectory
  gets scores from a ranker that did not fit that group. Do not fit scaler,
  feature selection, calibration or hyperparameters on validation by accident.
  Fit a final ranker on training only; evaluate the resulting end-to-end policy.
- General expected score (Stockfish 10k-node restricted-root WDL,
  mover-relative W+0.5D) is the primary deployment training objective.
  Compare teacher noise using existing 100k-node audit. Use tolerance 0.02
  for general move differences, sensitivities 0.05/0.10 and a provisional
  severe-regret threshold of 0.20 expected score against the comparator.
- Puzzle first-move correctness is a separate objective for a secondary
  specialist experiment. Never use puzzle labels, rating/theme/source ID or
  suite identity as runtime features. Evaluate the game-trained controller
  on puzzles and exact endgames without suite-specific routing, then report
  specialist experiments separately. A specialist is not the default chess
  policy. Exact preservation labels stay separate; use them for safety
  evaluation (and an optional separately reported exact training experiment).
- Never pool binary puzzle success, WDL preservation and expected score as
  interchangeable outcomes. If data are inadequate, expand only local
  development sampling with the same teacher target and provenance, after
  checking duplicates and measuring cost; no final-test mining.
- Start with candidate labels already collected (argmax moves). Extra
  aggregation baselines at shortened horizons can propose moves absent
  from Phase 1's full-horizon cache. Label those offline incrementally
  under the same teacher configuration or mark the comparison unavailable.
  Random legal game baseline likewise needs actual offline labels.
- Reserve fresh group-disjoint final test data for Phase 3. Existing Lichess
  membership/cutoff uncertainty still applies; report it explicitly.

## 4. Shared causal features

Build a pure NumPy feature extractor consumed by cached replay and live
incremental inference. Input is legal logits at the current cycle, position
features available to the board runtime, current cycle/budget and a small
causal history state. Runtime input schema excludes label fields and future
cycles. Avoid raw position IDs, full trajectories, target moves, native final
prediction, engine outputs, puzzle metadata and remaining features computed
from the future.

Initial features (fixed ordering, train-only scaling):
- progress t/native_T, t/hard_budget, remaining cycles, legal move count;
- legal softmax top probability/margin, entropy normalized by log(number of
  legal moves), total variation drift from prior cycle, argmax change count,
  stable-run length, distinct previous argmax count;
- candidate-specific current probability/rank percentile, max/mean observed
  probability, change from previous observation, age, number of times top-1,
  origin cycle and recent stability. For memory candidates their current logits
  are available from the same policy readout even when no longer argmax;
- optional cheap board/candidate descriptors: material counts, legal capture,
  promotion, castling/check flags if derivable without branching search.
  Compare policy-only versus board-aware features. No evaluating future boards
  with the backbone or teacher. No hidden-state features in first version.

Use stable softmax and deterministic ties. One legal move needs an explicit
zero entropy case. Peak/momentum history is accumulated only from the observed
prefix. Count preprocessing time as inference cost. No full hidden-state cache
needed. Prefer candidate-relative comparisons to memorizing position difficulty.

## 5. Candidate scoring and retention

At each cycle, score current top legal candidate and eligible earlier candidates.
First compare absolute expected-quality regression (binary probability for
puzzle specialist) with within-position pairwise learning. Train on candidates
proposed by the backbone, with candidate evidence from the actual prefix.
Weight by position to avoid dominating the loss with long repeated traces;
ties/noisy differences need a dead band or soft labels. Monitor ranking of
distinct moves within a position as well as calibration of absolute quality.
A pairwise score alone has no absolute utility units; calibrate or train a
separate expected-quality predictor before using it in value comparisons.

Begin with one retained candidate plus the current answer. Compare K=2/4
distinct retained candidates and unlimited historical oracle as diagnostics.
On THINK_MORE, merge the current candidate into memory after the action,
deduplicate by move, update metadata using only the observed prefix, and
evict lowest estimated quality using deterministic ties and optional validated
replacement margin. Retain origin cycle, last observed cycle and score.
Memory holds only candidates actually seen as top-1, never arbitrary newly
suggested legal moves. At action time RECALL can choose only a legal,
distinct move retained from an earlier cycle. Mask it if none. On KEEP,
return current. At every new position clear the state. No latent cross-move
reuse. Evaluate calibration and pairwise ranking on training/validation
separately, especially where distinct historical alternatives exist.

First experiment: hard budget T, no early exit, learned choose-current-or-recall
at the final cycle. Compare against native final, max-confidence retention with
the same memory limit, majority/mean logits, and a memory-limited oracle on the
actual causally retained set. Measure helpful/harmful/neutral recalls, quality
gain relative to last, oracle coverage lost to eviction, parameter footprint
and extra decode/feature cost. If the ranker cannot beat simple confidence,
retain that result and improve causal features or expand development samples
before trusting controller decisions.

## 6. Learned three-action policy

Run the same memory policy on each training trajectory at all allowed budgets.
The controller can act on current candidate and retained prior candidates.

At cycle t, hard horizon H, and lambda >= 0, use utility
U = q - lambda * t/H. Normalize compute by H for training. Keep and recall
terminal targets are q(current)-lambda*t/H and q(best eligible retained)-lambda*t/H.
The recall target must score the actual candidate selected by the retention
rule, not the best hidden label in memory. In the initial value-learning
formulation, predict the continuation target using available prefix features.

- Oracle continuation training target: maximum terminal utility at future
  s>t up to H under the fixed causal memory evolution, assuming future
  hindsight action choice. Can be calculated backward along cached trajectories.
  Mask infeasible actions. This target only exists offline and may overestimate
  realizable continuation. Use validation rollout utility and a continuation
  margin to calibrate it. An unrestricted historical oracle is a separate bound.
- Compare a linear regressor and small MLP that estimate continuation utility
  from prefix, candidate scores, estimated quality gap and remaining budget.
  Select maximum of calibrated estimated keep, recall and continue utilities.
  Include lambda in features or fit independently for a small lambda grid.
  Train with budgets H=4,8,12,16 for 123k and H=1,2,3,4 for 16k as feasible.
  Use lambda grid 0, .01, .03, .1, .25, .5, 1; additional values only if
  needed to bracket desired costs. Lambda scales quality units within suite.
  Freeze tuning range before any final test.
- Challenger: masked three-action classifier using the same constrained
  oracle targets with weighted cost-sensitive loss (regret of wrong action).
  Evaluate action masks and actual rollouts; classification accuracy alone
  is not a useful endpoint. Ties use earliest feasible stop and prefer KEEP
  over equal RECALL. For deployment ties between THINK and stop choose stop.
- If optimism remains substantial, use a bounded fitted-policy refinement:
  generate actual continuation returns by rolling out the previous learned
  policy on train-only cross-fitted trajectories, then refit continuation
  value. Preserve prior runs. At most two refinement rounds initially.
  This trains on realized limited-memory policy utility rather than assuming
  perfect future stopping. No unrestricted RL or live engine calls.

The real runtime uses incremental adapter initialize/step/decode only,
with the identical feature/memory code replay uses. A hard cycle cap is
enforced even if THINK scores highest; RECALL is masked if ineligible.
Terminal upstream positions return no move. For optional wall-clock limits,
check a monotonic clock before a new cycle, reserve overhead, and report
overruns (no claim of interrupting a step). On mid-run timeout/error return
an already observed legal candidate and log cause; if none was produced,
surface failure. Return action trace, move origin, cycles actually executed,
and time for encoding/step/decoding/features/scoring/memory. Never precompute
future cycles in live mode, even for convenience. Teacher imports remain
offline-only.

## 7. Experiment matrix and decision criteria

Train and tune on development only; run at least three seeds for stochastic
models (17/31/47); deterministic models need no invented variance.
Primary budget comparisons: low (4-8 cycles for 123k) and high (12-16).
Use every fixed horizon and validation-selected mixtures of adjacent fixed
depths and random stopping to match realized mean cycles; initial tolerance
+/-5%, hard cap fixed. Explicitly report any unmatched cost. Measure actual
warm single-position latency on CPU at 1/2 threads using same positions,
randomized/interleaved execution order, repeats and tail timings; compare
untraced fixed forward/partial forward, full per-cycle adaptive policy and
control overhead. Posthoc cache-replay cost is a cycle proxy.

| Experiment | Isolates |
|---|---|
| Fixed depth / matched random depth | Strength from plain compute |
| Confidence/margin/entropy and patience exits | Heuristic allocation |
| Confidence, majority and logit aggregation | Non-learned retention/selection |
| Learned current-only halting | Value of learned compute allocation without recall |
| Fixed-depth learned retention | Value of decision memory without early exit |
| Learned joint action policy | Combined method |
| K, scorer, feature, lambda and compute ablations | What earns its cost |
| Constrained oracle and unrestricted hindsight | Headroom, both unattainable |

For each variant report suite-specific quality, mean cycles, latency p50/p95/p99,
peak RSS, model/scorer parameters and bytes, severe degradation and regret
relative to matched baseline, paired group bootstrap 95% intervals, calibration
(Brier/reliability for binary quality; squared-error calibration for expected
score), action counts, recall precision and actual recovery vs premature stop.
Compare the denominator of overthinking positions at the same maximum allowed
horizon. Separate reaching an earlier better move via KEEP from actual RECALL.
Example traces include successes, failed recalls, premature stops and neutral
cases. Record both model variants, seeds and failed trials.

Phase 2 milestone: correct CPU-only controller with trained scorer and
three-action policy, reproducible development split/experiments, actual
measured costs, calibrated comparisons and honest negative results. The
canonical efficacy targets belong to Phase 3: at least 10% less compute
without meaningful quality loss, or at least 1 percentage point of absolute
correctness improvement under matched compute. For general expected-score
pilot use 0.01 absolute expected score as a practical effect-size scale,
not puzzle accuracy. Do not claim success solely from a selected development
result or an oracle. If smaller/simple models win or no genuine improvement
appears, document and reassess. Improve data and ranking before trying
expensive architectures. Preserve the three-action research method even if
it loses. No UI export or gameplay league is necessary before the controller
works; a few debug games are optional after runtime legality.

## 8. Implementation sequence and artifacts

1. Validate cached evidence, freeze split and config, create typed causal
   feature extraction and memory; tests for prefix invariance, tie behavior,
   candidate origin, distinctness and legality.
2. Implement scorer training and grouped cross-fitting; fixed-horizon
   retention experiment; scorer quality, calibration and failure analysis.
3. Implement cost-sensitive targets and learned actions; heuristic/current-only
   comparators and constrained oracle. Cached rollouts must stop consuming
   predictions at the chosen cycle.
4. Integrate real incremental inference, action masking and fallback. Test
   cached/live decisions with deterministic logits and native horizon parity;
   count real calls to step, no hidden future inference; test isolation from
   teacher/network/label files and each terminal/timeout path.
5. Run CPU profiling and development ablations; write results with artifact
   hashes, limitations and candidate configuration for Phase 3.

Proposed paths (not yet implemented): configs/phase2.toml,
src/nanomind/controller/{features,memory,scorer,policy}.py,
src/nanomind/core/ (incremental runtime integration as warranted),
scripts/phase2_{prepare,train,evaluate,profile}.py, tests/ and ignored
artifacts/phase2/<run-id>/. Reuse current adapter, dependencies and Phase 1
schemas. Save small portable parameter arrays/scaler/schema and model
metadata, rather than requiring a training framework in production.
Use existing NumPy/scikit-learn or CPU PyTorch; no new paid services.
Keep estimated sizes under the canonical resource caps. Log measured fit
time, memory and bytes before expanding data. No guaranteed runtime or
accuracy. Add exact reproduce commands and results as implementation proceeds.

Before Phase 3: select/freeze configurations based on development only,
define matched budget protocol and noninferiority thresholds, obtain fresh
evaluation manifests and preserve independent test access. Check license and
upstream contamination limitations. No commit, push, other-project or resume
edits in this planning step.
