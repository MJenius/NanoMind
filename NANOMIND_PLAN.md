# NanoMind — Canonical Research and Implementation Plan

**Version:** 1.0 (2027-01-01)  
**Owner:** Mevin Jose  
**Status:** Planning only; no implementation, checkpoint, benchmark, or result verified locally.

**Working title:** NanoMind: Learning When to Think, Stop, and Recall Under Limited Computational Budgets

This document preserves the agreed research direction. Targets are not results. Changes to scope, research question, or non-negotiables require owner approval; implementation details may evolve with documented evidence.

## 1. Research identity and non-negotiables

NanoMind studies efficient neural decision-making in chess, rather than trying to build the world's strongest conventional chess engine.

**Question:** Under a fixed computational budget, can a tiny recurrent neural policy learn when further inference helps, when to commit its current answer, and when to recover a better earlier answer, without expanding a chess search tree?

**Hypothesis:** Intermediate predictions can fluctuate in quality. A lightweight learned metareasoning controller with decision retention may achieve a better quality–compute frontier than always using the last iterate, naive early exit, or simple aggregation. This is falsifiable, not a promised improvement.

- CPU-only, zero additional spend on the owner's i5-1240P/16 GB laptop (confirm hardware before reporting timings); no dedicated GPU, paid APIs or cloud compute. Optional free compute must never become essential.
- Start from released compact pretrained models; no large-scale distillation or self-play from scratch.
- No explicit tree search, Stockfish calls, tablebase queries, external move APIs, or teacher labels at NanoMind inference time. Legal move generation/masking are allowed. Stockfish/tablebases are offline labeling/evaluation tools and separately identified benchmark opponents.
- Three mandatory ingredients: adaptive iterative inference, decision retention, learned stop/selection. A chess GUI, conventional engine, LLM prompt, generic early-exit classifier or API wrapper is not a replacement.
- No fabricated results, guaranteed Elo, novelty, state-of-the-art accuracy or accepted paper.
- Work only in the NanoMind project folder; no modifications to other projects or resumes. Preserve a runnable local CPU demo and reproducible experiments.

## 2. Research lineage and contribution

Primary starting point: Akrit Woranithiphong, [Tiny Chess Networks Without Explicit Search](https://arxiv.org/abs/2612.45989), preprint December 28, 2026; [repository](https://github.com/AkritW/tiny-chess-networks), [weights](https://huggingface.co/akritw/tiny-chess-networks). It studies compact searchless networks including shared-block looping. Upstream repository is Apache-2.0; confirm licensing, revision, and notices of each concrete code/weight asset before redistribution. Its existing browser demo is not NanoMind's contribution; design a distinct UI.

| Prior work | Relevance |
|---|---|
| [Adaptive Computation Time, Graves (2016)](https://arxiv.org/abs/1603.08983) | Learned variable computation predates NanoMind. |
| [PonderNet (2021)](https://arxiv.org/abs/2107.05407) | Learned halting and accuracy-cost balance. |
| [Can You Learn an Algorithm? (2021)](https://arxiv.org/abs/2106.04537) | Recurrent computation extrapolation, including chess. |
| [Logical Extrapolation Without Overthinking (2022)](https://arxiv.org/abs/2202.05826) | Studies overthinking, input recall and progressive training; distinct from selecting an earlier answer. |
| [Iterative Inference in a Chess-Playing Neural Network (2025)](https://arxiv.org/abs/2508.21380) | Shows intermediate chess predictions can discard correct decisions. |
| [Amortized Planning with Large-Scale Transformers (2024)](https://github.com/google-deepmind/searchless_chess) | Searchless chess distillation, ChessBench; larger models/data are comparison context, not a dependency. |

**Proposed contribution:** a controlled investigation of joint decision retention and cost-aware action control for extremely small recurrent searchless chess policies, with a reusable trajectory benchmark, calibration, deployment-aware evaluations, and faithful interactive traces. The simultaneous three-action policy is a candidate method, not an established novelty claim. Extend the literature review before manuscript submission. Never claim to invent recurrence, overthinking, searchless chess or early exits.

## 3. Architecture: NanoMind Core / Bench / Lab

- **Core:** position encoder, frozen recurrent backbone, per-cycle neural policy, retained candidates, learned controller, CPU/browser runtime.
- **Bench:** immutable data splits, independent labels, trajectory extraction, baselines, statistical analysis, matches and artifacts.
- **Lab:** browser-local research workbench using the same Core/controller and verified Bench outputs.

### 3.1 Checkpoint audit (before controller implementation)

1. Review upstream configs/code and checkpoint hashes. Pin precise commit/revision, license, policy indexing, input features, original recurrence count and training/evaluation limits. Do not execute unreviewed remote code.
2. Select a genuinely looped released network, ideally sub-million parameters, with weight sharing and readable per-cycle outputs. Select a second looped size/config for generalization if feasible. A one-pass model is a comparison, not the recurrent backbone.
3. Implement adapter initialize(position), step(state), decode(state), and legal_mask. Reproduce native final iteration logits and moves within documented tolerance. Test validity of intermediate readouts; if a separate readout head is needed, train only on training data, report size/compute, and compare against native readout.
4. Smoke-test native fixed-cycle quality, legality, state independence, CPU time/RAM, and different cycle counts. Main experiments stay within the trained recurrence regime; beyond-native cycles are labeled extrapolation experiments.
5. If checkpoint is unavailable, unlicensed or not actually iterable, try another verified recurrent model. If none works, request approval for narrowly scoped CPU-trained tiny shared-weight recurrent fallback. Never fake recurrence by repeating identical feed-forward inference, or silently substitute search.

### 3.2 Trajectory and memory

Encode x once. Apply shared recurrence h_t = F_theta(h_(t-1), x) (or exact upstream recurrence), decode p_t, and mask illegal moves. At each t record:

- current legal move, ranked legal logits/probabilities, entropy/margin;
- previous move changes, stability, distribution drift, calibrated predicted quality if available;
- retained move(s), originating step and estimated quality;
- controller action/scores, remaining budget, measured step and cumulative compute;
- offline-only labels and outcome for evaluation, never runtime features.

Maintain a small set of distinct candidates, starting with one retained incumbent plus the current answer; compare K=2/4. Causal learned/calibrated quality scorer ranks candidates; confidence alone is not chess quality. Store move, position identity and sufficient metadata, not state from a different position. Retention across iterations is required; latent reuse across moves is optional later.

### 3.3 Canonical three-action semantics

| Action | Behavior |
|---|---|
| THINK_MORE | Continue the recurrence within budget, preserving eligible retained candidates. |
| KEEP_ANSWER | Stop and return the current candidate. |
| RECALL_ANSWER | Stop and return a candidate retained from an earlier iteration; log its origin. |

Memory updates are separate and causal; prevent blind overwriting. Mask RECALL if no distinct legal retained candidate exists; mask THINK_MORE at budget exhaustion. On a nonterminal board return a legal move; on terminal board return no move. On timeout/runtime error after a legal candidate exists, use an eligible fallback and log the cause. If none exists, surface failure. Reserve time for action/bookkeeping; measure overruns instead of promising real-time deadlines.

Conceptual loop:

    state = backbone.initialize(position)
    memory = empty
    for t in 1..max_cycles:
        if insufficient_budget_for_step: break
        state = backbone.step(state)
        current = legal_masked_decode(state, position)
        features = causal_features(current, memory, prefix, budget)
        action = mask_infeasible_actions(controller(features))
        if action == KEEP_ANSWER: return current
        if action == RECALL_ANSWER: return select(memory)
        memory = update_memory(memory, current, features)
    return best_estimated_eligible_candidate  # logged fallback

### 3.4 Learning policy on a CPU

- Freeze the backbone. Collect full trajectories once and cache them; label each distinct candidate per position once. Train on cached features, not repeatedly on full model.
- Start with logistic regression or compact 1–2-layer MLP (16–64 hidden units) and causal quality ranking / continuation value estimates. Compare confidence heuristic, linear and small learned models. Count controller parameters, bytes and overhead.
- Independent label q(x,m): exact tablebase mover-relative WDL where applicable; otherwise teacher expected score (WDL) or benchmark correctness. Do not pool incomparable units. Correct mate, DTZ and 50-move handling.
- Optimize utility U = q - lambda * cost, with clearly defined normalized cost. Offline full trajectory can supply hindsight optimal actions for finite horizons (dynamic programming or equivalent). Future labels are training targets only. An unrestricted hindsight oracle is an upper bound, not achievable controller output.
- Fit ranking and stop/continue heads or equivalent three-action classifier on train. Tune cost penalty, memory, thresholds/calibration only on validation; test frozen. Evaluate deployed policy's actual memory limitations instead of pretending oracle retention is available.
- Compare imitation of oracle actions and cost-sensitive prediction; try RL/offline policy learning only after evidence of remaining headroom. Optional lightweight backbone adapters, input recall or stability regularization only after frozen baseline; match parameter/training cost when comparing.

## 4. NanoMind Bench

### 4.1 Data

Planning ranges (not achieved counts); expand only after profiling:

| Suite | Pilot | Expanded if feasible | Reference |
|---|---:|---:|---|
| Exact endgames | 500–1,000 | 5,000+ | Local 3–4-piece Syzygy WDL/DTZ; [probing docs](https://python-chess.readthedocs.io/en/stable/syzygy.html). |
| Tactics | 500–1,000 | 3,000–10,000 | [Lichess puzzles](https://database.lichess.org/), stratified by rating/theme. |
| Middlegames/general | 1,000–2,000 | 5,000–20,000 | Public game positions across phases, openings and material; offline fixed-config Stockfish labels. |
| OOD/stress | 200–500 | 1,000+ | Later-date games, legal unusual positions, promotions, castling, en passant, repetition/50-move edge cases. |
| Games | 20–40 paired games, debug | 100–300+ paired games | Paired starting openings, swapped colors, saved PGN; scale if uncertainty wide. |

Use immutable seeded train/validation/test manifests, source/license/hash/date and label provenance. Group by originating game/puzzle; deduplicate transpositions/position identity, including draw-relevant history. Freeze splits before fitting. Keep pilot/tuning separate from final test and report unknown upstream training overlap; use independent endgames and later-date games where practical without claiming guaranteed decontamination.

Only acquire small relevant tablebase files, including capture/promotion dependencies. Record exclusions and missing references. On puzzles apply initial setup move before scoring; first move accuracy is not full puzzle solving. Audit alternative correct moves separately.

Pin teacher version, binary, nodes, threads, hash, mate mapping, score perspective and MultiPV settings. Score distinct candidates with a fixed per-move procedure (e.g. restricted root move). Audit teacher quality on a stronger-label subset. Teacher scores are approximations, exact tablebase WDL is separate; report ties and uncertainty. No oracle/teacher access during production inference.

### 4.2 Mandatory baselines

- Fixed-depth t=1,2,4, native T, and other valid cycle counts; compare all intermediate fixed choices.
- Confidence/margin/entropy exit and stability/patience exit, tuned on validation.
- Random stopping with matched expected cycle count; random legal baseline as sanity check.
- Last-answer, confidence-selected prior answer, majority vote/logit aggregation.
- Strong learned current-only halting baseline, learned retention at fixed compute, combined controller.
- Memory-unlimited and memory-limited oracle retrospective selection and oracle halting as unattainable upper bounds.
- Native one-pass/looped upstream models as references, external Stockfish at fixed small time/node or strength settings in clearly separate comparisons. Configured opponent rating is not measured human Elo. Maia or second compact policy if feasible.

Compare on identical data and same backbone/encoder/mask when applicable; distinguish external engine comparisons from neural-only comparisons.

### 4.3 Metrics and statistics

For independent q_t, t=1..T, fix meaningful epsilon on validation (zero for exact correctness/WDL; declared tolerance for teacher labels).

- **Overthinking:** max(q_1..q_(T-1)) - q_T > epsilon. Severity = max(q_1..q_T) - q_T. Report prevalence and severity by horizon and suite, not selected examples.
- **Recovery:** fraction of overthinking cases recovering earlier lost quality within epsilon; report denominator, mean improvement and harmful recall. Distinguish actual backward recall from stopping before degradation.
- **Missed improvement:** regret against best attainable candidate under allowed horizon; measure premature stops in tandem with recovery.
- **Primary:** independent move quality and exact WDL preservation / puzzle correctness on respective separate suites; quality–compute Pareto frontier and matched-budget pairwise differences.
- Secondary: regret, top-k agreement, severe blunder rate (predeclared threshold), Brier/reliability/ECE with binning, recall/continuation precision, phases/themes, legality, p50/p95/p99 latency, throughput, peak process RSS, model/controller sizes and parameter count (shared weights and nonzero count separately).
- Games: W/D/L, score, paired uncertainty, optional relative Elo with interval and caveats; record all PGNs and failures.
- Count encoding, backbone recurrence, decoding, features, controller and memory costs. Report actual CPU/wall latency and recurrence budgets separately; equal cycles do not automatically mean equal latency. Estimate MAC/FLOP only with stated assumptions. Same hardware/thread caps/power/runtime configuration, warmup, multiple repeats, cold vs warm; no concurrency advantage. Match mean cost (initial +/-5% tolerance, frozen before test) and hard per-move limits; separate training and inference cost.
- Paired bootstrap over independent game/source groups, 95% intervals, sample N, paired differences; >=3 controller seeds where practical. For gameplay group by paired opening. Declare primary endpoints and transparently report exploratory comparisons. No tuning on final test or hiding exclusions.

### 4.4 Acceptance and falsification gates

A. Reproduce native baseline, intermediate readout and legal/terminal behavior.  
B. Quantify overthinking and oracle headroom on representative data. If rare/negligible, verify on another model, report negative finding, do not cherry-pick.  
C. Test whether learned controller shows genuine Pareto gain over strongest matched-budget baseline. Initial practical targets: >=10% lower mean cycles/latency with no meaningful quality loss, OR >=1 percentage-point absolute gain in primary correctness at matched compute. Calibrate relevance after pilot and freeze before test. Targets not promises; require uncertainty intervals, severe-blunder/OOD checks.  
D. At least two budget regimes, preferably second backbone; ablate retention, halting, scorer, memory size, features, penalty and overhead. If simpler baseline wins, show it and report null results.  
E. Browser/quantized model independently passes parity, legality, and cost-quality checks.  
F. Gameplay evidence where feasible, reproducible commands, provenance/model/data cards and actual report. Explicitly mark incomplete tests.

## 5. CPU-first execution

- Start with measured machine profile and modest 2–4 CPU threads (single-thread regime also benchmarked); try to stay under ~8 GB process RAM and initial ~5 GB project artifact disk budget. Profile before estimates, cap resources, avoid thermal/concurrency bias.
- No full ChessBench/Lichess archive or full 7-piece tables. Select small checkpoints and subset/stream data, cache trajectories and distinct teacher scores, resume failed/paused labeling via incremental checkpoints.
- Suggested stack: Python 3.11+, PyTorch CPU, NumPy/scikit-learn, python-chess, pytest, simple Parquet/SQLite or compressed experiment cache. Pin actual dependency versions after upstream audit.
- Export single recurrent step + state/decoder to ONNX where feasible; use ONNX Runtime Web WASM or parity-checked lightweight local runtime. Browser CPU mandatory, WebGPU optional only. Quantization (int8, upstream fp16/sparse) after reference correctness; measure actual accuracy, file footprint and latency, never assume smaller = faster.
- No hosted model call, expensive service, required authentication, database infrastructure or microservices. Static client with local weights; optional free static hosting after validation.

## 6. NanoMind Lab — original visual demo

An original chess research workbench, with board and observed iteration timeline primary; do not reproduce upstream UI.

1. **Play/analyze:** interactive legal board, FEN, move history, compute-budget slider, step/run, compare fixed depth and NanoMind. Actual model and runtime shown.
2. **Reasoning timeline:** candidate moves per computed cycle, arrows scoped to active step, top probabilities/margin, elapsed time and budget, THINK/KEEP/RECALL with source step. Actual instrumented trace, not fabricated chain-of-thought. Independent teacher scores only labeled offline.
3. **Overthinking challenge:** held-out trace replay, include wins/failures/neutral examples, compare last answer to retained answer, clear live vs prerecorded labels. Publish selection criteria and aggregate frequency.
4. **Equal-compute arena:** paired policy games on same backbone, cost counters and W/D/L from verified PGNs. Live browser matches optional after parity, otherwise honest replay.
5. **Research view:** actual Pareto curves, calibration, overthinking and ablation charts, linked to versioned artifacts; no simulated metrics passed off as results.

Suggested TypeScript + React/Vite with chess.js checked against reference legality, web worker for responsiveness, keyboard controls, responsive layout, original/licensed pieces, JSON trace and PGN exports. No mandatory server.

**60–90 second demo:** select verified position with intermediate disagreement, run comparable-budget policies, show result and actual recall if it occurred, reveal offline reference and measured cost, open aggregate comparison and parameter footprint. If there is no recovery, demonstrate documented failure/null finding instead.

## 7. Repository and engineering contract

Planned layout (do not create empty scaffolding solely for optics):

    AGENTS.md
    NANOMIND_PLAN.md
    README.md
    pyproject.toml
    configs/                     # pinned data/model/experiment parameters
    src/nanomind/core/            # encoding, recurrent adapter, legal policy
    src/nanomind/controller/      # memory, causal features, learned decision
    src/nanomind/bench/           # data, labels, baselines, evaluation
    src/nanomind/runtime/         # export/parity
    tests/
    scripts/                     # acquire, trace, profile, train, evaluate, export
    data/                        # local-only downloads and manifests
    artifacts/                   # local runs and small selected release artifacts
    web/                         # NanoMind Lab
    docs/STATUS.md
    docs/DECISIONS.md
    docs/EXPERIMENTS.md
    docs/MODEL_CARD.md
    docs/DATA_CARD.md
    docs/RESEARCH_REPORT.md

Every experiment: config and hash, source revision, model/dataset hashes, seed, device/thread info, N/exclusions, failures and outputs, pilot/final status. Ensure reproducible commands and append-only run ledger; raw traces immutable. Create .gitignore before downloads. No commits/pushes unless requested. Do not redistribute assets without license.

Essential tests: legality/mask mapping and promotions/castling/en passant/draw/terminal handling; native parity and state reset; retention/action constraints; causal feature prefix invariance and no label leakage; strict cycle counts, timeout and fallback; deterministic data manifests/seeds; teacher score perspective, WDL/DTZ and mate handling; metric correctness; CPU/browser parity with tie tolerance; runtime independent of network/teacher. Integration skips explicitly marked, never counted as passes.

## 8. Delivery sequence (gates, not promised dates)

| Phase | Deliverable and exit condition |
|---|---|
| 0. Research setup | Sources/licenses/revisions, hardware, minimal reproducible environment, model adapter, status/experiment ledgers. |
| 1. Baseline + feasibility | Native parity, profile, pilot trajectory/labels, overthinking prevalence and oracle headroom; gates A/B. |
| 2. Core method | Three-action controller, retained memory and causal features, cached training, heuristic/learned comparisons, calibration. |
| 3. Scientific evaluation | Freeze protocol then run held-out tests, matched compute, strong baselines, ablations, multiple budgets/seeds, matches, uncertainty; gates C/D/F. |
| 4. Real demo | Export, validate CPU/browser parity; Lab and trace replay, actual results, offline and accessibility verification; gate E. |
| 5. Release | README/model/data cards, research report, reproducibility commands, demo and resume evidence. |
| 6. Optional extensions | Game-level compute bank (equal-total-budget evaluation), persistent cross-move state reuse, lightweight recurrent fine-tuning, compression, transfer to another sequential domain. Only after core validation/resource review. |

Immediate milestone is Phase 0 and small Phase 1, not the website. Once trace schema stabilizes, UI may proceed without inventing metrics. Update status at each milestone and blocker.

## 9. Portfolio and resume

NanoMind should earn a place on the AIML/Applied AI resume through measured research and an impressive honest demo, not by automatically displacing AI Data Analyst, Demand Forecasting, AEGIS or UnderdogAI. Those projects demonstrate breadth, applied ML and systems; NanoMind adds efficient neural inference, empirical methodology and metareasoning. Compare against actual current resume/project evidence once done; do not edit resumes here.

Claim templates (placeholders only until verified):
- Designed a CPU-only adaptive recurrent chess policy with learned halting and decision retention on an attributed compact pretrained backbone.
- Evaluated [N] positions and [N] paired matches using exact/teacher references, matched budgets, strong baselines, ablations, and confidence intervals.
- Achieved [actual quality/cost difference vs comparator] under [hardware/budget and interval], or state verified null finding.
- Deployed a parity-tested [measured size] browser-local neural runtime with instrumented per-cycle visualization.

Never claim training upstream weights, grandmaster Elo, universal reasoning, publication acceptance, or performance without evidence.

## 10. Anti-drift handoff

1. Read this file, AGENTS.md and actual repository/status. Separate planned, implemented, tested, measured, blocked.
2. Continue earliest incomplete gate unless directed otherwise. Preserve the research question, no-search rule, CPU/zero-spend constraint and three-action controller.
3. Verify exact artifacts, config, test count, sample size and comparator before asserting any metric. Log meaningful decisions and experiments; never silently overwrite final test splits, baselines or negative results.
4. Protect final test independence; tune on validation only. New tuning on final test requires a fresh untouched test and amended protocol.
5. Report feasibility, licensing, performance and export blockers honestly; propose bounded alternatives. No fake outputs, hidden search/teacher, paid dependency, or novelty overclaim.
6. Work only in this project; get owner approval before altering non-negotiables or increasing resource scope. At each handoff update status with exact commands/results, limitations and next concrete task.

## 11. Current status / next action

The folder was empty and not a Git repository at planning start. Phase 0 setup is now tracked in [docs/STATUS.md](docs/STATUS.md), the detailed setup sequence in [docs/PHASE_0.md](docs/PHASE_0.md), and the source manifest in [configs/sources.json](configs/sources.json). Consult the current status before continuing. No research gate is considered passed without its evidence.
