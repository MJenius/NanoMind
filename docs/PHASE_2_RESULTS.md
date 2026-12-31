# Phase 2 development report

Run P2-01, 2027-01-01. Base ca64d63 plus local changes. See [tables](PHASE_2_METRICS.md)
and [design](PHASE_2.md). No independent test, playing strength or deployment
claim. The frozen 123k and 16k policies are Akrit Woranithiphong's upstream
models. All fitting and profiling ran on the local CPU.

## Decision

Keep fixed-depth inference as the reference. Advance the controller as an
experimental candidate only. On 300 development games, with penalty 0.1,
pairwise scoring, K=2, seed 17 and 16 hidden continuation units, the 123k
joint policy averaged 12.97 cycles and 0.51205 expected score. Native final
scored 0.51091, fixed 13 scored 0.51357. The paired difference against a
cycle-matched mixture was -0.00095 (95% interval -0.00961 to +0.00686).
There were two recalls, both within the teacher tolerance. The corresponding
halting-only model scored 0.50996. At seeds 31 and 47 the joint scores were
0.51294 and 0.51179 while halting-only scored 0.51556 and 0.51050. Evidence
for a general retention benefit is weak. Aggregate mean logits scored 0.50245.
The full-depth pairwise memory could reach 0.51432, 0.51956 and 0.52820
with perfect choice from the actual K=1,2,4 retained sets, versus 0.52821
unrestricted. These bounds require offline knowledge.

On 150 validation puzzles a separate 16-unit puzzle scorer selecting at
cycle 16 reached 119/150, 120/150 and 119/150 across seeds, versus 114/150
final and 116/150 confidence. The gain is exploratory and small in count.
Do not route using suite identity. The general controller at penalty 0.1
matched 72% of puzzle first moves, losing four points versus full depth.
The primary exact suite remained at 500/500. The smaller model lost general
quality at the same penalty. No Phase 3 success gate has been passed.

Per-cycle decoding and selection consumed the cycle savings. Median one-thread
time on 64 games repeated twice was 34.52 ms adaptive versus 27.82 ms for
16 cycles with only final decoding. A follow-up trained separate models
observing cycles 4, 8, 12, 16 (123ks4). Decision features count observations.
At the same settings this reduced the full validation average to 11.20 real
cycles and 0.50264 score, with five severe losses versus native and zero
recalls. It exceeded a randomized neighboring fixed-depth baseline by 0.01644
but lost 0.00826 versus native, six puzzle points and four exact endgames.
On the latency subset it used 10.44 cycles, faster than 16 cycles but slower
than fixed 10. An initial sparse profile overlapped other work. Use only
sparse_isolated.json for the published comparison. Separate measurement
sessions have different fixed times. No broad latency win is established.

## Procedure

The verified development manifest has one source group and board key per row.
Group-preserving seed 20270101 stratification used Phase 1 ply and rating
bands. Training/validation sizes were 700/300 games and 350/150 puzzles.
The 500 simple endgames are evaluation-only. The 200 stress positions are
excluded from quality fitting and scoring. Phase 1 sampling and contamination
limitations remain. No final test cases were accessed.

History exposes only legal distribution statistics and candidate prefix evidence.
The ranker sees observed top proposals, and the memory admits at most K distinct
earlier moves. Repeated moves refresh their proposal origin. The live adapter
advances only through the selected stop. The sparse variant requires budgets
divisible by four. The time limit is cooperative with possible step overrun.
Features track historical statistics even for evicted moves, but only a new
top proposal can readmit them. All selection is local and searchless.

Three training folds supply out-of-fold rank scores for continuation fitting.
Pairwise ridge learns signed within-position differences outside 0.02. The
alternative ridge and MLP learn absolute quality. The two utility heads compare
the estimated value of continuing with stopping on the ranker's current choice.
The target is best future allowed stop utility less current stop utility, using
the same causal memory rule. Hindsight optimism remains possible. Cap and half-cap
training use seven penalties from 0 to 1. Policies use deterministic ties, KEEP
before RECALL and stopping before tied continuation. A separate masked logistic
classifier imitates oracle choices with utility-gap weights. Out-of-fold affine
calibration slightly worsened general ridge error. It remains diagnostic.
The 45-epoch neural runs emitted convergence warnings. Treat their results as
bounded fits. The pilot used 16-unit heads, without wider networks, board
features, fitted policy iteration or expanded data. Preserve this baseline
before any additional tuning.

Reported cycle matching uses expected randomization between neighboring dense
depths. Paired 2,000-resample intervals treat positions as independent groups
and condition on the observed cost. They exclude model selection, systematic
Stockfish uncertainty and seed variation. Full-depth mean-logit labels are
available. Shorter aggregation and random legal game moves may lack teacher
coverage and are omitted. Severe loss means over 0.20 below the full-cap
comparator. The validation sweep is exploratory. Freeze any new protocol before
independent evaluation and retain failures. Runtime timing includes encoding,
steps, decoding and controller work, excluding model load and game reconstruction.

## Reproduction from project root

Use Phase 1 assets and the two environments in STATUS.md. The original local
run uses artifacts/phase2 directly. Choose a fresh alphanumeric run ID for
repetition to preserve prior output. Stop on errors. The preparation and
training stages reuse completed files within a run, so use a new ID after
any data, code or configuration change. The summary regenerates the tracked
measurement document. Model filenames encode backbone, training suite,
ranker (pair, 0 ridge, 16 MLP), seed, K, recall margin and value head width.

```powershell
$env:NANOMIND_RUN="repeat01"
$env:PYTHONPATH="src;scripts"
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$n=".\.venv\Scripts\python.exe"
$p="vendor\tiny-chess-networks\.venv\Scripts\python.exe"
& $n scripts/p2_data.py
& $n scripts/p2_train.py
& $n scripts/p2_eval.py
& $n scripts/p2_challenger.py
& $n scripts/p2_baselines.py
& $p scripts/p2_profile.py
& $p scripts/p2_profile.py --sparse
& $n scripts/p2_verify.py
& $n scripts/p2_summary.py
& $n -m pytest -q
& $p -m pytest -q tests/test_adapter_parity.py
& $n -m ruff check scripts tests src
```

For live inference load the corresponding model JSON via
nanomind.controller.unpack and call nanomind.runtime.play(net, position,
model, h=16, penalty=0.1) with the matching upstream network and position
including history. It returns a decision and timing dictionary. The profile
script is an executable example. Training dependencies, labels and teacher
are unnecessary for the live controller. Keep raw models, traces, profiles
and hashed evaluation records local under artifacts/phase2.
