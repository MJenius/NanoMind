"""Export small development tables without distributing models or raw data."""

import json
from pathlib import Path

import numpy as np
from p2_data import digest, root


def main():
    report = json.loads((root / "results.json").read_text())
    lines = [
        "# Phase 2 validation measurements",
        "",
        "See [protocol and interpretation](PHASE_2_RESULTS.md). General scores are expected scores, puzzles use first-move match, endgames use preserved WDL. All are development data.",
        "",
    ]
    for tag in ["123k", "16k", "123ks4"]:
        lines += [
            "## " + tag,
            "",
            "Joint and halt use penalty 0.1 and seed 17. Joint uses a 16-unit value head and pairwise ranker with two memory slots. Halt uses the same neural architecture with memory disabled. The last columns compare joint with randomized adjacent fixed depths at equal mean cycles. Intervals condition on the observed mean cost.",
            "",
            "| Suite | Cap | N | Fixed | Confidence | Halt | Joint | Cycles | Recall helpful / harmful / total | Joint minus matched [95% CI] |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for suite in ["game", "puzzle", "exact"]:
            for h, row in report[tag + suite].items():
                p = row["policies"]
                a = p["joint-game-pair-17-2-0.0-16@0.1"]
                lower, u = a["matched_ci"]
                lines.append(
                    f"| {suite} | {int(h) * (4 if tag.endswith('s4') else 1)} | {row['n']} | {p['fixed' + h]['q']:.4f} | {p['confidence']['q']:.4f} | {p['halt-game-pair-17-0-0.0-16@0.1']['q']:.4f} | {a['q']:.4f} | {a['cycles']:.2f} | {a['help']} / {a['harm']} / {a['recalls']} | {a['vs_mix']:+.4f} [{lower:+.4f}, {u:+.4f}] |"
                )
        lines += [""]
    lines += [
        "## Full-depth 123k puzzle specialist",
        "",
        "| Seed | Match | Helpful | Harmful | Total recalls |",
        "|---|---:|---:|---:|---:|",
    ]
    for seed in [17, 31, 47]:
        a = report["123kpuzzle"]["16"]["policies"][f"retain-puzzle-16-{seed}-2-0.0-0"]
        lines.append(f"| {seed} | {a['q']:.4f} | {a['help']} | {a['harm']} | {a['recalls']} |")
    lines += [
        "",
        "## Live single-position latency",
        "",
        "64 validation games, twice per setting, randomized order within each position. Times in milliseconds. Tail estimates have limited precision.",
        "",
        "| Model | Threads | Policy | Mean cycles | Median | p95 | p99 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for f in ["profile", "sparse_isolated"]:
        a = json.loads((root / (f + ".json")).read_text())
        for k, r in a.items():
            if k == "peak":
                continue
            for policy, runs in r.items():
                q = np.percentile([x["total"] * 1000 for x in runs], [50, 95, 99])
                lines.append(
                    f"| {k[:-1]}{'s4' if f != 'profile' else ''} | {k[-1]} | {policy} | {np.mean([x['calls'] for x in runs]):.2f} | {q[0]:.2f} | {q[1]:.2f} | {q[2]:.2f} |"
                )
    lines += [
        "",
        "## Direct oracle imitation and score calibration",
        "",
        "Separate offline challenger. Mean squared error across all cycles, with position-level folds. The calibration diagnostic concerns the ridge scorer only.",
        "",
        "| Suite | Raw MSE | Calibrated MSE | Classifier quality at full cap, penalty 0.1 | Mean cycles |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, a in json.loads((root / "challenger.json").read_text()).items():
        v = a["16-0.1" if key.startswith("123") else "4-0.1"]
        lines.append(
            f"| {key} | {a['raw_mse']:.5f} | {a['calibrated_mse']:.5f} | {v['q']:.4f} | {v['cycles']:.2f} |"
        )
    lines += ["", "## Local artifact SHA-256", ""]
    for name in [
        "inputs",
        "split",
        "results",
        "challenger",
        "profile",
        "sparse_isolated",
        "verified",
    ]:
        lines.append(f"- {name}.json `{digest(root / (name + '.json'))}`")
    Path("docs/PHASE_2_METRICS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
