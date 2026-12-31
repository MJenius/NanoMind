"""Generate compact tracked evidence from local pilot artifacts."""

import json

from phase1 import Path, digest, out


def main():
    report = json.loads((out / "metrics.json").read_text())
    profile = json.loads((out / "profile.json").read_text())
    lines = [
        "# Phase 1 pilot measurements",
        "",
        "All quality values use a 0 to 1 scale. Intervals use 2,000 paired bootstrap samples over unique source records. Each game contributes one position.",
        "",
        "| Suite and network | N | Final | Best in hindsight | Mean gap [95% CI] | Earlier better [95% CI] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, d in report.items():
        x, y = d["ci_gap"]
        a, b = d["ci_lost"]
        lines.append(
            f"| {k} | {d['n']} | {d['fixed'][-1]:.4f} | {d['oracle'][-1]:.4f} | {d['severity']:.4f} [{x:.4f}, {y:.4f}] | {d['count']} ({d['lost'][-1]:.1%}) [{a:.1%}, {b:.1%}] |"
        )
    lines += [
        "",
        "## Baselines at the full horizon",
        "",
        "| Suite and network | Max confidence | Majority | Mean logits | Random legal expectation |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, d in report.items():
        lines.append(
            f"| {k} | {d['conf'][0]:.4f} | {d['vote'][0]:.4f} | {d['mean'][0]:.4f} | {d.get('random_expected', ['unscored'])[0]} |"
        )
    lines += [
        "",
        "## Single-position CPU measurements",
        "",
        "Milliseconds from 100 positions per horizon, including encoding and legal move conversion. Each fixed run decodes only at its last cycle. Tail estimates have limited precision.",
        "",
        "| Network | Threads | Parameters | Nonzero | Checkpoint bytes | Native p50 / p95 / p99 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("16k", "123k"):
        m = profile[name]
        for t in ("1", "2"):
            v = " / ".join(f"{x:.2f}" for x in m[t][-1]["p50_95_99"])
            lines.append(f"| {name} | {t} | {m['total']} | {m['nonzero']} | {m['bytes']} | {v} |")
    lines += [
        "",
        f"Peak process working set was {profile['peak'] / 2**20:.1f} MiB.",
        "",
        "## Quality and cost by cycle",
        "",
        "Each column reports final policy quality at that cycle. Times are median milliseconds on one thread.",
    ]
    for name in ("16k", "123k"):
        lines += [
            "",
            f"### {name}",
            "",
            "| Cycle | Time | Exact WDL preserved | Puzzle match | Game expected score |",
            "|---|---:|---:|---:|---:|",
        ]
        for j, v in enumerate(profile[name]["1"]):
            lines.append(
                f"| {j + 1} | {v['p50_95_99'][0]:.2f} | "
                + " | ".join(
                    f"{report[s + name]['fixed'][j]:.4f}" for s in ("exact", "puzzle", "game")
                )
                + " |"
            )
    lines += ["", "## Local SHA-256 digests", ""]
    for f in ("rows", "metrics", "profile", "audit", "verification", "checksums"):
        lines.append(f"- {f}.json `{digest(out / (f + '.json'))}`")
    Path("docs/PHASE_1_METRICS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
