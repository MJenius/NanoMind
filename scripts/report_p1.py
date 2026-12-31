import json

import numpy as np
from audit_p1 import quality
from labels import items
from phase1 import digest, load, out, save, seed


def metrics(q, eps):
    best = np.maximum.accumulate(q, axis=1)
    gap = best - q
    delta = np.diff(q, axis=1)
    return dict(
        fixed=q.mean(0).tolist(),
        oracle=best.mean(0).tolist(),
        lost=(gap > eps + 1e-10).mean(0).tolist(),
        improvement=(delta > eps + 1e-10).mean(0).tolist(),
        degradation=(delta < -eps - 1e-10).mean(0).tolist(),
        recovered=int(((gap[:, :-1].max(1) > eps + 1e-10) & (gap[:, -1] <= eps + 1e-10)).sum()),
        count=int((gap[:, -1] > eps + 1e-10).sum()),
        severity=float(gap[:, -1].mean()),
    )


def interval(values):
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(values), size=(2000, len(values)))
    return np.percentile(values[samples].mean(1), [2.5, 97.5]).tolist()


def analyze(records, eps):
    q = np.array([r[1] for r in records], float)
    gap = q.max(1) - q[:, -1]
    costs = np.arange(1, q.shape[1] + 1) / q.shape[1]
    envelope = []
    for penalty in (0, 0.01, 0.05, 0.1, 0.25, 0.5, 1):
        ix = (q - penalty * costs).argmax(1)
        envelope.append([penalty, float(q[np.arange(len(ix)), ix].mean()), float(ix.mean() + 1)])
    result = metrics(q, eps)
    result.update(
        n=len(q),
        ci_gap=interval(gap),
        ci_lost=interval(gap > eps + 1e-10),
        envelope=envelope,
        sensitivity={str(e): int((gap > e + 1e-10).sum()) for e in (0.02, 0.05, 0.1)},
        examples={},
        changes=float(np.mean([len(set(r[0])) > 1 for r in records])),
    )
    for k in records[0][2]:
        a = np.array([r[2][k] for r in records])
        result[k] = [float(a.mean()), interval(a - q[:, -1])]
    for seq, v, _, i in records:
        category = (
            "lost"
            if max(v) - v[-1] > eps + 1e-10
            else "improved"
            if v[-1] - v[0] > eps + 1e-10
            else "neutral"
        )
        result["examples"].setdefault(category, dict(row=i, moves=seq, quality=v))
    return result


def main():
    rows = load()
    assert (
        len({r["g"] for r in rows})
        == len(rows)
        == len({" ".join(r["fen"].split()[:4]) for r in rows})
    )
    data = {}
    for i, r, ps in items():
        s = r["s"]
        if s == "stress":
            continue
        if s == "game":
            sf = quality(i)
            assert json.loads((out / f"sf-{i}-10000.json").read_text())["fen"] == r["fen"]

        def score(m, row=r, suite=s, teacher=sf if s == "game" else None):
            if suite == "game":
                return teacher[m]
            if suite == "exact":
                return int(row["scores"][m] == row["wdl"])
            return int(m == row["answer"])

        for model, (seq, extra) in zip(["16k", "123k"], ps, strict=True):
            bs = {k: score(m) for k, m in extra.items()}
            if s == "exact":
                bs["random_expected"] = sum(map(score, r["scores"])) / len(r["scores"])
            if s == "puzzle":
                import chess

                bs["random_expected"] = 1 / chess.Board(r["fen"]).legal_moves.count()
            data.setdefault(s + model, []).append((seq, list(map(score, seq)), bs, i))
    report = {k: analyze(v, 0.02 if k.startswith("game") else 0) for k, v in data.items()}
    for key, records in data.items():
        if key.startswith("exact"):
            subset = [r for r in records if len(set(rows[r[3]]["scores"].values())) > 1]
            report[key]["discriminating"] = analyze(subset, 0)
        if key.startswith("game"):
            for phase in range(3):
                subset = [r for r in records if rows[r[3]]["bin"] == phase]
                report[key]["bin" + str(phase)] = analyze(subset, 0.02)
    for k, v in report.items():
        print(k, v["n"], v["fixed"][-1], v["count"], v["severity"], v["ci_gap"])
    save(out / "metrics.json", report)
    save(
        out / "checksums.json",
        {p.name: digest(p) for p in out.iterdir() if p.name != "checksums.json"},
    )


if __name__ == "__main__":
    main()
