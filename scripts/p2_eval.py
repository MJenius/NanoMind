"""Paired development evaluation over cached prefixes."""

import json

import numpy as np
from p2_train import root, score, states

from nanomind.controller import predict, unpack


def evaluate(name, suite):
    d = np.load(root / (name + ".npz"))
    idx = (d["suite"] == suite) & (d["split"] < 0)
    X, M, Q = [d[a][idx] for a in ("X", "M", "Q")]
    n, T = M.shape
    stride = 4 if name.endswith("s4") else 1
    dense = np.load(root / "123k.npz")["Q"][idx] if stride > 1 else Q
    i = np.arange(n)
    eps = 0.02 if suite == "game" else 0
    results = {}
    boot = np.random.default_rng(17).integers(n, size=(2000, n))
    for h in [T // 2, T]:
        rows = {}
        base = Q[:, h - 1]
        best = Q[:, :h].max(1)
        lost = best > base + eps + 1e-10

        def record(key, stop, choice, rows=rows, base=base, lost=lost, best=best, h=h):
            q = Q[i, choice]
            diff = q - base
            recalled = M[i, stop] != M[i, choice]
            change = q - Q[i, stop]
            cost = float(stop.mean() + 1)
            cost *= stride
            lo = int(np.floor(cost))
            blend = dense[:, lo - 1] * (1 - cost + lo) + dense[:, min(lo, h * stride - 1)] * (
                cost - lo
            )
            rows[key] = dict(
                q=q.mean(),
                cycles=cost,
                vs_last=diff.mean(),
                vs_mix=(q - blend).mean(),
                recalls=int(recalled.sum()),
                help=int((change > eps + 1e-10).sum()),
                harm=int((change < -eps - 1e-10).sum()),
                severe=int((diff < -0.2).sum()),
                early=int((stop < h - 1).sum()),
                recovered=int((lost & (q >= best - eps - 1e-10) & recalled).sum()),
                premature=int(((stop < h - 1) & (diff < -eps - 1e-10)).sum()),
            )
            rows[key]["matched_ci"] = np.percentile((q - blend)[boot].mean(1), [2.5, 97.5]).tolist()
            if key.startswith(("fixed", "conf", "pair", "joint", "halt")):
                rows[key]["ci"] = np.percentile(diff[boot].mean(1), [2.5, 97.5]).tolist()

        last = np.full(n, h - 1)
        for t in range(h):
            record(f"fixed{t + 1}", last * 0 + t, last * 0 + t)
        x = X[:, np.arange(h), np.arange(h)]
        record("confidence", last, x[:, :, 2].argmax(1))
        record(
            "vote",
            last,
            (M[:, :h] == np.array([np.bincount(a[:h]).argmax() for a in M])[:, None]).argmax(1),
        )
        for col, limits in [
            (2, [0.4, 0.6, 0.8, 0.9]),
            (3, [0.2, 0.4, 0.6]),
            (4, [-0.2, -0.4, -0.6]),
            (7, [2, 3, 4]),
        ]:
            v = x[:, :, col]
            if col == 4:
                v = -v
            if col == 7:
                v = v * np.arange(1, h + 1)
            for limit in limits:
                ok = v >= limit
                ok[:, -1] = True
                a = ok.argmax(1)
                record(f"exit{col}-{limit}", a, a)
        results[h] = dict(
            n=n,
            oracle=best.mean(),
            lost=int(lost.sum()),
            random_uniform=Q[:, :h].mean(),
            policies=rows,
        )
        for path in sorted(root.glob(f"{name}-*.json")):
            model = unpack(json.loads(path.read_text()))
            if model["suite"] != "game" and suite != "puzzle":
                continue
            S = score(model["rank"], X)
            choice, features = states(X, M, S, model["k"], model["margin"])
            tag = path.stem[len(name) + 1 :]
            record("retain-" + tag, last, choice[:, h - 1])
            from p2_train import replay

            old = replay(X, M, S, model["k"])
            # An oracle restricted to the ranker's actual offered alternative.
            rows["retain-" + tag]["offered_oracle"] = np.maximum(base, Q[i, old[:, h - 1]]).mean()
            if model["kind"] != "pair":
                p = S[:, h - 1, h - 1].clip(0, 1)
                rows["retain-" + tag]["brier"] = ((p - base) ** 2).mean()
                rows["retain-" + tag]["bins"] = [
                    [int(a.sum()), float(p[a].mean()), float(base[a].mean())]
                    for b in range(5)
                    if (a := (np.minimum((5 * p).astype(int), 4) == b)).any()
                ]
            for penalty in [0, 0.01, 0.03, 0.1, 0.25, 0.5, 1]:
                c = features(h)
                adv = predict(
                    model["value"], np.concatenate([c, np.full((n, h, 1), penalty)], axis=-1)
                )
                adv[:, -1] = -np.inf
                stop = (adv <= model["threshold"]).argmax(1)
                prefix = "halt" if model["k"] == 0 else "joint"
                record(f"{prefix}-{tag}@{penalty}", stop, choice[i, stop])
    return results


if __name__ == "__main__":
    report = {}
    for name in ("123k", "16k", "123ks4"):
        for suite in ("game", "puzzle", "exact"):
            report[name + suite] = evaluate(name, suite)
            print(name, suite, flush=True)
    (root / "results.json").write_text(json.dumps(report, allow_nan=False))
