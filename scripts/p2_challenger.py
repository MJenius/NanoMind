"""Offline masked three-way oracle imitation and out-of-fold score calibration."""

import json

import numpy as np
from p2_train import rankfit, replay, root, score, states
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


def experiment(name, suite):
    d = np.load(root / (name + ".npz"))
    use = d["suite"] == suite
    x, m, q, f = [d[k][use] for k in ("X", "M", "Q", "split")]
    train = f >= 0
    s = np.zeros(x.shape[:3])
    for fold in [-1, 0, 1, 2]:
        fit = train & (f != fold)
        s[f == fold] = score(rankfit(x[fit], m[fit], q[fit], "0", 17), x[f == fold])
    n, T = q.shape
    raw = s[:, np.arange(T), np.arange(T)]
    cal = Ridge(alpha=1).fit(raw[train].reshape(-1, 1), q[train].ravel())
    corrected = cal.predict(raw.reshape(-1, 1)).reshape(n, T).clip(0, 1)
    old = replay(x, m, s, 2)
    _, features = states(x, m, s, 2, 0.0)
    prior = np.take_along_axis(q, old, axis=1)
    report = dict(
        raw_mse=np.mean((raw[~train].clip(0, 1) - q[~train]) ** 2),
        calibrated_mse=np.mean((corrected[~train] - q[~train]) ** 2),
        slope=cal.coef_[0],
        intercept=cal.intercept_,
    )
    for h in (T // 2, T):
        for penalty in (0.03, 0.1, 0.25):
            cost = penalty * np.arange(1, h + 1) / h
            terminal = np.maximum(q[:, :h], prior[:, :h]) - cost
            future = np.maximum.accumulate(terminal[:, ::-1], axis=1)[:, ::-1]
            utility = np.stack(
                [
                    q[:, :h] - cost,
                    prior[:, :h] - cost,
                    np.column_stack([future[:, 1:], np.full(n, -np.inf)]),
                ],
                axis=2,
            )
            mask = old[:, :h] == np.arange(h)
            utility[:, :, 1][mask] = -np.inf
            a = utility[train].reshape(-1, 3)
            y = a.argmax(1)
            gaps = np.diff(np.sort(a, axis=1)[:, 1:], axis=1).ravel()
            weights = np.where(np.isfinite(gaps), 0.01 + gaps, 0.0)
            z = features(h)
            scaler = StandardScaler().fit(z[train].reshape(-1, 16))
            inputs = scaler.transform(z.reshape(-1, 16)).reshape(n, h, 16)
            clf = LogisticRegression(max_iter=300).fit(
                inputs[train].reshape(-1, 16), y, sample_weight=weights
            )
            logits = np.full((n, h, 3), -np.inf)
            logits[:, :, clf.classes_] = clf.predict_log_proba(inputs.reshape(-1, 16)).reshape(
                n, h, -1
            )
            logits[:, :, 1][mask] = -np.inf
            logits[:, -1, 2] = -np.inf
            actions = logits.argmax(2)
            stop = (actions != 2).argmax(1)
            i = np.flatnonzero(~train)
            t = stop[i]
            recall = actions[i, t] == 1
            chosen = np.where(recall, old[i, t], t)
            diff = q[i, chosen] - q[i, t]
            eps = 0.02 if suite == "game" else 0
            report[f"{h}-{penalty}"] = dict(
                q=q[i, chosen].mean(),
                cycles=float((t + 1).mean()),
                recalls=int(recall.sum()),
                help=int((diff > eps + 1e-10).sum()),
                harm=int((diff < -eps - 1e-10).sum()),
            )
    return report


if __name__ == "__main__":
    result = {name + s: experiment(name, s) for name in ("123k", "16k") for s in ("game", "puzzle")}
    (root / "challenger.json").write_text(json.dumps(result))
