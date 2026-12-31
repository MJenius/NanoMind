"""Fit position cross-fitted rank and continuation models."""

import json
import time

import numpy as np
from p2_data import root
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from nanomind.controller import SCHEMA, context, predict


def fit(x, y, width=0, seed=17, weights=None):
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    reg = (
        MLPRegressor(
            hidden_layer_sizes=(width,),
            random_state=seed,
            max_iter=45,
            batch_size=512,
            alpha=0.2,
            tol=0.00001,
        )
        if width
        else Ridge(alpha=30)
    )
    reg.fit((x - mean) / scale, y, sample_weight=weights)
    layers = (
        list(zip(reg.coefs_, reg.intercepts_, strict=True))
        if width
        else [(reg.coef_[:, None], np.array([reg.intercept_]))]
    )
    return dict(mean=mean, scale=scale, layers=layers)


def rankfit(X, M, Q, kind, seed):
    n, T = M.shape
    i, t, j = np.where(np.tri(T, dtype=bool)[None, :, :] & (M[:, None, :] >= 0))
    # Give each source total unit weight regardless of trajectory length.
    if kind == "pair":
        ok = (M[i, t] != M[i, j]) & (abs(Q[i, t] - Q[i, j]) > 0.02)
        i, t, j = i[ok], t[ok], j[ok]
        x = X[i, t, t] - X[i, t, j]
        y = Q[i, t] - Q[i, j]
        w = 1 / np.bincount(i)[i]
        return fit(np.r_[x, -x], np.r_[y, -y], weights=np.r_[w, w] * len(i) / sum(w))
    return fit(X[i, t, j], Q[i, j], int(kind), seed)


def score(model, X):
    t, j = np.tril_indices(X.shape[1])
    s = np.zeros(X.shape[:3])
    s[:, t, j] = predict(model, X[:, t, j])
    return s


def replay(X, M, S, k):
    n, T = M.shape
    i = np.arange(n)
    if k == 0:
        return np.tile(np.arange(T), (n, 1))
    mem = np.full((n, k), -1)
    old = np.empty_like(M)
    for t in range(T):
        valid = (mem >= 0) & (M[i[:, None], mem] != M[:, t, None])
        mem = np.where(valid, mem, -1)
        choices = np.column_stack([mem, np.full(n, t)])
        vals = np.where(choices >= 0, S[i[:, None], t, choices], -np.inf)
        # Preserve earliest proposal on a tie.
        order = np.lexsort((choices, -vals), axis=1)
        old[:, t] = np.where(valid.any(1), mem[i, np.lexsort((mem, -vals[:, :k]), axis=1)[:, 0]], t)
        mem = np.take_along_axis(choices, order[:, :k], axis=1)
    return old


def states(X, M, S, k, margin):
    n, T = M.shape
    old = replay(X, M, S, k)
    t = np.arange(T)
    now = S[:, t, t]
    prior = S[np.arange(n)[:, None], t, old]
    chosen = np.where(prior - now > margin, old, t)

    def features(h):
        return context(
            X[:, t[:h], t[:h]], now[:, :h], prior[:, :h], old[:, :h] != t[:h], t[:h] + 1, h
        )

    return chosen, features


def valuefit(Q, chosen, features, width, seed):
    T = Q.shape[1]
    xs, ys = [], []
    stop = np.take_along_axis(Q, chosen, axis=1)
    for h in [T // 2, T]:
        x = features(h)[:, :-1]
        for penalty in [0, 0.01, 0.03, 0.1, 0.25, 0.5, 1]:
            u = stop[:, :h] - penalty * np.arange(1, h + 1) / h
            future = np.maximum.accumulate(u[:, ::-1], axis=1)[:, ::-1][:, 1:]
            xs.append(
                np.concatenate([x, np.full((*x.shape[:2], 1), penalty)], axis=-1).reshape(-1, 17)
            )
            ys.append((future - u[:, :-1]).ravel())
    return fit(np.vstack(xs), np.concatenate(ys), width, seed)


def train(name, suite, kind, seed, k=2, margin=0.0, width=0):
    if (root / f"{name}-{suite}-{kind}-{seed}-{k}-{margin}-{width}.json").exists():
        return
    start = time.perf_counter()
    d = np.load(root / (name + ".npz"))
    use = (d["suite"] == suite) & (d["split"] >= 0)
    X, M, Q, F = [d[a][use] for a in ("X", "M", "Q", "split")]
    S = np.zeros(X.shape[:3])
    for fold in range(3):
        a = F != fold
        S[~a] = score(rankfit(X[a], M[a], Q[a], kind, seed), X[~a])
    rank = rankfit(X, M, Q, kind, seed)
    chosen, features = states(X, M, S, k, margin)
    value = valuefit(Q, chosen, features, width, seed)
    data = dict(
        stride=4 if name.endswith("s4") else 1,
        schema=SCHEMA,
        native=M.shape[1],
        rank=rank,
        value=value,
        k=k,
        margin=margin,
        threshold=0.0,
        seed=seed,
        kind=kind,
        suite=suite,
        width=width,
    )
    tag = f"{name}-{suite}-{kind}-{seed}-{k}-{margin}-{width}"
    path = root / (tag + ".json")
    raw = json.dumps(data, default=lambda a: a.tolist(), allow_nan=False)
    if path.exists() and path.read_text() != raw:
        raise ValueError(tag)
    path.write_text(raw)
    print(tag, len(raw), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    for name in ("123k", "16k", "123ks4"):
        for suite in ("game", "puzzle"):
            for kind in ("pair", "0"):
                train(name, suite, kind, 17)
            for seed in (17, 31, 47):
                train(name, suite, "16", seed)
        for k in (0, 1, 4):
            train(name, "game", "pair", 17, k)
        for seed in (17, 31, 47):
            train(name, "game", "pair", seed, width=16)
            train(name, "game", "pair", seed, k=0, width=16)
