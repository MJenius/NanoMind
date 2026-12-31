"""Causal, position-local controller. Runtime requires NumPy only."""

import time
from dataclasses import dataclass

import numpy as np

KEEP, RECALL, THINK = "KEEP_ANSWER", "RECALL_ANSWER", "THINK_MORE"
SCHEMA = "policy-v1"


class History:
    def __init__(self, native):
        self.native = native
        self.probs = []
        self.moves = []
        self.streak = self.changes = 0

    def observe(self, z):
        z = np.asarray(z, dtype=float)
        if z.ndim != 1 or not z.size or not np.isfinite(z).all():
            raise ValueError("invalid legal logits")
        p = np.exp(z - z.max())
        p /= p.sum()
        m = int(z.argmax())
        prev = self.probs[-1] if self.probs else p
        changed = bool(self.moves and self.moves[-1] != m)
        self.changes += changed
        self.streak = 1 if changed else self.streak + 1
        self.probs.append(p)
        self.moves.append(m)
        t = len(self.moves)
        if t > self.native:
            raise ValueError("native horizon")
        margin = p[m] - np.partition(p, -2)[-2] if len(p) > 1 else 1.0
        common = [
            t / self.native,
            len(p) / 64,
            p[m],
            margin,
            -p @ np.log(p.clip(1e-100)) / np.log(max(2, len(p))),
            abs(p - prev).sum() / 2,
            self.changes / t,
            self.streak / t,
            len(set(self.moves)) / t,
        ]
        # One row per proposal cycle. Repeated proposals share a move identity.
        ids = np.array(self.moves)
        a = np.asarray(self.probs)[:, ids]
        return np.array(
            [
                common
                + [
                    p[j],
                    (p > p[j]).mean(),
                    a[:, k].max(),
                    a[:, k].mean(),
                    p[j] - prev[j],
                    self.moves.count(j) / t,
                    self.moves.index(j) / t,
                    float(j == m),
                    p[j] - p[m],
                ]
                for k, j in enumerate(ids)
            ]
        )


def predict(model, x):
    x = (x - model["mean"]) / model["scale"]
    for i, (w, b) in enumerate(model["layers"]):
        if i:
            x = np.maximum(x, 0)
        x = x @ w + b
    return x[..., 0]


def unpack(data):
    if data["schema"] != SCHEMA:
        raise ValueError("schema")
    return {
        k: (
            {
                "mean": np.array(v["mean"]),
                "scale": np.array(v["scale"]),
                "layers": [(np.array(w), np.array(b)) for w, b in v["layers"]],
            }
            if k in ("rank", "value")
            else v
        )
        for k, v in data.items()
    }


def select(memory, moves, scores, k):
    """Memory indexes the last retained proposal of each distinct move."""
    t = len(moves) - 1
    prior = [j for j in memory if moves[j] != moves[t]]
    prior.sort(key=lambda j: (-scores[j], j))
    recall = prior[0] if prior else t
    updated = sorted(prior + [t], key=lambda j: (-scores[j], j))[:k]
    return recall, updated


def context(x, now, old, eligible, t, h):
    return np.concatenate(
        [
            x[..., :9],
            np.stack(
                np.broadcast_arrays(now, old, old - now, eligible, t / h, (h - t) / h, 1 / h),
                axis=-1,
            ),
        ],
        axis=-1,
    )


@dataclass
class Decision:
    move: str | int | None
    origin: int
    trace: list
    reason: str = "policy"


def run(model, moves, read, h, penalty=0.0, deadline=None, clock=time.perf_counter):
    """read() advances exactly one cycle and supplies logits in legal move order."""
    if not 1 <= h <= model["native"] or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("budget")
    if not len(moves):
        return Decision(None, 0, [], "terminal")
    history = History(model["native"])
    memory = []
    log = []
    fallback = None
    for t in range(1, h + 1):
        if deadline is not None and clock() >= deadline:
            if fallback is None:
                raise TimeoutError
            return Decision(*fallback, log, "timeout")
        try:
            z = read()
            if len(z) != len(moves):
                raise ValueError("legal mask")
            x = history.observe(z)
            scores = predict(model["rank"], x)
            j, updated = select(memory, history.moves, scores, model["k"])
            gain = float(scores[j] - scores[-1])
            recall = j != t - 1 and gain > model["margin"]
            index = j if recall else t - 1
            fallback = (moves[history.moves[index]], index + 1)
            value = None
            if t < h:
                c = context(x[-1], scores[-1], scores[j], float(j != t - 1), t, h)
                value = float(predict(model["value"], np.r_[c, penalty]))
            action = (
                THINK
                if value is not None and value > model["threshold"]
                else RECALL
                if recall
                else KEEP
            )
            log.append(
                dict(
                    cycle=t,
                    current=moves[history.moves[-1]],
                    origin=index + 1,
                    action=action,
                    gain=gain,
                    continuation=value,
                    retained=[i + 1 for i in memory],
                )
            )
            if action != THINK:
                return Decision(*fallback, log)
            memory = updated
        except (RuntimeError, ValueError, ArithmeticError, TimeoutError) as exc:
            if fallback is None:
                raise
            return Decision(*fallback, log, type(exc).__name__)
    raise AssertionError("unreachable")
