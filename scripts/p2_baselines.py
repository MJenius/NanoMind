"""Full-horizon aggregate policies and causal memory coverage, validation only."""

import json

import numpy as np
from audit_p1 import quality
from labels import items
from p2_data import root

from nanomind.controller import predict, select, unpack


def main():
    results = {}
    for a, name in enumerate(("16k", "123k")):
        d = np.load(root / (name + ".npz"))
        rank = unpack(json.loads((root / f"{name}-game-pair-17-2-0.0-16.json").read_text()))["rank"]
        split = d["split"]
        X, M, Q = d["X"], d["M"], d["Q"]
        for i, r, policies in items():
            if split[i] >= 0 or r["s"] == "stress":
                continue
            seq, extra = policies[a]
            move = extra["mean"]
            if r["s"] == "game":
                mean = quality(i)[move]
            elif r["s"] == "exact":
                mean = int(r["scores"][move] == r["wdl"])
            else:
                mean = int(move == r["answer"])
            row = dict(mean=mean, final=Q[i, -1], unlimited=Q[i].max())
            for k in (1, 2, 4):
                mem = []
                for t in range(len(seq) - 1):
                    scores = predict(rank, X[i, t, : t + 1])
                    _, mem = select(mem, M[i, : t + 1], scores, k)
                row[f"k{k}"] = max([Q[i, -1], *[Q[i, j] for j in mem]])
            results.setdefault(name + r["s"], []).append(row)
    summary = {
        name: {k: np.mean([r[k] for r in rows]) for k in rows[0]} for name, rows in results.items()
    }
    (root / "baselines.json").write_text(json.dumps(summary))
    print(summary["123kgame"], summary["123kpuzzle"])


if __name__ == "__main__":
    main()
