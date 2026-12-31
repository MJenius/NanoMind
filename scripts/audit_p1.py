import json
from itertools import combinations

import numpy as np
from phase1 import load, out, save


def quality(i, n=10000):
    data = json.loads((out / f"sf-{i}-{n}.json").read_text())
    return {m: v["q"] for m, v in data["labels"].items()}


def audit():
    results = {}
    for suite in ["game", "puzzle"]:
        ids = [i for i, r in enumerate(load()) if r["s"] == suite][:32]
        diff = []
        flips = []
        changes = []
        for i in ids:
            a, b = quality(i), quality(i, 100000)
            assert a.keys() == b.keys()
            diff.extend(abs(a[m] - b[m]) for m in a)
            changes.append(b[max(a, key=a.get)] < max(b.values()) - 0.02)
            flips.extend(
                (a[x] - a[y]) * (b[x] - b[y]) < 0
                for x, y in combinations(a, 2)
                if abs(a[x] - a[y]) > 0.02 and abs(b[x] - b[y]) > 0.02
            )
        results[suite] = dict(
            n=len(ids),
            moves=len(diff),
            mae=float(np.mean(diff)),
            p90=float(np.percentile(diff, 90)),
            winner_losses=sum(changes),
            flips=sum(flips),
            pairs=len(flips),
        )
    print(results)
    save(out / "audit.json", results)


if __name__ == "__main__":
    audit()
