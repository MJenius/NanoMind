"""Compare streamed decisions to measured live traces and vectorized validation."""

import gzip
import json
from pathlib import Path

import numpy as np
from p2_data import digest, out, root
from p2_train import score, states

from nanomind.controller import RECALL, run, unpack


def main():
    data = json.loads((root / "results.json").read_text())
    report = {}
    for name, T, stride in [("123k", 16, 1), ("123ks4", 16, 4), ("16k", 4, 1)]:
        base = name.split("s")[0]
        d = np.load(root / (name + ".npz"))
        profile = json.loads(
            (root / ("sparse_isolated.json" if stride == 4 else "profile.json")).read_text()
        )
        val = (d["suite"] == "game") & (d["split"] < 0)
        ids = np.flatnonzero(val)
        checks = 0
        examples = {}
        for tag in [
            "game-pair-17-2-0.0-16",
            "game-pair-17-0-0.0-0",
            "game-16-17-2-0.0-0",
            "puzzle-16-17-2-0.0-0",
        ]:
            model = unpack(json.loads((root / f"{name}-{tag}.json").read_text()))
            rows = (
                ids
                if tag.startswith("game")
                else np.flatnonzero((d["suite"] == "puzzle") & (d["split"] < 0))
            )
            X, M, Q = [d[a][rows] for a in ("X", "M", "Q")]
            choices, _ = states(X, M, score(model["rank"], X), model["k"], model["margin"])
            outcomes = []
            batch = -1
            for j, i in enumerate(rows):
                if i // 32 != batch:
                    batch = i // 32
                    traces = json.loads(
                        gzip.decompress((out / f"{base}-{batch * 32}.gz").read_bytes())
                    )
                tr = traces[i % 32]
                r = run(
                    model, tr["m"], iter(tr["z"][stride - 1 :: stride]).__next__, T // stride, 0.1
                )
                stop = len(r.trace) - 1
                assert r.origin == choices[j, stop] + 1
                assert r.move == tr["m"][M[j, r.origin - 1]]
                outcomes.append((Q[j, r.origin - 1], (stop + 1) * stride))
                if r.trace[-1]["action"] == RECALL:
                    delta = Q[j, r.origin - 1] - Q[j, stop]
                    examples.setdefault(
                        "help" if delta > 0.02 else "harm" if delta < -0.02 else "tie",
                        dict(row=int(i), model=tag, trace=r.trace, delta=delta),
                    )
                if tag == "game-pair-17-2-0.0-16" and j < 64:
                    for t in ("1", "2"):
                        for k in (j, j + 64):
                            live = profile[base + t]["adaptive"][k]
                            assert (live["row"], live["move"], live["calls"], live["origin"]) == (
                                i,
                                r.move,
                                (stop + 1) * stride,
                                r.origin * stride,
                            )
                            checks += 1
            suite = tag.split("-")[0]
            key = ("joint-" if model["k"] else "halt-") + tag + "@0.1"
            v = data[name + suite][str(T // stride)]["policies"][key]
            np.testing.assert_allclose(np.mean(outcomes, axis=0), [v["q"], v["cycles"]])
        report[name] = dict(live=checks, examples=examples)
        print(name, checks, flush=True)
    files = [
        *root.glob("*"),
        *Path("scripts").glob("p2_*.py"),
        Path("src/nanomind/controller.py"),
        Path("src/nanomind/runtime.py"),
    ]
    report["hashes"] = {
        str(f): digest(f) for f in files if f.is_file() and f.name != "verified.json"
    }
    (root / "verified.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
