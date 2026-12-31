"""Development-only trace preparation. Run from NanoMind root."""

import gzip
import json
import os
import random
from pathlib import Path

import numpy as np
from phase1 import digest, load, out, save

from nanomind.controller import History

run_id = os.environ.get("NANOMIND_RUN", "")
if run_id and not run_id.isalnum():
    raise ValueError("Use a simple alphanumeric run ID")
root = Path("artifacts/phase2") / run_id


def prepare():
    root.mkdir(exist_ok=True)
    # Timings and gzip headers change across reproductions. Pin data and checkpoints.
    if (
        digest(out / "rows.json")
        != "cf329f8b96ce83a24fc5f3fb3fd62f1b258c8c0f0fea957b0e6978b457891b25"
    ):
        raise ValueError("Phase 1 manifest mismatch")
    inputs = json.loads((out / "trace-inputs.json").read_text())
    if inputs["rows"] != digest(out / "rows.json") or inputs["models"] != [
        digest("models/" + n + ".pt") for n in ("16k", "123k")
    ]:
        raise ValueError("Phase 1 model mismatch")
    save(root / "inputs.json", dict(phase1=digest(out / "checksums.json"), schema="policy-v1"))
    for f, sha in json.loads((out / "checksums.json").read_text()).items():
        if digest(out / f) != sha:
            raise ValueError(f)
    rows = load()
    assert (
        len({r["g"] for r in rows})
        == len({" ".join(r["fen"].split()[:4]) for r in rows})
        == len(rows)
    )
    rng = random.Random(20270101)
    strata = {}
    for i, r in enumerate(rows):
        key = (r["s"], r.get("bin", sum(r.get("rating", 0) >= v for v in (1200, 1500, 1800, 2100))))
        strata.setdefault(key, []).append(i)
    split = np.full(len(rows), -1)
    for (suite, _), ids in sorted(strata.items()):
        rng.shuffle(ids)
        if suite in ("game", "puzzle"):
            for j, i in enumerate(ids[: round(0.7 * len(ids))]):
                split[i] = j % 3
    save(root / "split.json", dict(source=digest(out / "rows.json"), fold=split.tolist()))
    for name, T in [("16k", 4), ("123k", 16), ("123ks4", 4)]:
        path = root / (name + ".npz")
        if path.exists():
            continue
        X = np.zeros((len(rows), T, T, 18))
        M = np.zeros((len(rows), T), int)
        Q = np.full_like(M, np.nan, dtype=float)
        for i, r in enumerate(rows):
            if i % 32 == 0:
                batch = json.loads(
                    gzip.decompress(
                        (out / f"{name[:4] if name.endswith('s4') else name}-{i}.gz").read_bytes()
                    )
                )
            d = batch[i % 32]
            hist = History(T)
            if r["s"] == "game":
                sf = json.loads((out / f"sf-{i}-10000.json").read_text())["labels"]
            for t, z in enumerate(d["z"][3::4] if name.endswith("s4") else d["z"]):
                X[i, t, : t + 1] = hist.observe(z)
                M[i, t] = hist.moves[-1]
                m = d["m"][M[i, t]]
                if r["s"] == "game":
                    Q[i, t] = sf[m]["q"]
                if r["s"] == "puzzle":
                    Q[i, t] = m == r["answer"]
                if r["s"] == "exact":
                    Q[i, t] = r["scores"][m] == r["wdl"]
        np.savez(path, X=X, M=M, Q=Q, split=split, suite=[r["s"] for r in rows])
        print(name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    prepare()
