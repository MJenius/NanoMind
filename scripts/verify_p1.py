"""Independently validate local Phase 1 pilot caches."""

import gzip
import json
import platform
import sys
from collections import Counter

import chess
import chess.syzygy
import numpy as np
from labels import items
from phase1 import Path, digest, load, out, save, seed


def main():
    rows = load()
    assert Counter(r["s"] for r in rows) == dict(game=1000, puzzle=500, exact=500, stress=200)
    assert len({r["g"] for r in rows}) == len(rows)
    stats = Counter()
    with chess.syzygy.open_tablebase("data/raw/syzygy") as tb:
        for r in rows:
            b = chess.Board(r["fen"])
            if r["s"] == "exact":
                assert tb.probe_wdl(b) == r["wdl"] == max(r["scores"].values())
                for m in list(b.legal_moves):
                    b.push(m)
                    assert -tb.probe_wdl(b) == r["scores"][m.uci()]
                    b.pop()
                    stats["probes"] += 1
                stats["exact_discriminating"] += int(len(set(r["scores"].values())) > 1)
            if r["s"] == "puzzle":
                assert chess.Move.from_uci(r["answer"]) in b.legal_moves
            if r["s"] == "stress":
                m = chess.Move.from_uci(r["event"])
                stats[
                    "castle"
                    if b.is_castling(m)
                    else "ep"
                    if b.is_en_passant(m)
                    else "promotion"
                    if m.promotion
                    else "repeat"
                ] += 1
    print(stats, flush=True)
    for name, h in [("16k", 4), ("123k", 16)]:
        seconds = 0
        for i in range(0, len(rows), 32):
            batch = json.loads(gzip.decompress((out / f"{name}-{i}.gz").read_bytes()))
            seconds += batch[0]["batch_seconds"]
            for r, d in zip(rows[i : i + 32], batch, strict=True):
                assert set(d["m"]) == {m.uci() for m in chess.Board(r["fen"]).legal_moves}
                z = np.array(d["z"])
                assert z.shape == (h, len(d["m"])) and np.isfinite(z).all()
                assert len(set(d["idx"])) == len(d["m"])
                stats["cycles"] += h
        stats[name + "_batch_s"] = seconds
    if "complete" not in sys.argv:
        return
    binary = digest("tools/bin/stockfish.exe")
    for i, r, ps in items():
        for n in (10000, 100000):
            path = out / f"sf-{i}-{n}.json"
            if not path.exists():
                assert n != 10000 or r["s"] != "game"
                continue
            data = json.loads(path.read_text())
            assert data["binary"] == binary and data["fen"] == r["fen"]
            assert set(data["labels"]) == {
                m for seq, extra in ps for m in seq + list(extra.values())
            }
            for m, info in data["labels"].items():
                w, d, losses = info["wdl"]
                assert (
                    w + d + losses == 1000 and info["q"] == (w + 0.5 * d) / 1000 and m == info["pv"][0]
                )
                stats[str(n) + "_moves"] += 1
                stats[str(n) + "_seconds"] += info["seconds"]
    paths = [
        *Path("scripts").glob("*p1.py"),
        Path("scripts/phase1.py"),
        Path("scripts/labels.py"),
        Path("src/nanomind/adapter.py"),
        Path("configs/lichess-subset-manifest.json"),
        Path("models/16k.pt"),
        Path("models/123k.pt"),
        out / "rows.json",
    ]
    print(stats)
    save(
        out / "verification.json",
        dict(
            stats=stats,
            seed=seed,
            platform=platform.platform(),
            binary=binary,
            hashes={str(p): digest(p) for p in paths},
        ),
    )


if __name__ == "__main__":
    main()
