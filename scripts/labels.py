import gzip
import json
import sys
import time

import chess.engine
import numpy as np
from phase1 import digest, load, out, save


def policies(d):
    z = np.array(d["z"])
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    a = z.argmax(1)
    return [
        [d["m"][i] for i in a],
        {
            k: d["m"][i]
            for k, i in dict(
                conf=a[p.max(1).argmax()], vote=np.bincount(a).argmax(), mean=z.mean(0).argmax()
            ).items()
        },
    ]


def items():
    for i, r in enumerate(load()):
        if i % 32 == 0:
            batches = [
                json.loads(gzip.decompress((out / f"{name}-{i}.gz").read_bytes()))
                for name in ("16k", "123k")
            ]
        yield i, r, [policies(b[i % 32]) for b in batches]


def label(limit):
    exe = "tools/bin/stockfish.exe"
    digest_cached = digest(exe)
    save(
        out / "teacher-inputs.json",
        dict(
            binary=digest_cached,
            manifest=digest(out / "rows.json"),
            nodes=[10000, 100000],
            threads=1,
            hash_mib=64,
        ),
    )
    engine = chess.engine.SimpleEngine.popen_uci(exe)
    try:
        engine.configure({"Threads": 1, "Hash": 64, "UCI_ShowWDL": True})
        counts = dict(game=0, puzzle=0)
        for i, r, ps in items():
            s = r["s"]
            if s not in counts:
                continue
            counts[s] += 1
            audit = counts[s] <= 32
            if limit == "audit" and not audit:
                if min(counts.values()) >= 32:
                    break
                continue
            if s == "puzzle" and not audit:
                continue
            board = chess.Board(r.get("start", chess.STARTING_FEN))
            for m in r["history"]:
                board.push_uci(m)
            assert board.fen() == r["fen"]
            moves = sorted({m for seq, extra in ps for m in seq + list(extra.values())})
            for nodes in [10000, 100000] if audit else [10000]:
                path = out / f"sf-{i}-{nodes}.json"
                if path.exists():
                    old = json.loads(path.read_text())
                    assert (
                        old["fen"] == r["fen"]
                        and sorted(old["labels"]) == moves
                        and old["binary"] == digest_cached
                    )
                    continue
                labels = {}
                for m in moves:
                    start = time.perf_counter()
                    info = engine.analyse(
                        board,
                        chess.engine.Limit(nodes=nodes),
                        game=object(),
                        root_moves=[chess.Move.from_uci(m)],
                    )
                    w = info["wdl"].pov(board.turn)
                    score = info["score"].pov(board.turn)
                    assert info["pv"][0].uci() == m
                    labels[m] = dict(
                        q=w.expectation(),
                        wdl=list(w),
                        score=str(score),
                        pv=[x.uci() for x in info["pv"]],
                        nodes=info["nodes"],
                        seconds=time.perf_counter() - start,
                    )
                save(path, dict(fen=r["fen"], binary=digest_cached, labels=labels))
            if limit == "audit" and min(counts.values()) >= 32:
                break
            if i % 100 == 0:
                print(i, flush=True)
    finally:
        engine.quit()


if __name__ == "__main__":
    label(sys.argv[1])
