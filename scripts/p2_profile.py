import json
import random

import chess
import numpy as np
import psutil
import torch
from p2_data import root
from phase1 import Path, load
from tiny_chess.games.chess import ChessPosition
from tiny_chess.training.checkpoints import load_checkpoint

from nanomind.controller import unpack
from nanomind.runtime import play


def main(sparse=False):
    rows = load()
    report = {}
    for name, h, match in [("123k", 16, 13), ("16k", 4, 3)]:
        if sparse and name != "123k":
            continue
        tag = name + "s4" if sparse else name
        net = load_checkpoint(Path("models") / (name + ".pt")).network.eval()
        model = unpack(json.loads((root / f"{tag}-game-pair-17-2-0.0-16.json").read_text()))
        d = np.load(root / (name + ".npz"))
        ids = np.flatnonzero((d["suite"] == "game") & (d["split"] < 0))[:64]
        positions = []
        for i in ids:
            pos = ChessPosition.from_fen(chess.STARTING_FEN)
            for m in rows[i]["history"]:
                pos = pos.play(chess.Move.from_uci(m))
            positions.append(pos)
        for threads in (1, 2):
            torch.set_num_threads(threads)
            rng = random.Random(17)
            modes = {"adaptive": h, "native": h, "short": 10 if sparse else match}
            results = {k: [] for k in modes}
            for k, b in modes.items():
                play(net, positions[0], model, b, 0.1, fixed=k != "adaptive")
            for _ in range(2):
                for i, pos in zip(ids, positions, strict=True):
                    for k in rng.sample(list(modes), 3):
                        r, s = play(net, pos, model, modes[k], 0.1, fixed=k != "adaptive")
                        assert chess.Move.from_uci(r.move) in pos.board.legal_moves
                        if k == "adaptive":
                            assert len(r.trace) * model.get("stride", 1) == s["calls"] <= h
                        results[k].append(dict(row=int(i), move=r.move, origin=r.origin, **s))
            report[name + str(threads)] = results
            print(
                name,
                threads,
                [
                    (
                        k,
                        np.mean([v["calls"] for v in a]),
                        np.percentile([v["total"] * 1000 for v in a], [50, 95, 99]),
                    )
                    for k, a in results.items()
                ],
                flush=True,
            )
    report["peak"] = psutil.Process().memory_info().peak_wset
    (root / ("sparse_isolated.json" if sparse else "profile.json")).write_text(json.dumps(report))


if __name__ == "__main__":
    import sys

    main("--sparse" in sys.argv)
