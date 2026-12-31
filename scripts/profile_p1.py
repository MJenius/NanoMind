import json
import platform
import time

import numpy as np
import psutil
import torch
from phase1 import Path, chess, load, out
from tiny_chess.games.chess import ChessPosition
from tiny_chess.network import encode
from tiny_chess.training.checkpoints import load_checkpoint

from nanomind.adapter import decode, initialize, step

clock = time.perf_counter_ns


@torch.no_grad()
def profile(net, positions, h):
    def one(pos):
        t = clock()
        state = initialize(net, *map(torch.from_numpy, encode([net.adopt(pos)])))
        a = clock()
        for _ in range(h):
            state = step(state)
        b = clock()
        scores = decode(state)
        c = clock()
        move = pos.index_to_move(int(scores.argmax()))
        assert move in pos.board.legal_moves
        return np.diff([t, a, b, c, clock()]) / 1e6

    first = one(positions[0])
    times = np.array([one(pos) for pos in positions])
    return dict(
        first_ms=first.sum(),
        mean_components=times.mean(0).tolist(),
        p50_95_99=np.percentile(times.sum(1), [50, 95, 99]).tolist(),
        n=len(times),
    )


@torch.no_grad()
def timeline(net, positions):
    traces = []
    for pos in positions:
        t = clock()
        state = initialize(net, *map(torch.from_numpy, encode([net.adopt(pos)])))
        cycles = []
        for _ in range(net.body.loops):
            start = clock()
            state = step(state)
            scores = decode(state)
            move = pos.index_to_move(int(scores.argmax()))
            end = clock()
            cycles.append([move.uci(), (end - start) / 1e6, (end - t) / 1e6])
        traces.append(cycles)
    return traces


def main():
    positions = []
    for r in load()[:100]:
        pos = ChessPosition.from_fen(
            r.get("start", chess.STARTING_FEN) if "history" in r else r["fen"]
        )
        for m in r.get("history", []):
            pos = pos.play(chess.Move.from_uci(m))
        positions.append(pos)
    result = dict(cpu=platform.processor(), torch=torch.__version__)
    for name in ("16k", "123k"):
        path = Path("models") / (name + ".pt")
        net = load_checkpoint(path).network.eval()
        result[name] = dict(
            total=sum(p.numel() for p in net.parameters()),
            nonzero=sum(int(p.count_nonzero()) for p in net.parameters()),
            bytes=path.stat().st_size,
        )
        for threads in (1, 2):
            torch.set_num_threads(threads)
            result[name][str(threads) + "_timeline"] = timeline(net, positions)
            result[name][threads] = [
                profile(net, positions, h) for h in range(1, net.body.loops + 1)
            ]
            print(name, threads, result[name][threads][-1], flush=True)
    result["peak"] = psutil.Process().memory_info().peak_wset
    with (out / "profile.json").open("x") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
