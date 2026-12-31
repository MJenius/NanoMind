"""Live inference from an upstream position retaining its game history."""

import time

import torch
from tiny_chess.network import encode

from nanomind import adapter
from nanomind.controller import KEEP, Decision, run


@torch.no_grad()
def play(net, pos, model, h, penalty=0.0, deadline=None, fixed=False):
    stride = model.get("stride", 1)
    if net.body.loops != model["native"] * stride or not 1 <= h <= net.body.loops:
        raise ValueError("horizon")
    if pos.is_over():
        return Decision(None, 0, [], "terminal"), {}
    start = time.perf_counter()
    pos = net.adopt(pos)
    x, m = map(torch.from_numpy, encode([pos]))
    ids = m[0].nonzero().flatten()
    state = adapter.initialize(net, x, m)
    stats = dict(encode=time.perf_counter() - start, step=0.0, decode=0.0, calls=0)

    def advance():
        nonlocal state
        a = time.perf_counter()
        state = adapter.step(state)
        stats["calls"] += 1
        stats["step"] += time.perf_counter() - a

    def read():
        advance()
        a = time.perf_counter()
        z = adapter.decode(state)[0, ids].numpy()
        stats["decode"] += time.perf_counter() - a
        return z

    if fixed:
        for _ in range(h - 1):
            advance()
        result = Decision(int(read().argmax()), h, [], KEEP)
    else:
        if h % stride:
            raise ValueError("budget must align with decision interval")

        def checkpoint():
            for _ in range(stride - 1):
                if deadline is not None and time.perf_counter() >= deadline:
                    raise TimeoutError
                advance()
            return read()

        result = run(model, range(len(ids)), checkpoint, h // stride, penalty, deadline)
        result.origin *= stride
        for event in result.trace:
            event["cycle"] *= stride
            event["origin"] *= stride
            event["retained"] = [j * stride for j in event["retained"]]
    result.move = pos.index_to_move(int(ids[result.move])).uci()
    stats["total"] = time.perf_counter() - start
    stats["other"] = stats["total"] - sum(stats[k] for k in ("encode", "step", "decode"))
    stats["overrun"] = deadline is not None and time.perf_counter() > deadline
    return result, stats
