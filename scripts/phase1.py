"""Run from repository root. Pilot only."""

import csv
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import chess
import chess.pgn

out = Path("artifacts/phase1")
out.mkdir(exist_ok=True, parents=True)
seed = 20270101


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    raw = json.dumps(data, sort_keys=True).encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(path)
    else:
        tmp = path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.rename(path)


def manifest():
    rng = random.Random(seed)
    seen = set()
    groups = set()
    rows = []

    def add(s, g, b, **kw):
        key = " ".join(b.fen().split()[:4])
        if key in seen or g in groups or b.is_game_over(claim_draw=True):
            return False
        seen.add(key)
        groups.add(g)
        rows.append(dict(s=s, g=g, fen=b.fen(), **kw))
        return True

    meta = json.loads(Path("configs/lichess-subset-manifest.json").read_text())
    for k in ("games", "puzzles"):
        assert digest(meta[k]["path"]) == meta[k]["sha256"]
    with open(meta["games"]["path"], encoding="utf8") as f:
        games = []
        while game := chess.pgn.read_game(f):
            games.append(game)
    rng.shuffle(games)
    counts = [0] * 3
    for game in games:
        moves = list(game.mainline_moves())
        choices = [
            list(range(12, min(24, len(moves)))),
            list(range(24, min(60, len(moves)))),
            list(range(60, len(moves))),
        ]
        for i in [2, 1, 0]:
            if counts[i] >= [200, 500, 300][i] or not choices[i]:
                continue
            b = game.board()
            for m in moves[: rng.choice(choices[i])]:
                b.push(m)
            if add(
                "game",
                game.headers["Site"].split("/")[-1][:8],
                b,
                history=[m.uci() for m in b.move_stack],
                bin=i,
            ):
                counts[i] += 1
                break
        if sum(counts) == 1000:
            break
    with open(meta["puzzles"]["path"], encoding="utf8") as f:
        puzzles = list(csv.DictReader(f))
    rng.shuffle(puzzles)
    bins = [0] * 5
    for r in puzzles:
        rating = int(r["Rating"])
        i = sum(rating >= x for x in [1200, 1500, 1800, 2100])
        if bins[i] >= 100:
            continue
        b = chess.Board(r["FEN"])
        moves = r["Moves"].split()
        b.push_uci(moves[0])
        if add(
            "puzzle",
            r["GameUrl"].split("/game/")[-1][:8],
            b,
            start=r["FEN"],
            history=moves[:1],
            answer=moves[1],
            pid=r["PuzzleId"],
            rating=rating,
            theme=r["Themes"],
        ):
            bins[i] += 1
        if sum(bins) == 500:
            break
    path = "data/processed/endgames-pilot.jsonl"
    assert digest(path) == "c1c2dbf9c511e4f25d3709f702f4071c35b1bf6497e45aa29ec5276649e89ff6"
    for j, line in enumerate(Path(path).read_text().splitlines()):
        r = json.loads(line)
        add("exact", str(j), chess.Board(r["fen"]), wdl=r["wdl"], scores=r["move_wdl"])
    for game in games:
        b = game.board()
        for m in game.mainline_moves():
            if b.is_castling(m) or b.is_en_passant(m) or m.promotion or b.is_repetition(2):
                if add(
                    "stress",
                    game.headers["Site"].split("/")[-1][:8],
                    b,
                    history=[a.uci() for a in b.move_stack],
                    event=m.uci(),
                ):
                    break
            b.push(m)
        if sum(r["s"] == "stress" for r in rows) >= 200:
            break
    rng.shuffle(rows)
    from collections import Counter

    print(counts, bins, Counter(r["s"] for r in rows), flush=True)
    save(out / "rows.json", rows)


def load():
    return json.loads((out / "rows.json").read_text())


def trace(start, end):
    import torch
    from tiny_chess.games.chess import ChessPosition
    from tiny_chess.network import encode
    from tiny_chess.training.checkpoints import load_checkpoint

    from nanomind.adapter import trace_cycles

    torch.set_num_threads(1)
    rows = load()
    if start % 32 or start < 0 or end <= start:
        raise ValueError("start at a valid batch boundary")
    save(
        out / "trace-inputs.json",
        dict(
            rows=digest(out / "rows.json"),
            models=[digest("models/" + m + ".pt") for m in ("16k", "123k")],
            adapter=digest("src/nanomind/adapter.py"),
        ),
    )
    for name in ["16k", "123k"]:
        net = load_checkpoint(Path("models") / (name + ".pt")).network.eval()
        for a in range(start, min(end, len(rows)), 32):
            path = out / f"{name}-{a}.gz"
            if path.exists():
                continue
            positions = []
            for r in rows[a : a + 32]:
                pos = ChessPosition.from_fen(
                    r.get("start", chess.STARTING_FEN) if "history" in r else r["fen"]
                )
                for m in r.get("history", []):
                    pos = pos.play(chess.Move.from_uci(m))
                assert pos.board.fen() == r["fen"] and not pos.is_over()
                positions.append(net.adopt(pos))
            t = time.perf_counter()
            x, masks = map(torch.from_numpy, encode(positions))
            logits = trace_cycles(net, x, masks).logits
            elapsed = time.perf_counter() - t
            with torch.no_grad():
                assert torch.equal(net(x, masks)[0].float(), logits[-1])
            batch = []
            for i, pos in enumerate(positions):
                ids = masks[i].nonzero().flatten()
                moves = [pos.index_to_move(int(j)).uci() for j in ids]
                assert set(moves) == {m.uci() for m in pos.board.legal_moves}
                z = logits[:, i, ids]
                p = z.softmax(-1)
                assert torch.isfinite(z).all() and torch.allclose(p.sum(-1), torch.ones(len(z)))
                top = p.sort(descending=True).values
                batch.append(
                    dict(
                        m=moves,
                        z=z.tolist(),
                        idx=ids.tolist(),
                        entropy=(-(p * p.clamp_min(1e-30).log()).sum(-1)).tolist(),
                        margin=(top[:, 0] - (top[:, 1] if len(ids) > 1 else 0)).tolist(),
                        drift=(p.diff(dim=0).abs().sum(-1) / 2).tolist(),
                        batch_seconds=elapsed,
                    )
                )
            tmp = path.with_suffix(".part")
            tmp.write_bytes(gzip.compress(json.dumps(batch).encode()))
            tmp.rename(path)
            if a % 320 == 0:
                print(name, a, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "manifest":
        manifest()
    else:
        trace(*map(int, sys.argv[2:]))
