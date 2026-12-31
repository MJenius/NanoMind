"""Generate independent pilot-only positions and verify every legal successor."""

import hashlib
import json
import random
import tomllib
from pathlib import Path

import chess.syzygy

ROOT = Path(__file__).resolve().parents[1]


def generate():
    cfg = tomllib.loads((ROOT / "configs/phase0.toml").read_text())["pilot"]
    rng = random.Random(cfg["seed"])
    registry = json.loads((ROOT / "configs/sources.json").read_text())
    for item in registry["assets"]:
        if item["role"] == "offline_exact_endgame":
            if hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(item["path"])
    seen = set()
    with chess.syzygy.open_tablebase(ROOT / "data/raw/syzygy") as tb:
        while len(seen) < cfg["endgame_positions"]:
            board = chess.Board(None)
            for sq, piece in zip(rng.sample(range(64), 3), "Kk" + "QR"[len(seen) % 2], strict=True):
                board.set_piece_at(sq, chess.Piece.from_symbol(piece))
            board.turn = rng.choice([True, False])
            fen = board.fen()
            if not board.is_valid() or board.is_game_over() or fen in seen:
                continue
            scores = {}
            for move in list(board.legal_moves):
                board.push(move)
                scores[move.uci()] = -tb.probe_wdl(board)
                board.pop()
            wdl = tb.probe_wdl(board)
            if max(scores.values()) != wdl:
                raise ValueError(fen)
            seen.add(fen)
            yield dict(
                fen=fen,
                split="pilot",
                seed=cfg["seed"],
                wdl=wdl,
                dtz=tb.probe_dtz(board),
                move_wdl=scores,
            )


if __name__ == "__main__":
    rows = list(generate())
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    path = ROOT / "data/processed/endgames-pilot.jsonl"
    path.parent.mkdir(exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise FileExistsError(path)
    if not path.exists():
        path.write_bytes(data)
    print(len(rows), sum(len(row["move_wdl"]) for row in rows), hashlib.sha256(data).hexdigest())
