"""Phase 0 runtime gates (0.3 teacher/data, 0.5 pilot runtime). Writes artifacts/setup/phase0-gates.json.

Teacher/data gates run in the NanoMind env:
    .\\.venv\\Scripts\\python.exe scripts/phase0_gates.py
Model timing gate (needs upstream tiny_chess) runs in the upstream env:
    $env:PYTHONPATH="src"; vendor\\tiny-chess-networks\\.venv\\Scripts\\python.exe scripts/phase0_gates.py --model
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import tracemalloc
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import chess.syzygy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/setup"


def stockfish_gate() -> dict:
    exe = ROOT / "tools/bin/stockfish.exe"
    engine = chess.engine.SimpleEngine.popen_uci(str(exe))
    try:
        board = chess.Board()
        t = time.perf_counter()
        info = engine.analyse(board, chess.engine.Limit(nodes=20000))
        mate = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
        best = engine.play(mate, chess.engine.Limit(nodes=20000)).move
        return {
            "status": "passed" if best == chess.Move.from_uci("a1a8") else "failed",
            "id": engine.id,
            "startpos_score_cp_white": info["score"].white().score(),
            "back_rank_mate_found": best.uci(),
            "seconds": round(time.perf_counter() - t, 3),
        }
    finally:
        engine.quit()


def syzygy_gate() -> dict:
    with chess.syzygy.open_tablebase(str(ROOT / "data/raw/syzygy")) as tb:
        kqk = chess.Board("8/8/8/8/8/8/1Q6/K6k w - - 0 1")
        krk = chess.Board("8/8/8/8/8/8/1R6/K6k b - - 0 1")
        probes = {
            "KQvK_wtm_wdl": tb.probe_wdl(kqk),
            "KQvK_wtm_dtz": tb.probe_dtz(kqk),
            "KRvK_btm_wdl": tb.probe_wdl(krk),
        }
    ok = probes["KQvK_wtm_wdl"] == 2 and probes["KRvK_btm_wdl"] == -2
    return {"status": "passed" if ok else "failed", **probes}


def puzzles_gate(smoke_ids: set[str]) -> dict:
    path = ROOT / "data/raw/puzzles/lichess-puzzles.csv"
    rows = illegal = 0
    overlap = set()
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows += 1
            if row["PuzzleId"] in smoke_ids:
                overlap.add(row["PuzzleId"])
            board = chess.Board(row["FEN"])
            try:
                for uci in row["Moves"].split():
                    move = chess.Move.from_uci(uci)
                    if move not in board.legal_moves:
                        raise ValueError
                    board.push(move)
            except ValueError:
                illegal += 1
    return {
        "status": "passed" if rows and not illegal else "failed",
        "rows": rows,
        "illegal_lines": illegal,
        "overlap_with_chessbench_smoke_ids": sorted(overlap),
        "note": "Prefix of Lichess puzzle DB; ChessBench also derives from Lichess puzzles, so "
        "overlap with upstream training/eval puzzles beyond the smoke ids is not ruled out.",
    }


def games_gate() -> dict:
    text = (ROOT / "data/raw/games/sample.pgn").read_text(encoding="utf-8")
    stream = io.StringIO(text)
    games = plies = errors = 0
    dates = set()
    while (game := chess.pgn.read_game(stream)) is not None:
        games += 1
        errors += len(game.errors)
        dates.add(game.headers.get("UTCDate", "")[:7])
        plies += sum(1 for _ in game.mainline_moves())
    return {
        "status": "passed" if games and not errors else "failed",
        "games": games,
        "plies": plies,
        "parse_errors": errors,
        "months": sorted(dates),
    }


def model_gate() -> dict:
    import psutil
    import torch
    from tiny_chess.network import encode
    from tiny_chess.training.checkpoints import load_checkpoint

    from nanomind.adapter import trace_cycles

    torch.set_num_threads(1)
    rows = list(csv.DictReader((ROOT / "data/raw/puzzles/lichess-puzzles.csv").open()))[:256]
    from tiny_chess.games.chess import ChessPosition

    result = {}
    for name in ("16k", "123k"):
        net = load_checkpoint(ROOT / f"models/{name}.pt").network
        positions = [net.adopt(ChessPosition.from_fen(r["FEN"])) for r in rows]
        tracemalloc.start()
        t0 = time.perf_counter()
        inputs, masks = encode(positions)
        t1 = time.perf_counter()
        x, m = torch.from_numpy(inputs), torch.from_numpy(masks)
        native_t = time.perf_counter()
        with torch.no_grad():
            native, _ = net(x, m)
        native_t = time.perf_counter() - native_t
        t2 = time.perf_counter()
        trace = trace_cycles(net, x, m)
        t3 = time.perf_counter()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        moves = trace.logits.argmax(-1)
        changes = (moves[1:] != moves[:-1]).sum(0)
        result[name] = {
            "positions": len(rows),
            "threads": 1,
            "cycles": int(net.body.loops),
            "encode_ms_per_pos": round(1000 * (t1 - t0) / len(rows), 3),
            "native_forward_ms_per_pos": round(1000 * native_t / len(rows), 3),
            "trace_ms_per_pos": round(1000 * (t3 - t2) / len(rows), 3),
            "final_cycle_bitwise_equal_native": bool(torch.equal(trace.logits[-1], native.float())),
            "positions_with_any_argmax_change_across_cycles": int((changes > 0).sum()),
            "python_peak_traced_bytes": peak,
            "process_rss_bytes": psutil.Process().memory_info().rss,
        }
    return {"status": "measured", **result}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.model:
        out, report = OUT / "phase0-model-runtime.json", {"model_runtime": model_gate()}
    else:
        with (ROOT / "tests/fixtures/chessbench-smoke.csv").open(newline="") as f:
            smoke = {r["PuzzleId"] for r in csv.DictReader(f)}
        report = {
            "stockfish": stockfish_gate(),
            "syzygy": syzygy_gate(),
            "puzzles": puzzles_gate(smoke),
            "games": games_gate(),
        }
        out = OUT / "phase0-gates.json"
    report["kind"] = "phase0_gate_check_not_research_result"
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
