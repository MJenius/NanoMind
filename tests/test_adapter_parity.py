"""Native parity for the per-cycle adapter (run in the upstream environment).

$env:PYTHONPATH = "src"
vendor\\tiny-chess-networks\\.venv\\Scripts\\python.exe -m pytest tests/test_adapter_parity.py
"""

import csv
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
tiny_chess = pytest.importorskip("tiny_chess.training.checkpoints", reason="upstream env absent")
import chess  # noqa: E402
import torch  # noqa: E402
from tiny_chess.games.chess import ChessPosition  # noqa: E402
from tiny_chess.network import encode  # noqa: E402

from nanomind.adapter import trace_cycles  # noqa: E402

SOURCES = json.loads((ROOT / "configs/sources.json").read_text())
CHECKPOINTS = {a["id"]: a for a in SOURCES["assets"] if a["id"].startswith("checkpoint-")}
pytestmark = pytest.mark.integration


def _positions():
    """Fixture FENs plus a short game with history (exercises repetition marks)."""
    out = []
    with open(ROOT / "tests/fixtures/chessbench-smoke.csv", newline="") as f:
        for row in csv.DictReader(f):
            out.append(ChessPosition.from_fen(row["FEN"]))
    pos = ChessPosition.from_fen(chess.STARTING_FEN)
    out.append(pos)
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]:
        pos = pos.play(chess.Move.from_uci(uci))
        out.append(pos)
    return out


@pytest.fixture(scope="module", params=sorted(CHECKPOINTS))
def checkpoint(request):
    asset = CHECKPOINTS[request.param]
    path = ROOT / asset["path"]
    if not path.exists():
        pytest.skip(f"{path} not acquired")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"]
    ckpt = tiny_chess.load_checkpoint(path)
    return asset, ckpt.network


def test_native_cycle_count(checkpoint):
    asset, net = checkpoint
    assert net.body.loops == asset["native_cycles_from_recipe"]


def test_final_cycle_matches_native(checkpoint):
    _, net = checkpoint
    positions = _positions()
    inputs, masks = encode([net.adopt(p) for p in positions])
    x, m = torch.from_numpy(inputs), torch.from_numpy(masks)
    with torch.no_grad():
        native, _ = net(x, m)
    trace = trace_cycles(net, x, m)
    assert trace.logits.shape[0] == net.body.loops
    assert torch.equal(trace.logits[-1], native.float())
    assert torch.equal(trace.logits[-1].argmax(-1), native.argmax(-1))


def test_legal_mask_matches_python_chess(checkpoint):
    _, net = checkpoint
    for pos in _positions():
        mask = pos.legal_mask()
        board = pos.board
        if pos.is_over():
            # Upstream treats claimable draws (e.g. threefold) as terminal: empty mask.
            assert not mask.any()
            assert board.is_game_over(claim_draw=True)
            continue
        decoded = {pos.index_to_move(int(i)) for i in mask.nonzero()[0]}
        assert decoded == set(board.legal_moves)
        trace = trace_cycles(net, *map(torch.from_numpy, encode([net.adopt(pos)])))
        for c in range(trace.logits.shape[0]):
            assert pos.index_to_move(int(trace.logits[c, 0].argmax())) in board.legal_moves


def test_rejects_extrapolated_cycles(checkpoint):
    _, net = checkpoint
    inputs, masks = encode([net.adopt(ChessPosition.from_fen(chess.STARTING_FEN))])
    with pytest.raises(ValueError):
        trace_cycles(net, torch.from_numpy(inputs), torch.from_numpy(masks), net.body.loops + 1)


def test_incremental(checkpoint):
    from nanomind.adapter import best_indices, decode, initialize, step

    _, net = checkpoint
    fens = [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 3",
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    ]
    positions = [net.adopt(ChessPosition.from_fen(f)) for f in fens]
    x, m = map(torch.from_numpy, encode(positions))
    for pos, mask in zip(positions, m, strict=True):
        assert {pos.index_to_move(int(i)) for i in mask.nonzero().flatten()} == set(
            pos.board.legal_moves
        )
    original = initialize(net, x, m)
    a = original
    with pytest.raises(ValueError):
        decode(a)
    for h in range(1, net.body.loops + 1):
        a = step(a)
        assert torch.equal(decode(a), trace_cycles(net, x, m, h).logits[-1])
        assert best_indices(a)[-2:] == [None, None]
        assert torch.equal(decode(step(original)), trace_cycles(net, x, m, 1).logits[0])
    with pytest.raises(ValueError):
        step(a)
