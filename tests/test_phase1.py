import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from labels import policies
from phase1 import save
from report_p1 import interval, metrics


def test_metrics():
    result = metrics(np.array([[1, 0, 1], [0, 1, 0], [1, 0.98, 0.98]]), 0.02)
    assert result["count"] == 1
    assert result["recovered"] == 1
    assert result["severity"] == pytest.approx(0.34)
    assert interval(np.ones(5)) == [1, 1]


def test_prefix():
    d = dict(m=["a", "b"], z=[[1, 0], [0, 2], [1, 0]])
    seq, extra = policies(d)
    assert seq == ["a", "b", "a"]
    assert extra == dict(conf="b", vote="a", mean="a")
    assert policies(dict(d, z=d["z"][:2]))[0] == seq[:2]


def test_cache(tmp_path):
    path = tmp_path / "entry"
    save(path, [1])
    save(path, [1])
    with pytest.raises(ValueError):
        save(path, [2])


def test_mover_and_legal_terminal():
    import chess
    import chess.engine

    w = chess.engine.PovWdl(chess.engine.Wdl(720, 200, 80), chess.BLACK)
    assert w.pov(chess.BLACK).expectation() == pytest.approx(0.82)
    assert w.pov(chess.WHITE).expectation() == pytest.approx(0.18)
    b = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    b.push_uci("a1a8")
    assert b.is_checkmate() and b.outcome().winner == chess.WHITE


def test_oracle_and_retention():
    from report_p1 import analyze

    results = analyze(
        [(["a", "b"], [1, 0], {"vote": 1}, 0), (["c", "d"], [0, 1], {"vote": 0}, 1)], 0
    )
    assert results["fixed"] == [0.5, 0.5]
    assert results["oracle"] == [0.5, 1.0]
    assert results["severity"] == 0.5
    assert results["envelope"][0] == [0, 1.0, 1.5]
    assert results["vote"][0] == 0.5
