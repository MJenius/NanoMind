import numpy as np
import pytest

from nanomind.controller import KEEP, RECALL, THINK, History, run, select


def linear(n, bias):
    return dict(mean=np.zeros(n), scale=np.ones(n), layers=[(np.zeros((n, 1)), np.array([bias]))])


def policy(k=1):
    rank = linear(18, 0.0)
    rank["layers"][0][0][11] = 1
    return dict(native=4, k=k, margin=0.0, threshold=0.0, rank=rank, value=linear(17, 1.0))


def test_actions_and_causal_stop():
    z = iter([[10, 0], [0, 1]])
    d = run(policy(), ["a", "b"], lambda: next(z), 2)
    assert d.move == "a" and d.origin == 1 and [x["action"] for x in d.trace] == [THINK, RECALL]
    p = policy()
    p["value"] = linear(17, -1.0)
    z = iter([[0, 1]])
    assert run(p, ["a", "b"], lambda: next(z), 4).trace[-1]["action"] == KEEP
    assert run(p, [], None, 4).move is None
    with pytest.raises(ValueError):
        run(p, ["a"], None, 5)


def test_fallback():
    def read():
        if calls:
            return [np.nan, 1]
        calls.append(1)
        return [1, 0]

    calls = []
    d = run(policy(), ["a", "b"], read, 4)
    assert d.move == "a" and d.reason == "ValueError"
    clock = iter([1, 3])
    assert (
        run(policy(), ["a"], lambda: [0], 4, deadline=2, clock=lambda: next(clock)).reason
        == "timeout"
    )
    with pytest.raises(TimeoutError):
        run(policy(), ["a"], None, 4, deadline=0)


def test_features_and_masks():
    hist = History(4)
    x = hist.observe([0])
    assert np.isfinite(x).all() and x[0, 4] == 0
    hist.observe([2])
    np.testing.assert_array_equal(x, History(4).observe([0]))
    assert select([0], [1, 1], [1, 1], 1) == (1, [1])
    assert select([], [1], [1], 0) == (0, [])


def test_batch_replay_matches_stream(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from p2_train import score, states

    rng = np.random.default_rng(47)
    logits = rng.normal(size=(24, 4, 3))
    X = np.zeros((24, 4, 4, 18))
    for i, z in enumerate(logits):
        history = History(4)
        for t, a in enumerate(z):
            X[i, t, : t + 1] = history.observe(a)
    for k in [0, 1, 2, 4]:
        model = policy(k)
        choices, _ = states(X, logits.argmax(-1), score(model["rank"], X), k, 0)
        for i, z in enumerate(logits):
            d = run(model, list("abc"), iter(z).__next__, 4)
            assert d.origin == choices[i, -1] + 1
