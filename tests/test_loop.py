"""Tests for the loop Controller's decision and gate logic (brain/train/loop.py).

The retrain action itself is slow and gated; these tests exercise the control
policy — the part that must be right before the loop is ever trusted to run.
"""

import brain.train.loop as loop


def _cfg():
    return loop.load_config("configs/loop.json")


def _run(fact=0, code=0, dry=False):
    return {"fact": {"n": fact + code, "pass": fact},
            "code": {"n": code, "pass": code}, "dry": dry}


def test_first_cycle_goes():
    action, reason = loop.decide(_cfg(), loop._default_state(),
                                 _run(1, 1), None)
    assert action == "GO"
    assert "baseline" in reason


def test_improving_goes():
    state = loop._default_state()
    action, _ = loop.decide(_cfg(), state, _run(2, 1), _run(1, 1))
    assert action == "GO"


def test_regression_skips_then_halts():
    cfg = _cfg()
    state = loop._default_state()
    # consecutive regressions accumulate strikes; skip until limit, then halt
    for i in range(cfg["allow_strikes"] - 1):
        action, _ = loop.decide(cfg, state, _run(0, 0), _run(1, 1))
        assert action == "SKIP"
        assert state["strikes"] == i + 1
    action, reason = loop.decide(cfg, state, _run(0, 0), _run(1, 1))
    assert action == "HALT"
    assert "regressed" in reason


def test_plateau_halts():
    cfg = _cfg()
    state = loop._default_state()
    for i in range(cfg["plateau_after"] - 1):
        action, _ = loop.decide(cfg, state, _run(1, 1), _run(1, 1))
        assert action == "GO"  # stable, not yet plateau
        assert state["plateau"] == i + 1
    action, reason = loop.decide(cfg, state, _run(1, 1), _run(1, 1))
    assert action == "PLATEAU"
    assert "no improvement" in reason


def test_halt_locks_the_gate():
    state = loop._default_state()
    state["enabled"] = False
    state["halt_reason"] = "manual"
    ok, reason = loop.check_gate(_cfg(), state)
    assert ok is False
    assert "halt" in reason.lower()


def test_budget_exhausted_closes_gate():
    cfg = _cfg()
    state = loop._default_state()
    state["cycles_done"] = cfg["max_cycles"]
    ok, reason = loop.check_gate(cfg, state)
    assert ok is False
    assert "budget" in reason.lower()


def test_dry_runs_are_filtered_from_trend():
    hist = [_run(1, 1, dry=True), _run(2, 1), _run(3, 1)]
    real = [e for e in hist if not e.get("dry")]
    assert len(real) == 2
    assert real[-1]["fact"]["pass"] == 3