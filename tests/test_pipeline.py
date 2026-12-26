"""Small, fast tests for the production pipeline (config -> stage argv)."""

import json
import os
import tempfile

from brain.train.pipeline import (
    load_config, stage_argv, run_pipeline, _steps_to_max_iters,
)

TWO_STAGE = {
    "pretrain": {"data": "data/dialog_v2.txt", "out": "data/gpt_v2.pt",
                 "tok": "data/gpt_v2_tok.json", "n-layer": 8},
    "finetune": {"data": "data/alpaca_train.txt", "out": "data/gpt_v2_ft.pt",
                 "tok": "data/gpt_v2_tok.json",
                 "warm_start_from": "data/gpt_v2.pt", "max-iters": 4000},
}


def _write(tmp, obj):
    path = os.path.join(tmp, "pipeline.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return path


def test_load_two_stage_config():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = load_config(_write(tmp, TWO_STAGE))
        assert set(cfg) == {"pretrain", "finetune"}


def test_load_bare_stage_dicts():
    with tempfile.TemporaryDirectory() as tmp:
        assert load_config(_write(tmp, {"data": "x.txt", "out": "y.pt"})) \
            == {"pretrain": {"data": "x.txt", "out": "y.pt"}}
        assert load_config(_write(tmp, {"data": "x.txt", "out": "y.pt",
                                        "warm_start_from": "z.pt"})) \
            == {"finetune": {"data": "x.txt", "out": "y.pt",
                             "warm_start_from": "z.pt"}}


def test_pretrain_argv_has_no_resume():
    argv = stage_argv(TWO_STAGE, "pretrain")
    assert argv[0] == "data/dialog_v2.txt"
    assert "--resume" not in argv
    assert "--n-layer" in argv


def test_finetune_argv_chains_warm_start():
    argv = stage_argv(TWO_STAGE, "finetune")
    assert argv[0] == "data/alpaca_train.txt"
    assert argv[-2:] == ["--resume", "data/gpt_v2.pt"]


def test_finetune_explicit_resume_wins():
    cfg = {"finetune": {**TWO_STAGE["finetune"], "resume": "data/other.pt"}}
    argv = stage_argv(cfg, "finetune")
    assert argv[-2:] == ["--resume", "data/other.pt"]


def test_steps_key_does_not_leak_into_argv():
    # a "steps": N stage must never pass --steps to the trainer (regression:
    # it used to leak and crash train_gpt.py with 'unrecognized arguments')
    cfg = {"finetune": {"data": "data/alpaca_train.txt",
                        "out": "data/gpt_v2_ft.pt", "tok": "data/gpt_v2_tok.json",
                        "warm_start_from": "data/gpt_v2.pt", "steps": 500}}
    argv = stage_argv(cfg, "finetune")
    assert "--steps" not in argv


def test_steps_only_budget_injects_max_iters(monkeypatch):
    # steps-only config (no --max-iters): the budget must be injected as
    # --max-iters resume_iter + steps, not silently dropped (regression)
    monkeypatch.setattr(
        "torch.load",
        lambda path, **kw: {"iter": 6000},
    )
    argv = ["data/alpaca.txt", "--resume", "data/gpt_v2.pt"]
    out = _steps_to_max_iters(argv, 500)
    assert "--max-iters" in out and out[out.index("--max-iters") + 1] == "6500"
    assert "--steps" not in out


def test_steps_budget_extends_max_iters(monkeypatch):
    # a finished pretrain checkpoint carries iter 6000; a 500-step fine-tune
    # must run to 6500, not to the stale 4000 (which would train 0 steps)
    monkeypatch.setattr(
        "torch.load",
        lambda path, **kw: {"iter": 6000},
    )
    argv = ["data/alpaca.txt", "--max-iters", "4000",
            "--resume", "data/gpt_v2.pt"]
    out = _steps_to_max_iters(argv, 500)
    assert "--max-iters" in out and out[out.index("--max-iters") + 1] == "6500"
    assert out.index("--resume") == len(out) - 2  # unchanged otherwise


def test_run_skips_stage_when_output_exists():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "gpt_v2.pt")
        open(out, "w").close()  # pretend a checkpoint exists
        cfg = {"pretrain": {"data": "x.txt", "out": out}}
        path = _write(tmp, cfg)
        calls = []

        def fake_train(argv):
            calls.append(argv)

        import brain.train.train_gpt as tg
        real = tg.main
        tg.main = fake_train
        try:
            run_pipeline(path)  # exists -> skip, no call
            run_pipeline(path, force=True)  # force -> exactly one call
        finally:
            tg.main = real
        assert len(calls) == 1, "only the --force run may train"
        assert calls[0][0] == "x.txt"