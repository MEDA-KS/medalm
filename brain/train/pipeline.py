"""pipeline.py — the production process: pretrain the brain, then fine-tune it.

    python -m brain pipeline run      --config configs/pipeline.json [--force]
    python -m brain pipeline train    --config configs/pipeline.json   # stage 1 only
    python -m brain pipeline finetune --config configs/pipeline.json   # stage 2 only
    python -m brain pipeline serve    --checkpoint data/gpt_v2_ft.pt [--port 8765]

A pipeline config is a JSON file with two stage dicts, whose keys are the
train_gpt.py command-line flags plus pipeline-only keys:

    { "pretrain": { "data": ..., "out": ..., "tok": ... },      # stage 1
      "finetune": { "data": ..., "out": ..., "tok": ...,
                    "warm_start_from": "data/gpt_v2.pt",        # stage 2
                    "experience": "data/experience.txt" } }

"experience" (finetune only, optional) is the verified self-learning buffer
(brain/train/selflearn.py): if present and non-empty, it is merged with the
base corpus before training — the model re-learns its own verified answers.

"warm_start_from" is the fine-tune hand-off: stage 2 resumes from the stage-1
checkpoint (model + optimizer) instead of training from scratch — that is the
"train the brain, then fine-tune it" process.

Production behaviours:
  * each stage SKIPS itself when its --out checkpoint already exists
    (--force retrains it, --resume-last continues an interrupted run)
  * a finetune stage may give "steps": N instead of "max-iters": N — the
    run then does N steps after its warm start, whatever iteration the
    checkpoint it resumes from is at (fresh pretrain, snapshot, or finished)
  * encoded corpora are cached (<data>.ids.npy) so re-runs skip encoding
  * train_gpt.py snapshots every N iters and keeps the best-validation
    checkpoint; every checkpoint embeds its config, tokenizer path and
    training args, so a run is fully reproducible from the artifacts alone
  * torch device is automatic: same command trains on GPU when present
"""

import argparse
import json
import os

STAGES = ("pretrain", "finetune")


def load_config(path):
    """Accepts a two-stage pipeline file, or a bare dict meant as one stage."""
    cfg = json.load(open(path, encoding="utf-8"))
    if isinstance(cfg, dict) and not (set(STAGES) & set(cfg)):
        stage = "finetune" if "warm_start_from" in cfg else "pretrain"
        return {stage: cfg}
    return cfg


EXPERIENCE_KEY = "experience"


def _merged_corpus(base, exp_path):
    """Concatenate the base corpus and the verified self-learning buffer into
    one training file, rebuilt whenever either changes (mtime)."""
    merged = "data/finetune_corpus.txt"
    base_m = os.path.getmtime(base)
    exp_m = os.path.getmtime(exp_path) if os.path.exists(exp_path) else 0
    if (not os.path.exists(merged)
            or os.path.getmtime(merged) < max(base_m, exp_m)):
        with open(base, encoding="utf-8") as fb, \
             open(exp_path, encoding="utf-8") as fe, \
             open(merged, "w", encoding="utf-8") as fo:
            fo.write(fb.read())
            fo.write(fe.read())
        print(f"pipeline: merged verified experience -> {merged}")
    return merged


def stage_argv(cfg, stage):
    """Build the train_gpt.py argv for one stage, chaining the fine-tune."""
    d = dict(cfg.get(stage) or {})
    if not d:
        return None
    exp = d.pop(EXPERIENCE_KEY, None)
    d.pop("steps", None)  # pipeline-only key; translated to --max-iters by run_pipeline
    data = str(d.pop("data"))
    # fine-tune trains on the base corpus PLUS the verified self-learned
    # experience buffer (pipeline-only key; harmless when the file is absent)
    if (stage == "finetune" and exp and os.path.exists(exp)
            and os.path.getsize(exp) > 0):
        data = _merged_corpus(data, exp)
    resume = d.pop("resume", None)
    if stage == "finetune" and resume is None:
        resume = d.pop("warm_start_from", None)
    argv = [data]
    for k, v in sorted(d.items()):
        argv += [f"--{k}", str(v)]
    if resume:
        argv += ["--resume", resume]
    return argv


def _out(cfg, stage):
    return (cfg.get(stage) or {}).get("out")


def _steps_to_max_iters(argv, steps):
    """Set the fine-tune budget to 'resume_iter + steps': replace the
    --max-iters value if one is present, else append --max-iters <end>.
    (A stage config that gives only "steps": N must never leak --steps
    into the trainer, which does not accept it.)"""
    if not steps or "--resume" not in argv:
        return argv
    import torch
    i = argv.index("--resume")
    ck = torch.load(argv[i + 1], map_location="cpu", weights_only=False)
    end = int(ck.get("iter", 0)) + steps
    out, done = [], False
    for idx, a in enumerate(argv):
        if not done and a == "--max-iters" and idx + 1 < len(argv):
            out += ["--max-iters", str(end)]
            done = True
        else:
            out.append(a)
    if not done:
        out += ["--max-iters", str(end)]
    return out


def run_pipeline(path, force=False, resume_last=False, stage=None):
    cfg = load_config(path)
    targets = (stage,) if stage else STAGES
    for s in targets:
        argv = stage_argv(cfg, s)
        if argv is None:
            print(f"pipeline: config has no '{s}' stage — skipping")
            continue
        out = _out(cfg, s)
        if out and os.path.exists(out) and not force:
            if resume_last:
                argv += ["--resume", out]
            else:
                print(f"pipeline: {s} output exists ({out}) — skipping. "
                      f"(--force retrains, --resume-last continues it)")
                continue
        steps = (cfg.get(s) or {}).get("steps")
        argv = _steps_to_max_iters(argv, steps)
        print(f"\n=== pipeline stage: {s} ===\n$ python -m brain train {' '.join(argv)}")
        from brain.train.train_gpt import main as train_main
        train_main(argv)


def serve(ckpt, port):
    from brain.view.chat_server import main as serve_main
    serve_main([ckpt, "--port", str(port)])


def main(argv=None):
    p = argparse.ArgumentParser(prog="pipeline",
                                description="pretrain brain -> fine-tune -> serve")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "train", "finetune"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", required=True)
        sp.add_argument("--force", action="store_true")
        sp.add_argument("--resume-last", action="store_true")
    sp = sub.add_parser("serve")
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--port", type=int, default=8765)
    args = p.parse_args(argv)

    if args.cmd == "serve":
        serve(args.checkpoint, args.port)
        return 0
    stage = None if args.cmd == "run" else args.cmd
    return run_pipeline(args.config, force=args.force,
                        resume_last=args.resume_last, stage=stage)


if __name__ == "__main__":
    raise SystemExit(main())