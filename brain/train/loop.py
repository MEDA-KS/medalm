"""loop.py — the Controller: run the brain's self-improvement loop, supervised.

MVC for the learning loop:
  * Model    = the GPT brain (data/gpt_v2.pt, data/gpt_v2_ft.pt) + memory brain
  * View     = the chat server and the selflearn history table
  * THIS     = the Controller that orchestrates them:

        measure  ->  decide  ->  harvest  ->  retrain

  and gates every action through a control policy (configs/loop.json) so the
  loop runs on its own but stays under control.

The two rules that make this safe (do NOT remove):
  1. HARVEST is always verified-gated (selflearn.py): only answers an outside
     oracle accepted may enter the experience buffer. A model that trains on
     its own UNVERIFIED output collapses.
  2. RETRAIN only when the measured trend is not regressing. If the brain got
     worse, retraining wastes hours and feeds the regression.

Controls:
  * budget    — max_cycles hard cap on cycles
  * strikes   — consecutive regressions; reaching allow_strikes auto-halts
  * plateau   — plateau_after runs with no improvement auto-halts (signal to
                scale up or broaden the curriculum, not to trust a flat loop)
  * halt      — touch the state file or `loop halt`; a halted loop refuses to
                run until a human resumes it
  * audit     — every action is logged to loop_log.json

Usage (wired into the CLI):
  python -m brain loop run          one supervised cycle (measure+decide+act)
  python -m brain loop run --auto N run up to N cycles, gating between them
  python -m brain loop measure      step only — no retrain (daytime dry check)
  python -m brain loop status       state, budget, strikes, last decision
  python -m brain loop halt         stop the loop until a human resumes it
  python -m brain loop resume       allow it to run again
  python -m brain loop history      the audit log
"""

import argparse
import json
import os
import subprocess
import sys
import time

from brain.train.selflearn import (
    HISTORY_PATH, load_curriculum, step as selflearn_step,
)

DEFAULT_CONFIG = {
    "enabled": True,
    "model": {"ckpt": "data/gpt_v2_ft.pt",
              "memory": "data/memory_wiki.pt",
              "curriculum": "data/selflearn_curriculum.json"},
    "max_cycles": 100,
    "allow_strikes": 3,
    "plateau_after": 5,
    "retrain": {"config": "configs/pipeline.json", "stage": "finetune"},
    "news": {"enabled": True, "config": "configs/news.json",
             "max_harvest": 5},
    "state_file": "data/loop_state.json",
    "log_file": "data/loop_log.json",
}


# ------------------------------------------------------------ config / state
def load_config(path="configs/loop.json"):
    if os.path.exists(path):
        cfg = json.load(open(path, encoding="utf-8"))
    else:
        cfg = {}
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    merged["model"] = dict(DEFAULT_CONFIG["model"], **merged.get("model", {}))
    merged["retrain"] = dict(DEFAULT_CONFIG["retrain"],
                             **merged.get("retrain", {}))
    return merged


def _default_state():
    return {"enabled": True, "cycles_done": 0, "strikes": 0,
            "plateau": 0, "last_decision": None, "last_ts": None,
            "halt_reason": None}


def load_state(cfg):
    p = cfg["state_file"]
    if os.path.exists(p):
        try:
            st = json.load(open(p, encoding="utf-8"))
        except Exception:
            st = {}
    else:
        st = {}
    s = dict(_default_state())
    s.update(st)
    return s


def save_state(cfg, state):
    with open(cfg["state_file"], "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)


def audit(cfg, entry):
    log = []
    if os.path.exists(cfg["log_file"]):
        try:
            log = json.load(open(cfg["log_file"], encoding="utf-8"))
        except Exception:
            log = []
    entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
    log.append(entry)
    json.dump(log[-500:], open(cfg["log_file"], "w", encoding="utf-8"),
              indent=1)


def check_gate(cfg, state):
    """Is the loop allowed to act? Returns (ok, reason)."""
    if not state["enabled"]:
        return False, f"loop is halted: {state.get('halt_reason') or 'no reason given'}"
    if not cfg.get("enabled", True):
        return False, "disabled in config"
    if state["cycles_done"] >= cfg["max_cycles"]:
        return False, f"budget exhausted ({cfg['max_cycles']} cycles)"
    return True, None


# ------------------------------------------------------------- trend / decide
def read_history():
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        return json.load(open(HISTORY_PATH, encoding="utf-8"))
    except Exception:
        return []


def _score(e):
    f = e.get("fact") or {}
    c = e.get("code") or {}
    return (f.get("pass", 0) or 0) + (c.get("pass", 0) or 0)


def decide(cfg, state, cur_run, prev_run):
    """Return (action, reason). Counts strikes/plateau in `state` so the
    decision is the single source of truth for the control counters."""
    if prev_run is None:
        state["plateau"], state["strikes"] = 0, 0
        return "GO", "first cycle — establish baseline"
    cur = _score(cur_run)
    prev = _score(prev_run)
    if cur > prev:
        state["plateau"], state["strikes"] = 0, 0
        return "GO", f"improving ({prev} -> {cur} verified passes)"
    if cur == prev:
        state["plateau"] = state.get("plateau", 0) + 1
        state["strikes"] = 0
        if state["plateau"] >= cfg["plateau_after"]:
            return "PLATEAU", f"no improvement for {state['plateau']} runs " \
                              f"— scale or broaden the curriculum"
        return "GO", f"stable at {cur} ({state['plateau']}/{cfg['plateau_after']})"
    # regression
    state["strikes"] = state.get("strikes", 0) + 1
    state["plateau"] = 0
    if state["strikes"] >= cfg["allow_strikes"]:
        return "HALT", f"regressed to {cur} ({state['strikes']} strikes) " \
                       f"— stop, don't trust"
    return "SKIP", f"regressed to {cur} (strike " \
                   f"{state['strikes']}/{cfg['allow_strikes']})"


def _update_state(state, action, reason):
    """Persist the decision; lock the loop on HALT/PLATEAU."""
    state["last_decision"] = action
    state["last_ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    state["halt_reason"] = None
    if action in ("HALT", "PLATEAU"):
        state["enabled"] = False
        state["halt_reason"] = reason


# ----------------------------------------------------------------- retrain
def run_retrain(cfg):
    """The expensive, gated action: fine-tune on the merged corpus."""
    rc = cfg["retrain"]
    cmd = [sys.executable, "-m", "brain", "pipeline", rc["stage"],
           "--config", rc["config"]]
    audit(cfg, {"action": "retrain:start", "detail": " ".join(cmd)})
    print(f"loop: retrain -> {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd)
    ok = proc.returncode == 0
    audit(cfg, {"action": "retrain:end",
                "detail": f"rc={proc.returncode} in {time.time()-t0:.0f}s",
                "ok": ok})
    return ok


# ------------------------------------------------------------------- cycle
def run_cycle(cfg, auto=False, do_retrain=True):
    state = load_state(cfg)
    ok, reason = check_gate(cfg, state)
    if not ok:
        print(f"loop: GATE CLOSED — {reason}")
        audit(cfg, {"action": "blocked", "detail": reason})
        return 1

    # ---- measure + harvest (verified only — always safe)
    cur = load_curriculum(cfg["model"]["curriculum"])
    args = argparse.Namespace(ckpt=cfg["model"]["ckpt"],
                              memory=cfg["model"]["memory"],
                              limit=None, temp=0.7, dry_run=False,
                              curriculum=cfg["model"]["curriculum"])
    selflearn_step(args, cur)

    # ---- external knowledge: live news -> verified -> experience buffer
    # (additive and verified-gated; never fails the cycle on network errors)
    news_cfg = cfg.get("news") or {}
    if news_cfg.get("enabled", False):
        try:
            from brain.train.news import harvest as news_harvest
            news_harvest(news_cfg.get("config", "configs/news.json"),
                         news_cfg.get("max_harvest"))
        except Exception as exc:
            print(f"loop: news source unavailable — {exc}")

    # ---- decide against the previous real run
    hist = read_history()
    real = [e for e in hist if not e.get("dry")]
    cur_run = real[-1] if real else None
    prev_run = real[-2] if len(real) >= 2 else None
    action, reason = decide(cfg, state, cur_run, prev_run)

    # ---- act: only GO retrains (SKIP waits, HALT/PLATEAU lock the loop)
    if action == "GO" and do_retrain:
        r_ok = run_retrain(cfg)
        if not r_ok:
            audit(cfg, {"action": "retrain:FAILED", "detail": "see pipeline"})
            return 2
        state["cycles_done"] += 1
    _update_state(state, action, reason)
    save_state(cfg, state)

    print(f"loop: DECISION={action} — {reason}")
    audit(cfg, {"action": f"decide:{action}", "detail": reason})
    return 0 if action != "HALT" else 3


def cmd_measure(cfg):
    state = load_state(cfg)
    ok, reason = check_gate(cfg, state)
    if not ok:
        print(f"loop: GATE CLOSED — {reason}")
        return 1
    cur = load_curriculum(cfg["model"]["curriculum"])
    args = argparse.Namespace(ckpt=cfg["model"]["ckpt"],
                              memory=cfg["model"]["memory"],
                              limit=None, temp=0.7, dry_run=True,
                              curriculum=cfg["model"]["curriculum"])
    selflearn_step(args, cur)
    return 0


# ------------------------------------------------------------------ CLI
def cmd_status(cfg):
    state = load_state(cfg)
    print(f"enabled        : {state['enabled']}")
    print(f"cycles done    : {state['cycles_done']}/{cfg['max_cycles']}")
    print(f"strikes        : {state['strikes']}/{cfg['allow_strikes']}")
    print(f"last decision  : {state['last_decision']} @ {state['last_ts']}")
    if state.get("halt_reason"):
        print(f"halt reason    : {state['halt_reason']}")
    gate_ok, reason = check_gate(cfg, state)
    print(f"gate           : {'OPEN' if gate_ok else 'CLOSED — ' + reason}")


def cmd_halt(cfg, reason="manual halt"):
    state = load_state(cfg)
    state["enabled"] = False
    state["halt_reason"] = reason
    save_state(cfg, state)
    audit(cfg, {"action": "halt", "detail": reason})
    print(f"loop: HALTED ({reason}) — run 'loop resume' to allow it again")


def cmd_resume(cfg):
    state = load_state(cfg)
    state["enabled"] = True
    state["halt_reason"] = None
    save_state(cfg, state)
    audit(cfg, {"action": "resume"})
    print("loop: resumed")


def cmd_history(cfg):
    if not os.path.exists(cfg["log_file"]):
        print("no loop log yet")
        return
    log = json.load(open(cfg["log_file"], encoding="utf-8"))
    for e in log[-30:]:
        print(f"{e.get('ts', '')[:19]}  {e.get('action', ''):<16} {e.get('detail', '')}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brain loop")
    ap.add_argument("cmd", nargs="?", default="status",
                    choices=["run", "measure", "status", "halt", "resume",
                             "history"])
    ap.add_argument("--config", default="configs/loop.json")
    ap.add_argument("--auto", type=int, default=1,
                    help="run up to N gated cycles")
    ap.add_argument("--no-retrain", action="store_true",
                    help="measure+decide but never retrain")
    ap.add_argument("--reason", default="manual halt",
                    help="why the loop was halted (recorded in the log)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.cmd == "status":
        return cmd_status(cfg)
    if args.cmd == "halt":
        return cmd_halt(cfg, args.reason)
    if args.cmd == "resume":
        return cmd_resume(cfg)
    if args.cmd == "history":
        return cmd_history(cfg)
    if args.cmd == "measure":
        return cmd_measure(cfg)
    # run (possibly --auto cycles)
    for _ in range(max(1, args.auto)):
        code = run_cycle(cfg, do_retrain=not args.no_retrain)
        print()
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())