"""selflearn.py — the self-learning loop: generate -> VERIFY -> harvest.

The loop that makes the brain learn from its own output, safely:

  1. RUN     : the checkpoint answers probes (a curriculum) in the same
               "Q: ...\\nA: ..." format it is fine-tuned on.
  2. VERIFY  : an answer is kept ONLY when an oracle outside the model says
               it is right — this is the whole design, because a model that
               trains on its own UNVERIFIED output collapses.
                 * fact probes: the answer must match the trusted memory
                   brain (Wikipedia-derived facts), either because the model
                   produced it itself, or because memory supplies the fact
                   as the answer to learn;
                 * code probes: the generated code is EXECUTED against
                   assert-tests (deterministic ground truth: either it runs
                   and passes, or it does not).
  3. HARVEST : passing Q/A pairs are appended to data/experience.txt — the
               growing experience buffer the pipeline's fine-tune merges in
               (see pipeline.py: "experience" key), so the model re-learns
               its own verified answers on the next retrain.
  4. MEASURE : every run appends pass-rates to selflearn_history.json —
               the eval instrument that gates the loop. Scores must go UP
               across runs; if they plateau or drop, the loop is feeding
               garbage and should be stopped, not trusted.

No weak signal, no hallucination feedback: an unverified answer is never
retrained on.

Usage:
  python -m brain selflearn step [--ckpt F] [--memory F]     # default run
  python -m brain selflearn step --dry-run                   # measure only
  python -m brain selflearn probe --kind fact --idx 0        # debug one probe
  python -m brain selflearn history                          # the eval table
  python -m brain selflearn selftest                         # verifier sanity
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import torch

from brain.view.chat_gpt import load_checkpoint

CURRICULUM_PATH = "data/selflearn_curriculum.json"
EXPERIENCE_PATH = "data/experience.txt"
HISTORY_PATH = "data/selflearn_history.json"
BLOCK_CAP = 2000            # max Q/A blocks kept in the experience buffer
MEM_SCORE = 0.30            # min memory-recall score to count as a fact hit
FACT_TOKENS = 90
CODE_TOKENS = 140

DEFAULT_CURRICULUM = {
    "fact": [
        {"q": "What is the capital of France?", "keywords": ["paris"]},
        {"q": "What is the capital of Germany?", "keywords": ["berlin"]},
        {"q": "Who was Clint Eastwood?", "keywords": ["actor", "filmmaker"]},
        {"q": "What was Clint Eastwood nicknamed at birth?",
         "keywords": ["samson"]},
        {"q": "Where was Clint Eastwood mayor?",
         "keywords": ["carmel-by-the-sea"]},
        {"q": "What year was Clint Eastwood born?", "keywords": ["1930"]},
        {"q": "What is the name of Clint Eastwood's production company?",
         "keywords": ["malpaso"]},
        {"q": "Which 2009 film about rugby did Clint Eastwood direct?",
         "keywords": ["invictus"]},
    ],
    "code": [
        {"q": "Write a Python function named solve that returns the sum of "
              "a list of numbers.",
         "tests": ["assert solve([1, 2, 3]) == 6",
                   "assert solve([]) == 0",
                   "assert solve([-1, 5, -2]) == 2"]},
        {"q": "Write a Python function named solve that returns the largest "
              "number in a list.",
         "tests": ["assert solve([3, 1, 4, 2]) == 4",
                   "assert solve([-1, -5]) == -1"]},
        {"q": "Write a Python function named solve that returns True if a "
              "number is even and False otherwise.",
         "tests": ["assert solve(4) is True",
                   "assert solve(7) is False"]},
        {"q": "Write a Python function named solve that returns a list with "
              "the elements reversed.",
         "tests": ["assert solve([1, 2, 3]) == [3, 2, 1]",
                   "assert solve([]) == []"]},
        {"q": "Write a Python function named solve that returns the length "
              "of a string.",
         "tests": ["assert solve('hello') == 5",
                   "assert solve('') == 0"]},
        {"q": "Write a Python function named solve that returns how many "
              "times the letter a appears in a string.",
         "tests": ["assert solve('banana') == 3",
                   "assert solve('xyz') == 0"]},
    ],
}


# ------------------------------------------------------------------ data
def load_curriculum(path=None):
    path = path or CURRICULUM_PATH
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(DEFAULT_CURRICULUM, open(path, "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"selflearn: wrote starter curriculum -> {path}")
    return DEFAULT_CURRICULUM


def load_memory(path):
    from brain.model.memory_brain import MemoryBrain
    return MemoryBrain.load(path)


# ------------------------------------------------------------ generation
def generate(tok, model, prompt, max_new, temp):
    """One answer in the assistant format (same seed as the chat server)."""
    seed = tok.encode(f"Q: {prompt}\nA:")
    ids = model.generate(seed, max_new, temperature=temp, top_k=None)
    return tok.decode(ids[len(seed):]).strip()


def cut_answer(ans, keep_blank=False):
    """Stop the answer at the next question (or blank line for prose)."""
    ans = ans.split("\nQ:")[0]
    if not keep_blank:
        ans = ans.split("\n\n")[0]
    return ans.strip()


# -------------------------------------------------------------- verify
def check_fact(answer, probe, memory=None):
    """Oracle for facts: the answer must contain an expected keyword, or the
    trusted memory brain must supply a matching fact (that fact then becomes
    the answer to harvest — the KB teaches the weights)."""
    text = answer.lower()
    kws = [str(k).lower() for k in probe.get("keywords", [])]
    model_ok = any(k in text for k in kws)
    mem_fact = None
    if memory is not None and len(memory) > 0:
        for hit_text, score in memory.recall(probe["q"], k=3):
            if score >= MEM_SCORE and any(k in hit_text.lower() for k in kws):
                mem_fact = hit_text
                break
    ok = model_ok or mem_fact is not None
    return ok, {"model": model_ok, "memory": mem_fact}


def extract_code(answer):
    a = re.sub(r"^A:\s*", "", answer.strip())
    m = re.search(r"```(?:python)?\s*(.*?)```", a, re.S)
    if m:
        return m.group(1).strip()
    i = a.find("def ")
    return a[i:].strip() if i != -1 else a


def check_code(answer, tests, timeout=10):
    """Oracle for code: execute the generated solution against assert-tests.
    Deterministic — the strongest verifier in the loop."""
    code = extract_code(answer)
    if not code or "def solve" not in code:
        return False, "no 'def solve' found"
    src = code + "\n\n" + "\n".join(tests) + "\n"
    f = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                    encoding="utf-8")
    try:
        f.write(src)
        f.close()
        # -I = isolated mode: ignores PYTHON* env and user site-packages
        r = subprocess.run([sys.executable, "-I", f.name],
                           capture_output=True, text=True, timeout=timeout,
                           cwd=tempfile.gettempdir())
        if r.returncode == 0:
            return True, ""
        lines = (r.stderr or r.stdout or "").strip().splitlines()
        return False, (lines[-1][:150] if lines else "failed")
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        f.close()
        try:
            os.unlink(f.name)
        except OSError:
            pass


# ------------------------------------------------------------- harvest
def _read_blocks(path):
    if not os.path.exists(path):
        return []
    text = open(path, encoding="utf-8").read()
    # lookahead split: keeps the "Q: " delimiter attached to each block, so
    # blocks read back equal the blocks written (lossless rewrite, exact
    # sha1 dedupe). A plain split would strip the prefix and corrupt the
    # buffer on every append after the first.
    return [b for b in re.split(r"(?m)(?=^Q: )", text)
            if b.strip() and b.strip() != "\n"]


def append_experience(blocks, path=EXPERIENCE_PATH, cap=BLOCK_CAP):
    existing = _read_blocks(path)
    seen = {hashlib.sha1(b.encode("utf-8")).hexdigest() for b in existing}
    new = []
    for blk in blocks:
        h = hashlib.sha1(blk.encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            new.append(blk)
    all_blocks = (existing + new)[-cap:]
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(all_blocks))
    return len(new)


# -------------------------------------------------------------- measure
def append_history(entry):
    hist = []
    if os.path.exists(HISTORY_PATH):
        try:
            hist = json.load(open(HISTORY_PATH, encoding="utf-8"))
        except Exception:
            hist = []
    hist.append(entry)
    json.dump(hist[-200:], open(HISTORY_PATH, "w", encoding="utf-8"),
              indent=1)


def print_history(limit=20):
    if not os.path.exists(HISTORY_PATH):
        print("no selflearn history yet — run 'python -m brain selflearn step'")
        return
    hist = json.load(open(HISTORY_PATH, encoding="utf-8"))
    print(f"{'run':<20} {'ckpt':<24} {'fact':>8} {'code':>8} {'+exp':>5}")
    for e in hist[-limit:]:
        f = e.get("fact") or {}
        c = e.get("code") or {}
        fs = f"{f.get('pass', 0)}/{f.get('n', 0)}" if f.get("n") else "-"
        cs = f"{c.get('pass', 0)}/{c.get('n', 0)}" if c.get("n") else "-"
        print(f"{e.get('ts', '')[:19]:<20} {e.get('ckpt', '')[-23:]:<24} "
              f"{fs:>8} {cs:>8} {e.get('appended', 0):>5}")


# ----------------------------------------------------------------- step
def _answer(tok, model, prompt, max_new, temp, keep_blank=False):
    ans = generate(tok, model, prompt, max_new, temp)
    return cut_answer(ans, keep_blank=keep_blank)


def step(args, cur):
    model, tok, ckpt = load_checkpoint(args.ckpt)
    memory = load_memory(args.memory) if args.memory else None
    if memory is not None:
        print(f"memory brain: {len(memory)} facts")
    facts = list(cur.get("fact", []))
    codes = list(cur.get("code", []))
    if args.limit:
        facts, codes = facts[:args.limit], codes[:args.limit]

    entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
             "ckpt": args.ckpt, "dry": args.dry_run,
             "fact": {"n": 0, "pass": 0, "model": 0, "memory": 0},
             "code": {"n": 0, "pass": 0}, "appended": 0}
    blocks = []

    if facts:
        print(f"\n-- fact probes ({len(facts)}) — oracle: keyword match "
              f"or memory brain ({MEM_SCORE}+ recall)")
        for p in facts:
            q = p["q"]
            ans = _answer(tok, model, q, FACT_TOKENS, float(args.temp))
            ok, how = check_fact(ans, p, memory)
            entry["fact"]["n"] += 1
            if ok:
                entry["fact"]["pass"] += 1
                learn = ans if how["model"] else how["memory"]
                src = "model" if how["model"] else "memory"
                if how["memory"]:
                    entry["fact"]["memory"] += 1
                if how["model"]:
                    entry["fact"]["model"] += 1
                blocks.append(f"Q: {q}\nA: {learn}\n\n")
                print(f"  PASS({src:>6}) {q[:60]} -> {learn[:70]!r}")
            else:
                print(f"  FAIL        {q[:60]} -> {ans[:60]!r}")

    if codes:
        print(f"\n-- code probes ({len(codes)}) — oracle: executed asserts")
        for p in codes:
            q, tests = p["q"], p["tests"]
            ans = _answer(tok, model, q, CODE_TOKENS, float(args.temp),
                          keep_blank=True)
            ok, why = check_code(ans, tests)
            entry["code"]["n"] += 1
            if ok:
                entry["code"]["pass"] += 1
                blocks.append(f"Q: {q}\nA: {ans}\n\n")
                code_line = (ans.replace("\n", " ")[:60] or "<empty>")
                print(f"  PASS {q[:52]} -> {code_line}…")
            else:
                print(f"  FAIL {q[:52]} -> {why}")

    if args.dry_run or not blocks:
        nmode = "dry-run (nothing harvested)" if args.dry_run \
            else "no verified answers to harvest"
        print(f"\n{nmode}")
    else:
        entry["appended"] = append_experience(blocks)
        print(f"\nharvested {entry['appended']} verified Q/A pairs -> "
              f"{EXPERIENCE_PATH}")
    append_history(entry)
    print(f"\n=== run: fact {entry['fact']['pass']}/{entry['fact']['n']}, "
          f"code {entry['code']['pass']}/{entry['code']['n']} ===")
    return 0


def probe(args, cur):
    model, tok, ckpt = load_checkpoint(args.ckpt)
    memory = load_memory(args.memory) if args.memory else None
    pool = cur.get(args.kind, [])
    if not pool:
        print(f"no '{args.kind}' probes in the curriculum")
        return 2
    p = pool[args.idx]
    q = p["q"]
    max_new = FACT_TOKENS if args.kind == "fact" else CODE_TOKENS
    keep_blank = args.kind == "code"
    print(f"[{args.kind} #{args.idx}] Q: {q}")
    t0 = time.time()
    ans = _answer(tok, model, q, max_new, float(args.temp),
                  keep_blank=keep_blank)
    print(f"[{time.time()-t0:.0f}s] A: {ans}")
    if args.kind == "fact":
        ok, how = check_fact(ans, p, memory)
        print(f"verdict: {'PASS' if ok else 'FAIL'} (model={how['model']}, "
              f"memory={how['memory'] is not None})")
        if how["memory"]:
            print(f"memory fact: {how['memory']}")
    else:
        ok, why = check_code(ans, p["tests"])
        print(f"verdict: {'PASS' if ok else 'FAIL'} — {why}")
    return 0


def selftest():
    """Verify the verifiers on canned answers — no model, fast. The loop is
    only as honest as its oracles, so this must pass."""
    fails = []

    good = ("def solve(xs):\n    return sum(xs)")
    ok, _ = check_code("```python\n" + good + "\n```",
                       ["assert solve([1, 2, 3]) == 6", "assert solve([]) == 0"])
    if not ok:
        fails.append("code verifier rejected a correct fenced answer")

    ok, _ = check_code("def solve(xs):\n    return 999",
                       ["assert solve([1, 2, 3]) == 6"])
    if ok:
        fails.append("code verifier accepted a wrong implementation")

    ok, _ = check_code("print('hello')",
                       ["assert solve([1, 2, 3]) == 6"])
    if ok:
        fails.append("code verifier accepted code with no solve()")

    ok, how = check_fact("Paris is the capital of France", 
                         {"keywords": ["paris"]}, None)
    if not ok:
        fails.append("fact verifier rejected a keyword match")

    ok, _ = check_fact("London is the capital", 
                       {"keywords": ["paris"]}, None)
    if ok:
        fails.append("fact verifier passed a wrong answer with no oracle")

    if fails:
        print("SELFTEST FAILED:")
        for f in fails:
            print("  -", f)
        return 1
    print("selftest OK — both oracles behave")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="brain selflearn",
        description="The self-learning loop: generate -> verify -> harvest.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(sp):
        sp.add_argument("--ckpt", default="data/gpt_v2_ft.pt",
                        help="checkpoint to probe (default data/gpt_v2_ft.pt)")
        sp.add_argument("--memory", default="data/memory_wiki.pt",
                        help="memory brain oracle (default data/memory_wiki.pt); "
                             "pass --memory '' to disable")
        sp.add_argument("--curriculum", default=None)
        sp.add_argument("--temp", type=float, default=0.6)

    sp = sub.add_parser("step", help="run the loop: verify + harvest + measure")
    model_args(sp)
    sp.add_argument("--dry-run", action="store_true",
                    help="evaluate only — do not append to the experience buffer")
    sp.add_argument("--limit", type=int, default=0,
                    help="only first N fact probes and N code probes")

    sp = sub.add_parser("probe", help="debug a single probe")
    model_args(sp)
    sp.add_argument("--kind", choices=["fact", "code"], required=True)
    sp.add_argument("--idx", type=int, default=0)

    sub.add_parser("history", help="show the eval table")
    sub.add_parser("selftest", help="sanity-check the verifiers")

    args = ap.parse_args(argv)
    if args.cmd == "history":
        print_history()
        return 0
    if args.cmd == "selftest":
        return selftest()
    cur = load_curriculum(args.curriculum)
    if args.cmd == "step":
        return step(args, cur)
    return probe(args, cur)


if __name__ == "__main__":
    sys.exit(main())