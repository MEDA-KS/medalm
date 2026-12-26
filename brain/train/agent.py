"""agent.py — the Brain agent: give it a command, it trains and talks.

An interactive shell. Type a command — or just talk to the loaded brain.

Commands:
  train <source> [--name N] [--window N] [--hidden N] [--epochs N] [--val F]
                        collect + train a brain from any source:
                        file, folder, URL, wiki:Title, gutenberg:ID, or -
  load <name>           load a saved brain (data/brain_<name>.npz)
  chat                  deep chat with the loaded brain (g: <seed>, temp <n>)
  ask <text>            top-5 next-character guesses
  gen <seed>            generate a continuation (~120 chars)
  temp <0..1>           sampling temperature for gen (default 0.7)
  status                what brain is loaded, its corpus, its losses
  sources               the source types accepted
  help | ?              this list
  quit | q              exit

Plain text with a brain loaded is an 'ask'.
"""

import argparse
import glob
import os
import shlex
import sys

from brain.model.brain_transformer import load_brain
from brain.train.train_agent import train_from_source

HELP = """Commands:
  train <source> [--name N] [--window N] [--hidden N] [--epochs N]
  load <name> | chat | ask <text> | gen <seed> | temp <0..1>
  status | sources | help | quit
Plain text with a brain loaded = ask."""

SOURCES = """Sources for train:
  path/to/file.txt        a local text file (.txt, .md)
  path/to/folder/         every .txt/.md inside, recursively
  https://example.com/    a web page (HTML stripped)
  wiki:Title,Title2       Wikipedia article(s)
  gutenberg:1342          a Project Gutenberg book by id
  -                       text pasted on stdin"""


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------

def resolve_npz(name):
    if name.endswith(".npz"):
        return name if os.path.exists(name) else f"data/{name}"
    return f"data/brain_{name}.npz"


def cmd_train(shell, tokens):
    parser = argparse.ArgumentParser(prog="train", add_help=False)
    parser.add_argument("source")
    parser.add_argument("--name")
    parser.add_argument("--window", type=int, default=24)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--val", type=float, default=0.05)
    parser.add_argument("--max-chars", type=int, default=2_000_000)
    try:
        args = parser.parse_args(tokens)
    except SystemExit:
        return
    result = train_from_source(
        args.source, name=args.name, window=args.window, hidden=args.hidden,
        epochs=args.epochs, val=args.val, max_chars=args.max_chars)
    shell.update(brain=result["brain"], name=result["name"], npz=result["npz"],
                 losses=result["losses"], corpus_len=result["corpus_len"])
    print(f"\nLoaded {result['npz']} — you can chat, ask, or gen now.")


def cmd_load(shell, tokens):
    if not tokens:
        print("usage: load <name>   (saved brains: "
              + ", ".join(saved_brains()) + ")")
        return
    path = resolve_npz(tokens[0])
    try:
        brain = load_brain(path)
    except Exception as e:
        print(f"could not load {path}: {e}")
        return
    shell.update(brain=brain, name=os.path.basename(path),
                 npz=path, losses=None, corpus_len=None)
    print(f"Loaded {path} — window {brain.window}, "
          f"vocab {len(brain.vocab)} chars. Ask it something.")


def cmd_ask(shell, text):
    brain = shell.get("brain")
    if brain is None:
        print("no brain loaded — train <source> or load <name> first")
        return
    top = sorted(brain.predict_next(text).items(), key=lambda kv: -kv[1])[:5]
    print("brain> " + " ".join(f"{c!r}:{p*100:.0f}%" for c, p in top))


def cmd_gen(shell, seed):
    brain = shell.get("brain")
    if brain is None:
        print("no brain loaded — train <source> or load <name> first")
        return
    print("brain> " + brain.generate(seed, shell.get("length", 120),
                                     temperature=shell.get("temp", 0.7)))


def cmd_status(shell):
    brain = shell.get("brain")
    if brain is not None:
        print(f"brain: {shell['npz']}")
        print(f"  window {brain.window}, vocab {len(brain.vocab)} chars, "
              f"corpus {shell.get('corpus_len') or '?'} chars")
        if shell.get("losses") and brain.val_losses:
            losses = shell["losses"]
            print(f"  last epoch: train {losses[-1]:.4f} | "
                  f"val {brain.val_losses[-1]:.4f}")
        print(f"  temperature {shell.get('temp', 0.7)}")
    else:
        print("no brain loaded")
    brains = saved_brains()
    if brains:
        print("saved brains: " + ", ".join(brains))
    else:
        print("no saved brains in data/ yet")


def saved_brains():
    return [os.path.basename(p) for p in
            sorted(glob.glob("data/brain_*.npz"))]


def prompt(shell):
    if shell.get("brain") is not None:
        return f"agent[{shell.get('name', '?')}]> "
    return "agent> "


# ----------------------------------------------------------------------
# The loop
# ----------------------------------------------------------------------

def main():
    print("Brain agent — train it on anything, then talk to it.")
    print("help for commands; q to quit.\n")
    shell = {"brain": None, "name": None, "npz": None, "losses": None,
             "corpus_len": None, "temp": 0.7, "length": 120}
    while True:
        try:
            line = input(prompt(shell)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        try:
            tokens = shlex.split(line)
        except ValueError as e:
            print(f"parse error: {e}")
            continue
        cmd, rest = tokens[0].lower(), tokens[1:]

        if cmd in ("q", "quit", "exit"):
            break
        if cmd in ("help", "?"):
            print(HELP)
        elif cmd == "train":
            cmd_train(shell, rest)
        elif cmd == "load":
            cmd_load(shell, rest)
        elif cmd == "chat":
            if shell.get("brain") is None:
                print("no brain loaded — train <source> or load <name> first")
            else:
                print(f"--- deep chat with {shell['npz']} "
                      f"(g: <seed>, temp <n>, q to return) ---")
                from brain.view.chat_brain import chat
                chat(shell["brain"])
        elif cmd == "ask":
            cmd_ask(shell, " ".join(rest))
        elif cmd == "gen":
            cmd_gen(shell, " ".join(rest) or "the ")
        elif cmd == "temp":
            try:
                shell["temp"] = float(rest[0])
                print(f"temperature = {shell['temp']}")
            except (IndexError, ValueError):
                print("usage: temp <number>")
        elif cmd == "status":
            cmd_status(shell)
        elif cmd == "sources":
            print(SOURCES)
        else:
            # Not a known command -> it is a question to the brain.
            cmd_ask(shell, line)


if __name__ == "__main__":
    main()
