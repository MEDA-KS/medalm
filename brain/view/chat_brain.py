"""chat_brain.py — talk to a trained LanguageBrain from your terminal.

Run:  python chat_brain.py [data/brain_wiki.npz]

Type any text: the brain shows its top-5 guesses for the next character.
Commands:
  g: <seed>   generate a continuation from the seed
  temp <0..1> set sampling temperature (default 0.7)
  q           quit
"""

import sys

from brain.model.brain_transformer import load_brain

DEFAULT = "data/brain_wiki.npz"


def chat(brain):
    """Interactive prompt against a loaded brain. Importable for reuse."""
    print(f"window {brain.window}, vocab {len(brain.vocab)} chars")
    print("Type text: shows the top-5 next characters. Commands: g: <seed> | temp <n> | q")
    temp = 0.7
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("q", "quit", "exit"):
            break
        if line.startswith("g:") or line.startswith("g "):
            seed = line[2:].strip()
            print("brain>", brain.generate(seed, 120, temperature=temp))
            continue
        if line.startswith("temp"):
            try:
                temp = float(line.split()[1])
                print(f"temperature = {temp}")
            except (IndexError, ValueError):
                print("usage: temp <number>")
            continue
        probs = brain.predict_next(line)
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:5]
        shown = " ".join(f"{ch!r}:{p*100:.0f}%" for ch, p in top)
        print(f"brain> next char: {shown}")


def main(path):
    brain = load_brain(path)
    print(f"Loaded {path}  —  ", end="")
    chat(brain)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
