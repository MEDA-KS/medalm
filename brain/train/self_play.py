"""self_play.py — make two brains talk to each other, harvest the dialogue.

The goal is DATA, not a smarter single brain. Two models take turns
continuing one shared conversation. Every exchange is written out with
role markers (A: / B:) into a text file you can re-train on — this is how
self-play turns weak models into more training data.

Why the shared tokenizer matters: the two checkpoints must use the SAME
BPE tokenizer, otherwise each brain can't read the other's tokens. This
script verifies that and refuses to run if they differ.

Usage:
  python -m brain selfplay data/gpt_a.pt data/gpt_b.pt \
      --turns 6 --tokens 40 --out data/selfplay.txt

  One brain plays both roles (good when you only have one checkpoint):
  python -m brain selfplay data/gpt_v2.pt data/gpt_v2.pt --count 20

Controller layer: orchestrates the two Models; produces training data.
"""

import argparse
import random
import sys

import torch

from brain.model.gpt_model import GPT, GPTConfig
from brain.model.tokenizer_bpe import BPETokenizer


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**{k: v for k, v in ckpt["config"].items()
                       if k in GPTConfig.__dataclass_fields__})
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = BPETokenizer().load(ckpt["tokenizer"])
    return model, tok, ckpt


class Brain:
    """One speaker: a model + the shared tokenizer + a generation policy."""

    def __init__(self, model, tok, name, temp=0.9, topk=40, tokens=40):
        self.model = model
        self.tok = tok
        self.name = name
        self.temp = temp
        self.topk = topk
        self.tokens = tokens

    def speak(self, context_ids):
        """Continue the conversation with one turn. Returns decoded text."""
        ctx = torch.tensor([context_ids], dtype=torch.long)
        out = self.model.generate(
            context_ids, self.tokens,
            temperature=self.temp, top_k=self.topk or None)
        new = out[len(context_ids):]              # only the freshly generated ids
        return self.tok.decode(new)


def make_conversation(brain_a, brain_b, turns, opener, max_context):
    """Run one self-play conversation. Returns (list of [speaker, text])."""
    log = []
    context = []                                  # token ids of the whole convo
    context += brain_a.tok.encode(opener)         # seed prompt

    a, b = brain_a, brain_b
    for t in range(turns):
        speaker = a if t % 2 == 0 else b
        # role marker tells each brain who is about to talk (A: / B:)
        marker = f"{speaker.name}: "
        context += speaker.tok.encode(marker)
        if len(context) > max_context:            # keep within the window
            context = context[-max_context:]
        text = speaker.speak(context)
        text = text.strip()
        if not text:                              # empty turn — stop the convo
            break
        log.append([speaker.name, text])
        context += speaker.tok.encode(text)
        context = context[-max_context:]
    return log


def run(args):
    model_a, tok_a, ckpt_a = load_checkpoint(args.brains[0])
    if len(args.brains) == 1 or args.brains[0] == args.brains[1]:
        model_b, tok_b, ckpt_b = model_a, tok_a, ckpt_a
    else:
        model_b, tok_b, ckpt_b = load_checkpoint(args.brains[1])

    # The whole design hinges on a shared tokenizer.
    ta, tb = (tok_a.max_id, tok_a.merges), (tok_b.max_id, tok_b.merges)
    if ta != tb:
        print("ERROR: the two brains use different BPE tokenizers.", file=sys.stderr)
        print("Self-play needs a SHARED tokenizer so A and B can read each", file=sys.stderr)
        print("other's output. Train both with --tok <same file>.", file=sys.stderr)
        return 2
    tok = tok_a

    max_context = min(model_a.cfg.block_size, model_b.cfg.block_size)

    a = Brain(model_a, tok, "A", args.temp_a, args.topk, args.tokens)
    b = Brain(model_b, tok, "B", args.temp_b, args.topk, args.tokens)

    rng = random.Random(args.seed)
    openers = [o.strip() for o in args.openers if o.strip()]
    if not openers:
        openers = ["Hello."]

    lines = []
    stats = {"turns": 0, "convos": 0}
    for i in range(args.count):
        opener = rng.choice(openers) if len(openers) > 1 else openers[0]
        convo = make_conversation(a, b, args.turns, opener, max_context)
        if not convo:
            continue
        stats["convos"] += 1
        stats["turns"] += len(convo)
        print(f"--- conversation {stats['convos']} "
              f"(seed opener: {opener!r}) ---")
        for speaker, text in convo:
            print(f"{speaker}> {text}")
        if args.out:
            lines.append(f"Q: {opener}")
            for t, (speaker, text) in enumerate(convo):
                # turn 0 is A answering the seed -> "A" (answer); the other
                # speaker's reply becomes the next "Q" (question), and so on.
                tag = "A" if t % 2 == 0 else "Q"
                lines.append(f"{tag}: {text}")
            lines.append("")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nwrote {len(lines)} lines to {args.out}")
        print(f"harvested {stats['turns']} turns across "
              f"{stats['convos']} conversations")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="brain selfplay",
        description="Two brains talk; you keep the dialogue as training data.")
    ap.add_argument("brains", nargs="+",
                    help="one or two checkpoints (.pt). Same file twice = one brain both roles")
    ap.add_argument("--count", type=int, default=10, help="conversations to run")
    ap.add_argument("--turns", type=int, default=6, help="exchanges per conversation")
    ap.add_argument("--tokens", type=int, default=40, help="tokens per reply")
    ap.add_argument("--temp-a", type=float, default=0.9, help="A's temperature")
    ap.add_argument("--temp-b", type=float, default=0.9, help="B's temperature")
    ap.add_argument("--topk", type=int, default=40, help="top-k sampling (0 = off)")
    ap.add_argument("--seed", type=int, default=1234, help="RNG seed (reproducible)")
    ap.add_argument("--openers", nargs="*", default=[],
                    help="seed prompts; one is picked per conversation")
    ap.add_argument("--out", default="", help="where to write the harvested dialogue")
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())