"""train_memory.py — build, feed and query the Memory Brain.

The memory brain is a SEPARATE brain from the conversational one: a store of
facts plus a small GPT that is pretrained on a corpus and keeps training
continuously on everything it learns. The main brain consults it (chat_gpt
--memory) when its own reply is low-confidence.

  python -m brain memory build <corpus.txt> --out data/memory.pt
      # pretrain the small model on the corpus AND index its lines as facts

  python -m brain memory learn data/memory.pt "Paris is the capital of France."
      # store the fact + a few gradient steps (continuous training)

  python -m brain memory recall data/memory.pt "what is the capital of France?"
      # ask the memory brain

  python -m brain memory train data/memory.pt --epochs 1
      # continuous refresh over ALL stored memory

  python -m brain memory dump data/memory.pt data/memory_facts.txt
      # export every stored fact -> re-train the MAIN brain on it
      # (this is the "source of learning" loop)

Controller layer: orchestrates the small model's training + fact index.
"""

import argparse
import os
import sys

import torch

from brain.model.memory_brain import MemoryBrain
from brain.model.tokenizer_bpe import BPETokenizer


def load_memory(path):
    return MemoryBrain.load(path)


def index_corpus(memory, text, limit=20000, min_len=3):
    """Split `text` into lines and store each as a fact (no gradient steps —
    the pretrain just ran). Returns the number of facts stored."""
    seen = set()
    n = 0
    for raw in text.splitlines():
        line = raw.strip()
        if len(line) < min_len or line in seen:
            continue
        seen.add(line)
        memory.learn(line, steps=0)      # store + embed only
        n += 1
        if limit and n >= limit:
            break
    return n


def _cmd_build(args):
    # The pretrain IS train_gpt with small-model defaults: reuse it wholesale
    # instead of re-implementing AdamW/cosine-LR/checkpoint logic.
    from brain.train.train_gpt import main as gpt_main

    tok_path = args.tok or (os.path.splitext(args.out)[0] + "_tok.json")
    gpt_argv = [args.corpus, "--out", args.out, "--tok", tok_path,
                "--vocab-size", str(args.vocab_size),
                "--n-layer", str(args.n_layer), "--n-head", str(args.n_head),
                "--n-embd", str(args.n_embd), "--block-size", str(args.block_size),
                "--batch-size", str(args.batch_size),
                "--max-iters", str(args.max_iters),
                "--lr", str(args.lr), "--seed", str(args.seed)]
    gpt_main(gpt_argv)

    # wrap the trained GPT into a memory brain and index the corpus
    ck = torch.load(args.out, map_location="cpu", weights_only=False)
    memory = MemoryBrain.new(
        BPETokenizer().load(ck["tokenizer"]),
        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
        block_size=args.block_size)
    memory.model.load_state_dict(ck["model"])
    memory.model.eval()
    memory.stats["pretrain_val_loss"] = ck.get("val_loss")

    text = open(args.corpus, encoding="utf-8").read()
    n = index_corpus(memory, text, limit=args.index_limit, min_len=args.min_len)
    memory.save(args.out)
    print(f"indexed {n} facts ({'-' if not args.index_limit else args.index_limit} "
          f"cap) -> {args.out}")
    print(f"memory brain: {memory.model.num_params():,} params, "
          f"{len(memory)} facts, pretrain val loss "
          f"{memory.stats['pretrain_val_loss']:.4f}")
    print(f"tokenizer used: {tok_path}")
    return 0


def _cmd_learn(args):
    memory = load_memory(args.memory)
    texts = []
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            texts = [ln.strip() for ln in f if ln.strip()]
        print(f"learning {len(texts)} lines from {args.file} ...")
    elif args.text:
        texts = [args.text]
    if not texts:
        print("give a fact as the <text> argument or --file <f>.",
              file=sys.stderr)
        return 2
    for i, t in enumerate(texts):
        loss = memory.learn(t, steps=args.steps, lr=args.lr)
        if args.verbose or i < 3:
            print(f"  [{i}] loss={loss if loss is None else round(loss, 4)}  {t[:60]!r}")
    memory.save(args.out or args.memory)
    print(f"saved {args.out or args.memory}  — {len(memory)} facts, "
          f"{memory.stats['learn_steps']} online steps so far")
    return 0


def _cmd_recall(args):
    memory = load_memory(args.memory)
    print(f"memory {len(memory)} facts, {memory.model.num_params():,} params, "
          f"{memory.stats['learn_steps']} online steps")
    hits = memory.recall(args.query, k=args.k)
    if not hits:
        print("(empty memory)")
        return 0
    for text, score in hits:
        print(f"[{score:.3f}] {text}")
    return 0


def _cmd_train(args):
    memory = load_memory(args.memory)
    before = memory.stats["learn_steps"]
    losses = memory.train_more(epochs=args.epochs, lr=args.lr)
    if not losses:
        print("nothing to train on (no facts stored yet).", file=sys.stderr)
        return 2
    memory.save(args.out or args.memory)
    print(f"trained {len(losses)} steps (loss {losses[0]:.4f} -> "
          f"{losses[-1]:.4f}); saved {args.out or args.memory}")
    return 0


def _cmd_dump(args):
    memory = load_memory(args.memory)
    with open(args.out, "w", encoding="utf-8") as f:
        for e in memory.entries:
            f.write(e["text"] + "\n")
    print(f"dumped {len(memory)} facts -> {args.out}")
    return 0


def _cmd_info(args):
    memory = load_memory(args.memory)
    print(f"memory brain: {len(memory)} facts | "
          f"{memory.model.num_params():,} params | "
          f"{memory.stats['learn_steps']} online steps | "
          f"pretrain val loss {memory.stats.get('pretrain_val_loss'):.4f}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="brain memory",
                                description="The memory brain: facts + a small "
                                            "continuously-trained model.")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="pretrain small model + index corpus lines")
    b.add_argument("corpus")
    b.add_argument("--out", default="data/memory.pt")
    b.add_argument("--tok", default="", help="reuse an existing tokenizer file "
                                             "(must exist); else trained on the corpus")
    b.add_argument("--vocab-size", type=int, default=2048)
    b.add_argument("--n-layer", type=int, default=2)
    b.add_argument("--n-head", type=int, default=4)
    b.add_argument("--n-embd", type=int, default=128)
    b.add_argument("--block-size", type=int, default=256)
    b.add_argument("--batch-size", type=int, default=8)
    b.add_argument("--max-iters", type=int, default=1000)
    b.add_argument("--lr", type=float, default=3e-4)
    b.add_argument("--seed", type=int, default=1337)
    b.add_argument("--index-limit", type=int, default=20000, help="0 = all lines")
    b.add_argument("--min-len", type=int, default=3)
    b.set_defaults(fn=_cmd_build)

    l_ = sub.add_parser("learn", help="store facts + keep training (continuous)")
    l_.add_argument("memory")
    l_.add_argument("text", nargs="?", help="one fact; or use --file for many")
    l_.add_argument("--file", default="", help="text file of facts, one per line")
    l_.add_argument("--steps", type=int, default=5, help="online gradient steps per fact")
    l_.add_argument("--lr", type=float, default=1e-3)
    l_.add_argument("--out", default="", help="save to another path (default: same file)")
    l_.add_argument("--verbose", action="store_true")
    l_.set_defaults(fn=_cmd_learn)

    r = sub.add_parser("recall", help="ask the memory brain")
    r.add_argument("memory")
    r.add_argument("query")
    r.add_argument("-k", type=int, default=3)
    r.set_defaults(fn=_cmd_recall)

    t = sub.add_parser("train", help="continuous refresh over ALL stored memory")
    t.add_argument("memory")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--out", default="")
    t.set_defaults(fn=_cmd_train)

    d = sub.add_parser("dump", help="export all facts for re-training the main brain")
    d.add_argument("memory")
    d.add_argument("out")
    d.set_defaults(fn=_cmd_dump)

    i = sub.add_parser("info", help="facts, params, online steps")
    i.add_argument("memory")
    i.set_defaults(fn=_cmd_info)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())