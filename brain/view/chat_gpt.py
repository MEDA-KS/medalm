"""chat_gpt.py — talk to your trained real LLM.

  python -m brain chat data/gpt_v2_try.pt
  python -m brain chat data/gpt_v2_try.pt --memory data/memory_wiki.pt

Type any text: the model continues it with sampled tokens (a real next-token
language model). With --memory, every low-confidence reply consults the
memory brain: what the main model does not know, it asks the memory for.

Commands:
  <text>        continue the text (~120 tokens)
  len <n>       generation length (default 120)
  temp <0..1>   sampling temperature (default 0.8)
  topk <k>      restrict to top-k tokens each step (0 = off)
  mem <query>   ask the memory brain directly (needs --memory)
  q             quit
"""

import argparse
import sys

import torch

from brain.model.gpt_model import GPT, GPTConfig, mean_top1_prob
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


def chat(model, tok, ckpt, memory=None, conf=0.45, mem_sim=0.5, qa=True):
    print(f"model {model.num_params():,} params | window {model.cfg.block_size} "
          f"tokens | vocab {model.cfg.vocab_size} | val loss {ckpt['val_loss']:.3f}")
    if memory is not None:
        print(f"memory brain: {len(memory)} facts | consulted when confidence "
              f"< {conf}")
    print("Type a message and the brain answers. /help lists the commands.")
    length, temp, topk = 120, 0.8, 0
    ctx = []  # (role, text) turns — the running conversation the model sees
    while True:
        try:
            line = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        cmd = line.lower()
        if cmd in ("q", "quit", "exit", "/quit"):
            break
        if cmd in ("new", "reset", "/new"):
            ctx = []
            print("[context reset — the brain forgets this conversation]")
            continue
        if cmd in ("help", "/help", "?"):
            print("Just type a message and the brain answers.\n"
                  "  /len <n>     how many words it generates (default 120)\n"
                  "  /temp <0..1> how creative (0 = strict, 1 = wild; default 0.8)\n"
                  "  /topk <k>    only pick from the k best words each step\n"
                  "  /mem <text>  ask the memory brain directly\n"
                  "  /new         start a fresh conversation\n"
                  "  /quit        leave")
            continue
        if cmd.startswith(("len ", "/len ")):
            length = max(1, int(cmd.split()[1])); print(f"[length = {length}]"); continue
        if cmd.startswith(("temp ", "/temp ")):
            temp = max(0.05, float(cmd.split()[1])); print(f"[temp = {temp}]"); continue
        if cmd.startswith(("topk ", "/topk ")):
            topk = int(cmd.split()[1]); print(f"[topk = {topk}]"); continue
        if memory is not None and cmd.startswith(("mem ", "/mem ")):
            hits = memory.recall(cmd.split(" ", 1)[1], k=3)
            if not hits:
                print("[memory] nothing stored yet.")
            else:
                for text, score in hits:
                    print(f"[memory {score:.3f}] {text}")
            continue

        if qa:
            # Multi-turn assistant mode: prompt the model in the SAME Q:/A:
            # format it is fine-tuned on (alpaca), with the whole session in
            # context, so each answer is a reply, not a raw continuation.
            ctx.append(("Q", line))
            prompt = "".join(f"{r}: {t}\n" for r, t in ctx) + "A: "
            seed = tok.encode(prompt)
            ids = model.generate(seed, length, temperature=temp,
                                 top_k=topk or None)
            ans = tok.decode(ids[len(seed):]).strip()
            ans = ans.split("\nQ:")[0].strip()  # stop if model starts a new turn
            ctx.append(("A", ans))
            # keep the session inside the window: drop oldest turns if needed
            while len(tok.encode("".join(f"{r}: {t}\n" for r, t in ctx))) \
                    > model.cfg.block_size - 128:
                ctx.pop(0); ctx.pop(0)
            print("Brain:", ans)
        else:
            seed = tok.encode(line)
            ids = model.generate(seed, length, temperature=temp,
                                 top_k=topk or None)
            print("Brain:", tok.decode(ids))

        # "when you don't know, ask the memory": only when the reply was
        # LOW-CONFIDENCE (flat distribution over tokens) do we consult it.
        if memory is not None:
            p = mean_top1_prob(model, ids, start=len(seed))
            if p < conf:
                print(f"[confidence {p:.2f} < {conf} -> asking memory]")
                hit = memory.answer(line, threshold=mem_sim)
                if hit:
                    text, score = hit
                    print(f"[memory] {text}   (sim {score:.3f})")
                else:
                    print("[memory] nothing relevant stored — "
                          "this is new to both of us.")


def _pick_checkpoint():
    """Newest trained brain in data/, so you can just run `chat`."""
    import glob
    import os
    pts = sorted(glob.glob("data/*.pt"), key=os.path.getmtime, reverse=True)
    return pts[0] if pts else "data/gpt_model.pt"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="brain chat", description="Talk to a brain.")
    ap.add_argument("checkpoint", nargs="?", default=_pick_checkpoint(),
                    help="the trained brain (.pt); defaults to your newest one")
    ap.add_argument("--memory", default="",
                    help="memory brain to consult on low-confidence replies")
    ap.add_argument("--conf", type=float, default=0.45,
                    help="confidence threshold for consulting memory (0..1)")
    ap.add_argument("--mem-sim", type=float, default=0.5,
                    help="minimum similarity for a memory hit")
    ap.add_argument("--raw", action="store_true",
                    help="old behaviour: continue your line as free text "
                         "instead of a Q:/A: conversation")
    args = ap.parse_args(argv)

    import os
    if not os.path.exists(args.checkpoint):
        print(f"no brain found at {args.checkpoint}.\n"
              "train one first:\n"
              "  python -m brain pipeline run --config configs/pipeline.json\n"
              "or point me at one you have:\n"
              "  python -m brain chat data/<your-file>.pt", file=sys.stderr)
        return 1

    model, tok, ckpt = load_checkpoint(args.checkpoint)
    print(f"Loaded {args.checkpoint}")
    memory = None
    if args.memory:
        from brain.model.memory_brain import MemoryBrain
        memory = MemoryBrain.load(args.memory)
        print(f"Loaded memory brain {args.memory} ({len(memory)} facts)")
    chat(model, tok, ckpt, memory=memory, conf=args.conf, mem_sim=args.mem_sim,
         qa=not args.raw)


if __name__ == "__main__":
    main(sys.argv[1:])