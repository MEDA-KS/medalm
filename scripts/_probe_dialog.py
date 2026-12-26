"""_probe_dialog.py — wait for the dialog training checkpoint, then demo it.

Waits up to 40 minutes for data/gpt_dialog.pt (written every ckpt-every iters
by train_gpt.py), then generates short replies to a few opening lines exactly
the way chat_gpt.py would. Writes _probe_out.txt and echoes it.
"""

import os
import sys
import time

OUT = "data/gpt_dialog.pt"
RESULT = "_probe_out.txt"

PROMPTS = [
    "Hello . How are you today ?",
    "Could you help me with something ?",
    "What do you think about the weather today ?",
    "I am feeling a bit tired today .",
]

def main():
    deadline = time.time() + 40 * 60
    while not os.path.exists(OUT):
        time.sleep(10)
        if time.time() > deadline:
            print(f"TIMEOUT: {OUT} never appeared")
            sys.exit(1)
    print(f"checkpoint appeared ({os.path.getsize(OUT):,} bytes)")

    import torch
    from brain.view.chat_gpt import load_checkpoint

    model, tok, ckpt = load_checkpoint(OUT)
    print(f"model {model.num_params():,} params | val loss {ckpt['val_loss']:.3f}")

    lines = []
    for p in PROMPTS:
        seed = tok.encode(p)
        ids = model.generate(seed, 80, temperature=0.8)
        reply = tok.decode(ids[len(seed):])
        lines.append(f"you> {p}\nllm> {reply}\n")
        print(f"you> {p}")
        print(f"llm> {reply}")
        print()
    with open(RESULT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"written -> {RESULT}")

if __name__ == "__main__":
    main()