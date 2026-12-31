"""train_gpt.py — train the real GPT-2 model on any text corpus.

  python train_gpt.py data/holmes_clean.txt --out data/gpt_holmes.pt

Builds (or loads) a BPE tokenizer, encodes the corpus, splits off the last 5%
as validation (never trained on), and trains with AdamW, cosine LR + warmup,
weight decay and gradient clipping. Saves a checkpoint you can chat with via
chat_gpt.py.

Same code scales to a GPU later: torch uses CUDA automatically if present.
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from brain.model.gpt_model import GPT, GPTConfig
from brain.model.tokenizer_bpe import BPETokenizer


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a real GPT-2 model (CPU or GPU).")
    p.add_argument("data", help="corpus file (.txt)")
    p.add_argument("--out", default="data/gpt_model.pt")
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--block-size", type=int, default=256)
    # modern upgrades (all default off, so an old command trains the old model)
    p.add_argument("--rope", action="store_true",
                   help="rotary position embeddings instead of a learned table")
    p.add_argument("--n-kv-heads", type=int, default=0,
                   help="grouped-query attention: K/V heads (0 = same as --n-head)")
    p.add_argument("--moe", action="store_true",
                   help="mixture-of-experts MLPs instead of one dense MLP")
    p.add_argument("--n-expert", type=int, default=8,
                   help="number of experts when --moe")
    p.add_argument("--n-expert-used", type=int, default=2,
                   help="top-k experts per token when --moe")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-iters", type=int, default=8000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-iters", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--tok", default="data/gpt_tokenizer.json",
                   help="tokenizer path: reused if it exists, else trained")
    p.add_argument("--save-best", action="store_true", default=True,
                   help="keep the lowest-validation-loss checkpoint instead of "
                        "the final one (default: on; use --no-save-best to turn off)")
    p.add_argument("--no-save-best", dest="save_best", action="store_false")
    p.add_argument("--ckpt-every", type=int, default=500,
                   help="snapshot the model to --out every N iters so a crash or "
                        "interrupt loses little; the final best overwrites it")
    p.add_argument("--resume", metavar="CKPT", default=None,
                   help="resume training from a checkpoint (model + optimizer + "
                        "iteration); use --out from a --ckpt-every snapshot")
    return p.parse_args(argv)


def get_lr(it, cfg):
    """Cosine decay with linear warmup (real-LLM standard schedule)."""
    if it < cfg.warmup_iters:
        return cfg.lr * (it + 1) / cfg.warmup_iters
    progress = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))


def load_tokenizer(cfg):
    if os.path.exists(cfg.tok):
        print(f"loading existing tokenizer {cfg.tok}")
        return BPETokenizer().load(cfg.tok)
    print(f"training BPE tokenizer (vocab {cfg.vocab_size}) on {cfg.data} ...")
    text = open(cfg.data, encoding="utf-8").read()
    # Train on a 2M-char sample: BPE vocab quality converges fast, and the
    # per-merge full-corpus scan is O(merges x corpus) in pure Python.
    sample = text[:2_000_000]
    tok = BPETokenizer().train(sample, cfg.vocab_size)
    tok.save(cfg.tok)
    print(f"saved tokenizer -> {cfg.tok}")
    return tok


def load_data(cfg, tok):
    """Encode the corpus to token ids, caching to <data>.ids.npy so retrains
    (different configs, more layers) skip the slow pure-Python encode."""
    cache = cfg.data + ".ids.npy"
    meta = cfg.data + ".ids.json"
    st = os.stat(cfg.data)
    if os.path.exists(cache) and os.path.exists(meta):
        try:
            m = json.load(open(meta, encoding="utf-8"))
            if (m.get("tok") == cfg.tok and m.get("bytes") == st.st_size
                    and m.get("mtime") == st.st_mtime):
                ids = np.load(cache).tolist()
                print(f"loaded {len(ids):,} cached ids from {cache}")
                n = len(ids)
                split = int(n * (1 - cfg.val_split))
                return ids[:split], ids[split:], n, len(tok.vocab)
        except Exception as e:  # stale/corrupt cache -> rebuild
            print(f"cache unusable ({e}); re-encoding")
    print(f"encoding {cfg.data} ...")
    text = open(cfg.data, encoding="utf-8").read()
    ids = tok.encode(text)
    np.save(cache, np.array(ids, dtype=np.int32))
    with open(meta, "w", encoding="utf-8") as f:
        json.dump({"tok": cfg.tok, "bytes": st.st_size, "mtime": st.st_mtime}, f)
    print(f"cached {len(ids):,} ids -> {cache}")
    n = len(ids)
    split = int(n * (1 - cfg.val_split))
    return ids[:split], ids[split:], n, len(tok.vocab)


def main(argv=None):
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tok = load_tokenizer(args)
    train_ids, val_ids, n_total, vocab = load_data(args, tok)
    print(f"corpus -> {len(train_ids):,} train / "
          f"{len(val_ids):,} val tokens; vocab {vocab}")

    cfg = GPTConfig(vocab_size=vocab, block_size=args.block_size,
                    n_layer=args.n_layer, n_head=args.n_head,
                    n_embd=args.n_embd,
                    rope=args.rope,
                    n_kv_heads=args.n_kv_heads if args.n_kv_heads else args.n_head,
                    moe=args.moe, n_expert=args.n_expert,
                    n_expert_used=args.n_expert_used)
    model = GPT(cfg).to(device)
    print(f"model params: {model.num_params():,}  device: {device}")

    # AdamW with separate weight-decay groups (no decay on biases/norms)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95))

    def make_batch(ids, bsz):
        ix = [random.randint(0, len(ids) - cfg.block_size - 1)
              for _ in range(bsz)]
        x = torch.stack([torch.tensor(ids[i:i + cfg.block_size])
                         for i in ix]).to(device)
        y = torch.stack([torch.tensor(ids[i + 1:i + cfg.block_size + 1])
                         for i in ix]).to(device)
        return x, y

    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = []
        for _ in range(args.eval_iters):
            x, y = make_batch(val_ids, args.batch_size)
            _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    args_dict = vars(args)
    print(f"\niter  loss   val    lr     tok/s   | wall")
    t0 = time.time()

    def save_checkpoint(state, val):
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save({
            "model": state,
            "config": vars(cfg),
            "tokenizer": args.tok,
            "args": args_dict,
            "optimizer": opt.state_dict(),
            "iter": it,
            "val_loss": val,
        }, args.out)
        print(f"saved -> {args.out}  (val {val:.4f})")

    best_val = float("inf")
    best_state = None
    start_iter = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
        start_iter = ck.get("iter", -1) + 1
        print(f"resuming from iter {start_iter} "
              f"(checkpoint val {ck.get('val_loss', float('nan')):.4f})")
    for it in range(start_iter, args.max_iters):
        lr = get_lr(it, args)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = make_batch(train_ids, args.batch_size)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        if it % args.log_interval == 0 or it == args.max_iters - 1:
            val = evaluate() if it % args.eval_interval == 0 else float("nan")
            elapsed = time.time() - t0
            t0 = time.time()
            tok_s = (args.batch_size * cfg.block_size * args.log_interval) / max(1e-6, elapsed)
            print(f"{it:5d} {loss.item():.4f} "
                  f"{val:6.4f}" if not math.isnan(val)
                  else f"{it:5d} {loss.item():.4f} {'':6}",
                  f"{lr:.2e} {tok_s:7.0f}  | {elapsed:5.1f}s")

            # remember the best-validation checkpoint (fixes the overfit-at-end trap)
            if not math.isnan(val) and val < best_val:
                best_val = val
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}

            # durability snapshot: keep a chat-able checkpoint on disk as we go
            if it and it % args.ckpt_every == 0:
                save_checkpoint(
                    {k: v.detach().cpu().clone()
                     for k, v in model.state_dict().items()},
                    val if not math.isnan(val) else float("nan"))

    # save the best checkpoint we saw (default), or the final one
    if args.save_best and best_state is not None:
        print(f"\nBEST val loss {best_val:.4f}")
        save_checkpoint(best_state, best_val)
    else:
        val = evaluate()
        print(f"\nFINAL val loss {val:.4f}")
        model.eval()
        sample = model.generate(tok.encode("The "), 120, temperature=0.8)
        print("sample: " + tok.decode(sample))
        save_checkpoint(model.state_dict(), val)


if __name__ == "__main__":
    main()