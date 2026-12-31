"""rag_chat.py — the CLI for retrieval-augmented generation.

    python -m brain rag index <files...> --out data/rag_index.pt [--tok ...] [--embed]
    python -m brain rag ask "<question>" --index data/rag_index.pt --brain data/gpt_v2_ft.pt
    python -m brain rag chat --index data/rag_index.pt --brain data/gpt_v2_ft.pt

`index` chunks documents and builds the retrieval index (BM25 by default;
--embed adds a SentenceTransformer vector index). `ask` answers one question
grounded in the index. `chat` is an interactive grounded conversation that
prints the retrieved sources with each answer.
"""

import argparse
import os
import sys

from brain.model.rag import (RAG, Retriever, build_chunks, load_embedder)


def _existing(path, what):
    if not os.path.exists(path):
        print(f"no {what} at {path}", file=sys.stderr)
        return False
    return True


def _load_rag(args):
    """brain + tokenizer + index + embedder, ready to answer."""
    from brain.view.chat_gpt import load_checkpoint
    if not _existing(args.brain, "brain checkpoint"):
        return None
    if not _existing(args.index, "index"):
        return None
    model, tok, _ckpt = load_checkpoint(args.brain)
    index = Retriever.load(args.index)
    embed_fn = None
    if index.embs is not None:
        name = args.embed or index.embed_model or "all-MiniLM-L6-v2"
        embed_fn = load_embedder(name)
    return RAG(model, tok, index, embed_fn=embed_fn)


def _print_sources(hits):
    print("  sources:")
    for h in hits:
        src = h["source"] or "?"
        print(f"    [{h['score']:.3f}] {src}: {h['text'][:140]}")


def _cmd_index(argv):
    ap = argparse.ArgumentParser(prog="brain rag index",
                                 description="chunk documents + build the index")
    ap.add_argument("files", nargs="+", help="text files to index")
    ap.add_argument("--out", required=True, help="index path (saved with torch)")
    ap.add_argument("--tok", default="data/gpt_v2_tok.json",
                    help="BPE tokenizer json (default: data/gpt_v2_tok.json)")
    ap.add_argument("--chunk", type=int, default=256,
                    help="token window per chunk (default 256)")
    ap.add_argument("--overlap", type=int, default=32,
                    help="token overlap between chunks (default 32)")
    ap.add_argument("--embed", nargs="?", const="all-MiniLM-L6-v2", default=None,
                    help="also build a vector index (SentenceTransformer model "
                         "name optional); needs sentence-transformers")
    args = ap.parse_args(argv)

    from brain.model.tokenizer_bpe import BPETokenizer
    if not _existing(args.tok, "tokenizer"):
        print("  train one first — `python -m brain pipeline run --config "
              "configs/pipeline.json` writes data/gpt_v2_tok.json", file=sys.stderr)
        return 1
    tok = BPETokenizer().load(args.tok)

    missing = [f for f in args.files if not os.path.exists(f)]
    if missing:
        for f in missing:
            print(f"missing file: {f}", file=sys.stderr)
        return 1

    embed_fn = load_embedder(args.embed)
    chunks = build_chunks(args.files, tok, args.chunk, args.overlap)
    if not chunks:
        print("no text found in the given files", file=sys.stderr)
        return 1
    index = Retriever(chunks=chunks)
    if embed_fn is not None:
        index.embs = torch_norm(embed_fn([c["text"] for c in chunks]))
        index.embed_model = embed_fn.name
    index.save(args.out)
    how = "vector" if index.embs is not None else "BM25"
    print(f"indexed {len(index)} chunks ({how}) -> {args.out}")
    return 0


def torch_norm(x):
    import torch
    return torch.nn.functional.normalize(x, dim=-1)


def _cmd_ask(argv):
    ap = argparse.ArgumentParser(prog="brain rag ask",
                                 description="answer one question, grounded in the index")
    ap.add_argument("question", help="the question")
    ap.add_argument("--index", required=True)
    ap.add_argument("--brain", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--topk", type=int, default=40)
    ap.add_argument("--sources", action="store_true",
                    help="print the retrieved chunks")
    ap.add_argument("--embed", nargs="?", const="all-MiniLM-L6-v2", default=None)
    args = ap.parse_args(argv)
    rag = _load_rag(args)
    if rag is None:
        return 1
    ans, hits = rag.answer(args.question, k=args.k, max_new=args.max_new,
                           temperature=args.temp, top_k=args.topk)
    print(f"Q: {args.question}")
    print(f"A: {ans}")
    if args.sources:
        _print_sources(hits)
    return 0


def _cmd_chat(argv):
    ap = argparse.ArgumentParser(prog="brain rag chat",
                                 description="interactive grounded chat")
    ap.add_argument("--index", required=True)
    ap.add_argument("--brain", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--topk", type=int, default=40)
    ap.add_argument("--embed", nargs="?", const="all-MiniLM-L6-v2", default=None)
    args = ap.parse_args(argv)
    rag = _load_rag(args)
    if rag is None:
        return 1
    print(f"RAG over {len(rag.retriever)} chunks | k={args.k}")
    print("Type a question; the brain answers from the retrieved passages "
          "(shown below each answer). /quit leaves.")
    k = args.k
    temp, topk, max_new = args.temp, args.topk, args.max_new
    show = True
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
        if cmd.startswith(("k ", "/k ")):
            k = max(1, int(cmd.split()[1]))
            print(f"[k = {k}]")
            continue
        if cmd.startswith(("temp ", "/temp ")):
            temp = max(0.05, float(cmd.split()[1]))
            print(f"[temp = {temp}]")
            continue
        if cmd.startswith(("topk ", "/topk ")):
            topk = int(cmd.split()[1])
            print(f"[topk = {topk}]")
            continue
        if cmd in ("sources", "/sources"):
            show = not show
            print(f"[sources {'on' if show else 'off'}]")
            continue
        if cmd in ("help", "/help", "?"):
            print("  /k <n>       retrieved passages (default 3)\n"
                  "  /temp <0..1> creativity\n"
                  "  /topk <k>    top-k sampling (0 = off)\n"
                  "  /sources     toggle printing the passages\n"
                  "  /quit        leave")
            continue
        ans, hits = rag.answer(line, k=k, max_new=max_new,
                               temperature=temp, top_k=topk)
        print("Brain:", ans)
        if show:
            _print_sources(hits)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = argv[0]
    if cmd == "index":
        return _cmd_index(argv[1:])
    if cmd == "ask":
        return _cmd_ask(argv[1:])
    if cmd == "chat":
        return _cmd_chat(argv[1:])
    print(f"unknown rag command: {cmd}\n{__doc__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())