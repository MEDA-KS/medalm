"""Unified command-line entry point.

    python -m brain train <corpus> [options]   build + train a GPT brain
    python -m brain chat  <checkpoint> [--memory M]  talk; consult memory when unsure
    python -m brain demo                        watch LanguageBrain learn a book
    python -m brain selfplay A.pt B.pt [--out F]  two brains talk -> training data
    python -m brain memory build|learn|recall|train|dump|info   the memory brain
    python -m brain rag index|ask|chat          retrieval-augmented generation

The one place to build, train and chat. Plain defaults are tuned for this
laptop (CPU); pass the same flags to scale up on a GPU later.
"""

import argparse
import sys


def _cmd_train(argv):
    from brain.train.train_gpt import main as run
    run(argv)


def _cmd_chat(argv):
    from brain.view.chat_gpt import main as run
    return run(argv)


def _cmd_pipeline(argv):
    from brain.train.pipeline import main as run
    return run(argv)


def _cmd_demo(argv):
    from brain.view.lm_demo import main as run
    run()


def _cmd_selfplay(argv):
    from brain.train.self_play import main as run
    return run(argv)


def _cmd_memory(argv):
    from brain.train.train_memory import main as run
    return run(argv)


def _cmd_selflearn(argv):
    from brain.train.selflearn import main as run
    return run(argv)


def _cmd_loop(argv):
    from brain.train.loop import main as run
    return run(argv)


def _cmd_news(argv):
    from brain.train.news import main as run
    return run(argv)


def _cmd_rag(argv):
    from brain.view.rag_chat import main as run
    return run(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0

    cmd, rest = argv[0], argv[1:]
    if cmd == "train":
        return _cmd_train(rest)
    if cmd == "chat":
        return _cmd_chat(rest)
    if cmd == "demo":
        return _cmd_demo(rest)
    if cmd == "pipeline":
        return _cmd_pipeline(rest)
    if cmd == "selfplay":
        return _cmd_selfplay(rest)
    if cmd == "memory":
        return _cmd_memory(rest)
    if cmd == "selflearn":
        return _cmd_selflearn(rest)
    if cmd == "loop":
        return _cmd_loop(rest)
    if cmd == "news":
        return _cmd_news(rest)
    if cmd == "rag":
        return _cmd_rag(rest)
    print(f"unknown command: {cmd}\n{__doc__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())