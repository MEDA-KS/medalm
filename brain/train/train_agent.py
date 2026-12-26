"""train_agent.py — one command, any source: a trained brain.

Usage:
  python train_agent.py <source> [options]

Sources:
  path/to/file.txt         a local text file (.txt, .md)
  path/to/folder/          every .txt/.md inside, recursively
  https://example.com/     a web page (HTML stripped to text)
  wiki:Title,Title2        Wikipedia article(s), plain text
  gutenberg:1342           a Project Gutenberg book by id
  -                        text pasted on stdin

Options:
  --name NAME    corpus/checkpoint name (default: derived from the source)
  --window N     context window (default 24)
  --hidden N     hidden neurons (default 128)
  --epochs N     training epochs (default 10)
  --val F        fraction of the corpus tail held out as validation (default 0.05)
  --max-chars N  cap corpus size (default 2,000,000)
  --chat         after training, open the interactive chat prompt

Writes:
  data/<name>.txt        the cleaned corpus (inspect it before trusting it)
  data/brain_<name>.npz  the trained brain

The pipeline lives in train_from_source() so agent.py (the interactive
shell) can reuse it without duplicating code.
"""

import argparse
import html as _html
import os
import re
import sys
import time
import urllib.request

from brain.model.brain_lm import LanguageBrain

UA = {"User-Agent": "BrainTrainer/0.1 (educational experiment; m.idrizi@medacrew.com)"}
MIN_CHARS = 2000


# ----------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------

def fetch_url(url, timeout=30):
    """GET a URL as text; tries UTF-8, falls back to latin-1."""
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def strip_html(html):
    """Web page -> readable text: drop markup and unescape entities."""
    text = re.sub(r"(?is)<(script|style|head|noscript)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<!--.*?-->", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return _html.unescape(text)


def wiki_text(spec):
    """wiki:Title,Title2 -> joined plain-text extracts (reuses fetch_wiki)."""
    from fetch_wiki import clean as wiki_clean, fetch_extracts
    corpus = []
    for title in [t.strip() for t in spec.split(",") if t.strip()]:
        try:
            pages = fetch_extracts([title])      # one title per request: the
        except Exception as e:                    # extracts API drops all but
            print(f"  warning: {title!r}: {e}")   # one on large pages
            continue
        for page in pages:
            text = page.get("extract") or ""
            if not text or "may refer to" in text[:120]:
                print(f"  skipping {title!r} (disambiguation page)")
                continue
            corpus.append(wiki_clean(text))
        time.sleep(0.3)                           # politeness delay
    if not corpus:
        raise SystemExit("no Wikipedia text fetched")
    return "\n\n".join(corpus) + "\n"


def gutenberg_text(book_id):
    """gutenberg:1342 -> the book's plain text, boilerplate stripped."""
    urls = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
    ]
    text = None
    for url in urls:
        try:
            text = fetch_url(url)
            print(f"  fetched {url}")
            break
        except Exception as e:
            print(f"  {url}: {e}")
    if text is None:
        raise SystemExit(f"could not fetch Gutenberg book {book_id}")
    m = re.search(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
                  text, re.I | re.S)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*",
                  text, re.I | re.S)
    if m:
        text = text[:m.start()]
    return text


def read_folder(path):
    chunks = []
    for root, _, files in os.walk(path):
        for fn in sorted(files):
            if fn.lower().endswith((".txt", ".md")):
                p = os.path.join(root, fn)
                with open(p, encoding="utf-8", errors="replace") as f:
                    chunks.append(f.read())
    return "\n\n".join(chunks) + "\n"


def collect(source):
    """(source spec) -> (raw text, human description, suggested name)."""
    if source == "-":
        return sys.stdin.read(), "stdin", "stdin"
    if source.startswith("wiki:"):
        titles = source[5:]
        return (wiki_text(titles), f"wikipedia: {titles}",
                slug(titles.split(",")[0]))
    if source.startswith("gutenberg:"):
        book_id = source[10:]
        return (gutenberg_text(book_id), f"gutenberg book {book_id}",
                f"gutenberg-{book_id}")
    if re.match(r"^https?://", source):
        return (strip_html(fetch_url(source)), source,
                slug(re.sub(r"^https?://", "", source)))
    if os.path.isdir(source):
        return (read_folder(source), source,
                slug(os.path.basename(os.path.normpath(source))))
    if os.path.isfile(source):
        root, _ = os.path.splitext(os.path.basename(source))
        with open(source, encoding="utf-8", errors="replace") as f:
            return f.read(), source, slug(root)
    raise SystemExit(f"unknown source: {source}")


# ----------------------------------------------------------------------
# Cleaning, naming
# ----------------------------------------------------------------------

def clean(text):
    """Normalize whitespace so the corpus file is readable and deduped."""
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def slug(name):
    s = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")
    return s or "corpus"


# ----------------------------------------------------------------------
# The pipeline (shared with agent.py)
# ----------------------------------------------------------------------

def train_from_source(source, name=None, window=24, hidden=128, epochs=10,
                      val=0.05, max_chars=2_000_000, verbose=True):
    """Collect any source, clean it, train a LanguageBrain, save it.

    Returns a dict with brain, name, corpus_path, npz, losses, corpus_len.
    """
    text, desc, suggested = collect(source)
    corpus = clean(text)[:max_chars]
    if len(corpus) < MIN_CHARS:
        raise SystemExit(
            f"source gave only {len(corpus):,} chars after cleaning "
            f"(need >= {MIN_CHARS:,})")
    name = name or suggested
    os.makedirs("data", exist_ok=True)
    corpus_path = f"data/{name}.txt"
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write(corpus)

    if verbose:
        print(f"\nCorpus: {desc}\n  {len(corpus):,} chars -> {corpus_path}")
        print(f"  preview: {corpus[:150]!r}...")

    brain = LanguageBrain(corpus, window=window, embed=16, hidden=hidden,
                          learning_rate=0.05, batch_size=256, seed=42)
    if verbose:
        print(f"\nTraining: window {window}, hidden {hidden}, {epochs} epochs, "
              f"last {val:.0%} of the corpus held out as validation\n")
    losses = brain.train(corpus, epochs=epochs, validation_split=val)

    if verbose:
        print(f"\nFinal train loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
        if brain.val_losses:
            print(f"Final val loss:   {brain.val_losses[0]:.4f} "
                  f"-> {brain.val_losses[-1]:.4f}")
        print("\nSample (t=0.5): " + brain.generate("the ", 140, temperature=0.5))

    npz = f"data/brain_{name}.npz"
    brain.save(npz)
    if verbose:
        print(f"\nSaved trained brain to {npz}")

    return {"brain": brain, "name": name, "corpus_path": corpus_path,
            "npz": npz, "losses": losses, "corpus_len": len(corpus)}


# ----------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Collect text from any source and train a LanguageBrain on it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("source", help="file, folder, URL, wiki:Title, gutenberg:ID, or -")
    ap.add_argument("--name", help="corpus/checkpoint name (default: from source)")
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--val", type=float, default=0.05,
                    help="fraction held out as validation (tail of corpus)")
    ap.add_argument("--max-chars", type=int, default=2_000_000)
    ap.add_argument("--chat", action="store_true",
                    help="open the interactive chat prompt after training")
    args = ap.parse_args()

    result = train_from_source(
        args.source, name=args.name, window=args.window, hidden=args.hidden,
        epochs=args.epochs, val=args.val, max_chars=args.max_chars)

    if args.chat:
        from brain.view.chat_brain import chat
        print(f"\n--- chatting with {result['npz']} ---")
        chat(result["brain"])


if __name__ == "__main__":
    main()
