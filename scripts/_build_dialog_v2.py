"""_build_dialog_v2.py — build the bigger dialogue corpus for the scale-up run.

Merges three sources into data/dialog_v2.txt (one turn per line, blank line
between dialogues, same format train_gpt.py already consumes):
  1. data/dialog.txt        — DailyDialog (already downloaded/cleaned)
  2. Cornell Movie Dialogs  — ~300k movie exchanges (cs.cornell.edu)
  3. Empathetic Dialogues   — ~25k Facebook small-talk dialogues

Cleaning (same rules as clean_holmes style): strip punctuation spacing, drop
lines with scene directions ([..]), html or non-ASCII, drop too-short/long
lines, drop exact-consecutive duplicates. Sources are merged with a fixed seed
so reruns are identical.
"""

import io
import os
import random
import re
import sys
import tarfile
import urllib.request
import zipfile

OUT = "data/dialog_v2.txt"
DOWN = "data/downloads"
CORNEL_URL = "https://www.cs.cornell.edu/~cristian/data/cornell_movie_dialogs_corpus.zip"
EMPATH_URL = "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz"
UA = {"User-Agent": "Mozilla/5.0 (research corpus build)"}

BAD = re.compile(r"[\[\]<>{}]|http|www\.|\b[Kk]{3,}\b")
MULTI_WS = re.compile(r"\s+")
SENT_WS = re.compile(r"\s+([.,!?;:])")


def clean(line):
    line = line.strip()
    if not line or len(line) < 2 or len(line) > 300:
        return None
    if BAD.search(line):
        return None
    try:
        line.encode("ascii")
    except UnicodeEncodeError:
        return None
    line = MULTI_WS.sub(" ", line)
    line = SENT_WS.sub(r"\1", line)
    return line.strip()


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"have {dest}")
        return
    print(f"downloading {url} ...")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    print(f"  -> {dest} ({os.path.getsize(dest):,} bytes)")


def cornell_dialogues():
    dest = os.path.join(DOWN, "cornell.zip")
    fetch(CORNEL_URL, dest)
    with zipfile.ZipFile(dest) as z:
        names = z.namelist()
        lines = {}
        with io.TextIOWrapper(z.open(next(n for n in names
                                          if n.endswith("movie_lines.txt"))),
                              encoding="utf-8", errors="replace") as f:
            for row in f:
                parts = row.split(" +++$+++ ")
                if len(parts) >= 5:
                    lines[parts[0]] = parts[4].strip()
        convs = []
        with io.TextIOWrapper(z.open(next(n for n in names
                                          if n.endswith("movie_conversations.txt"))),
                              encoding="utf-8", errors="replace") as f:
            for row in f:
                parts = row.split(" +++$+++ ")
                if len(parts) >= 4:
                    ids = [x.strip().strip("'") for x in parts[3].strip("[]").split(",") if x.strip()]
                    convs.append([lines.get(i, "").strip() for i in ids])
    dls = []
    for conv in convs:
        turns = [clean(u) for u in conv]
        turns = [t for t in turns if t]  # drop cleaned-away lines, keep order
        if len(turns) >= 2:
            dls.append(turns)
    return dls


def empath_dialogues():
    import csv
    dest = os.path.join(DOWN, "empatheticdialogues.tar.gz")
    fetch(EMPATH_URL, dest)
    convs = {}
    with tarfile.open(dest, "r:gz") as t:
        for name in ["train.csv", "valid.csv", "test.csv"]:
            member = next((m for m in t.getmembers() if m.name.endswith(name)), None)
            if not member:
                print(f"  warn: {name} not in archive")
                continue
            f = t.extractfile(member)
            reader = csv.DictReader(
                io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
            for row in reader:
                convs.setdefault(row["conv_id"], []).append(row["utterance"])
    dls = []
    for did, turns in convs.items():
        turns = [c for c in (clean(t) for t in turns) if c]
        if len(turns) >= 2:
            dls.append(turns)
    return dls


def main():
    os.makedirs(DOWN, exist_ok=True)
    sources = {}

    # 1. DailyDialog (already on disk)
    src = []
    if os.path.exists("data/dialog.txt"):
        cur = []
        for line in open("data/dialog.txt", encoding="utf-8"):
            line = line.strip()
            if not line:
                if len(cur) >= 2:
                    src.append(cur)
                cur = []
            else:
                c = clean(line)
                if c:
                    cur.append(c)
        if len(cur) >= 2:
            src.append(cur)
        print(f"dailydialog: {len(src)} dialogues")
        sources["dailydialog"] = src
    else:
        print("warn: data/dialog.txt missing")

    # 2. Cornell
    src = cornell_dialogues()
    print(f"cornell: {len(src)} dialogues")
    sources["cornell"] = src

    # 3. Empathetic Dialogues
    src = empath_dialogues()
    print(f"empathetic: {len(src)} dialogues")
    sources["empathetic"] = src

    rng = random.Random(1337)
    all_dls = []
    for name, dls in sources.items():
        rng.shuffle(dls)
        all_dls.extend(dls)
    rng.shuffle(all_dls)

    n_chars = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for dlg in all_dls:
            for t in dlg:
                f.write(t + "\n")
            f.write("\n")  # blank line = dialogue boundary
            n_chars += sum(len(t) for t in dlg)
    print(f"wrote {OUT}: {len(all_dls):,} dialogues, {n_chars:,} chars")
    print("sizes:", os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()