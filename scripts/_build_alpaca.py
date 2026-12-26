"""_build_alpaca.py — make data/alpaca_train.txt (Q/A format) for fine-tuning.

Reads data/downloads/alpaca_data.json (public Alpaca dataset, 52k instruction
pairs; research use), drops empty outputs, shuffles with a fixed seed, keeps a
subset, and writes:

    Q: <instruction> <input?>
    A: <output>

one blank line between examples — so train_gpt.py's windowing keeps most
windows inside one example, and at inference "Q: <question>\\nA:" continues
into the answer, which is exactly the assistant behaviour we want.
"""

import json
import random

SRC = "data/downloads/alpaca_data.json"
OUT = "data/alpaca_train.txt"
N_KEEP = 8000
SEED = 7

records = json.load(open(SRC, encoding="utf-8"))
records = [r for r in records if r["output"].strip()]
random.Random(SEED).shuffle(records)
keep = records[:N_KEEP]
print(f"{len(records):,} usable records -> keeping {N_KEEP:,}")

with open(OUT, "w", encoding="utf-8") as f:
    n = 0
    for r in keep:
        q = r["instruction"].strip()
        if r["input"].strip():
            q = q + " " + r["input"].strip()
        f.write(f"Q: {q}\n")
        f.write(f"A: {r['output'].strip()}\n\n")
        n += 1

import os
size = os.path.getsize(OUT)
print(f"wrote {n:,} examples -> {OUT} ({size/1e6:.1f} MB)")