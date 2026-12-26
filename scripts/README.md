# scripts/ — one-off build & probe scripts

These build or inspect the corpora. They are run manually from the project
root (`python scripts/_build_alpaca.py`), not part of the pipeline itself —
the pipeline consumes their outputs.

| Script | What it does | Output |
|--------|-------------|--------|
| `_build_alpaca.py` | extracts 8k of the 52k Alpaca examples (seeded shuffle) from `data/downloads/alpaca_data.json` | `data/alpaca_train.txt` |
| `_build_dialog_v2.py` | merges DailyDialog + Cornell + EmpatheticDialogues into one dialogue corpus | `data/dialog_v2.txt` |
| `_prep_wiki_facts.py` | turns `data/wikipedia.txt` into Q/A fact lines for the memory brain | `data/wiki_facts.txt` |
| `_probe_dialog.py` | probes a trained dialog model with scripted questions | stdout |

The underscore prefix marks them as non-pipeline utilities. Real training
and serving live in `brain/train/` and `brain/view/`.