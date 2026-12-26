# data/ — what lives here

This project's brains never touch the internet at chat time: everything they
know is files in this folder. This manifest says what each file is, what
produced it, and whether it can be regenerated.

## Live training artifacts (do not delete)

| File | What it is | Produced by | Regenerable? |
|------|-----------|-------------|--------------|
| `gpt_v2.pt` | GPT-2 dialog pretrain checkpoint (current best) | `python -m brain pipeline run` (stage 1) | no — hours of CPU training |
| `gpt_v2_try.pt` | copy being served on :8765 | `copy gpt_v2.pt gpt_v2_try.pt` | yes (snapshot) |
| `gpt_v2_ft.pt` | finetuned assistant checkpoint (stage 2 output) | `pipeline finetune` | no — the end product |
| `gpt_v2_tok.json` | BPE tokenizer (8k vocab) used by all v2 checkpoints | trained during stage 1 | no — every checkpoint embeds it |
| `dialog_v2.txt` | dialogue pretrain corpus (DailyDialog + Cornell + Empathetic), **committed to the repo** so a fresh clone can run the default pipeline | `scripts/_build_dialog_v2.py` from `downloads/` | rebuild possible from the zips (not committed) |

> **License note — `dialog_v2.txt`** is built from third-party dialogue datasets:
> DailyDialog, the Cornell Movie-Dialogs Corpus and EmpatheticDialogues (see the
> header of `scripts/_build_dialog_v2.py`). Each has its own usage terms —
> respect those of the original datasets if you redistribute or retrain on it.
| `alpaca_train.txt` | Q:/A: instruction corpus (8k Alpaca examples) | `scripts/_build_alpaca.py` from `downloads/alpaca_data.json` | yes — rebuild from the json |
| `<corpus>.ids.npy` / `.ids.json` | cached BPE encoding of a corpus (fast retrains) | `train_gpt.py` on first use | yes — auto-rebuilt |

## Verified knowledge (the self-learning loop)

| File | What it is | Produced by | Regenerable? |
|------|-----------|-------------|--------------|
| `memory_wiki.pt` | memory brain: 10,694 wiki facts; the fact oracle | `python -m brain memory build data/wiki_facts.txt` | no — trained weights |
| `memory_news.pt` | memory brain: latest cross-verified news (8 facts) | `python -m brain news memory` | yes — refetch + rebuild |
| `wiki_facts.txt` | the Q/A fact seed the wiki memory was built from | `scripts/_prep_wiki_facts.py` from `wikipedia.txt` | yes |
| `experience.txt` | verified self-learned Q/A pairs (fed into finetune) | `python -m brain selflearn step` + `news harvest` | no — the accumulated proof |
| `news_log.json` | audit: every news story harvested, dated, with sources | `python -m brain news fetch|harvest` | no — the audit trail |
| `selflearn_history.json` | eval curve of the self-improvement loop | `selflearn` | no — history |
| `selflearn_curriculum.json` | the curriculum of questions the loop probes | `selflearn` | hand-editable |
| `loop_state.json` / `loop_log.json` | controller state + audit log | `python -m brain loop run` | no — state |

## Source corpora (code references these paths — keep in place)

| File | What it is | Used by |
|------|-----------|---------|
| `alice.txt` | Alice in Wonderland (demo corpus) | `lm_demo`, `train_transformer` |
| `holmes.txt` → `holmes_clean.txt` | raw → cleaned Sherlock Holmes | `clean_holmes`, `compare_holmes` |
| `wikipedia.txt` | ~300 clean Wikipedia articles (one per block) | `fetch_wiki`, `train_wiki`, `compare_*` |

## Subfolders

| Folder | What it is |
|--------|-----------|
| `downloads/` | the raw fetched corpora (DailyDialog zips, Cornell, Alpaca json, EmpatheticDialogues) — the upstream of `dialog_v2.txt` / `alpaca_train.txt` |
| `archive/` | superseded experiments (old numpy brains, first GPT checkpoints, scratch corpora). Kept for reference; the live pipeline never reads them |

Rule of thumb: if it's in `archive/` or under `downloads/`, it's either
historical or reproducible. Files in `data/` proper are the active set —
don't delete them casually.