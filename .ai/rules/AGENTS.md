# C:\Users\midri\Documents\Projects\AGI

<!-- Write project conventions, architecture and rules here — the agent reads this every session. -->

## Notes from the assistant
- 2026-12-25: Wikipedia TextExtracts API: when pages are large it returns only ONE extract per request (send titles one at a time), and exchars counts pre-strip HTML chars so plain text comes back ~10x shorter than asked — use CHUNK=1 and no exchars (see fetch_wiki.py).
- 2026-12-25: TransformerBrain (brain_transformer.py) trains at ~7-13k tokens/s in numpy on CPU, so a full Wikipedia run (2M chars, window 24, 10 epochs) is multi-hour — use a corpus slice + few epochs (compare_transformer.py) for laptop-sized honest comparisons.
- 2026-12-25: Real-LLM path: tokenizer_bpe.py (byte-level BPE) + gpt_model.py (PyTorch GPT-2) + train_gpt.py + chat_gpt.py; torch is CPU-only here (~2100 tok/s at 3.5M params), train_gpt.py saves gpt_*.pt checkpoints that chat_gpt.py loads; train on GPU later with the same code.
- 2026-12-25: Project is a Python package in brain/ (Model/View/Controller): models in brain/model/, trainers in brain/train/, chat/demo in brain/view/; everything runs from one command `python -m brain train|chat|demo`; train_gpt saves the lowest-val-loss checkpoint by default, not the final one.
- 2026-12-26: BPE tokenizer: whole-stream pure-Python encode was ~1.3k chars/s (4.5 h for 20 MB); the chunked GPT-2-style encode is 164x faster and lossless, and train_gpt.py trains the vocab on a 2M-char sample.
- 2026-12-26: Memory brain (memory_brain.py + train_memory.py): mean-pooled hidden-state embeddings, cosine recall, continuous training via learn()/train_more(); chat --memory consults it below confidence threshold, retrieval quality follows model quality.
- 2026-12-26: Memory brain recall is lexical (BM25 word-overlap, lazy inverted index), not cosine — the small model's mean-pooled embeddings all collapsed to ~0.9 so semantic ranking failed; lexical matching finds facts reliably, index rebuilds when facts change.
- 2026-12-26: Self-learning loop: selflearn step harvests only oracle-verified answers (facts: memory-brain recall; code: executed asserts) into data/experience.txt, which pipeline finetune merges via the "experience" config key.
- 2026-12-26: Loop controller (python -m brain loop run|status|halt|resume|history, configs/loop.json): gates the self-improvement cycle via strikes/plateau/budget and only retrains on non-regressing trends.
- 2026-12-26: News external source: brain/train/news.py (python -m brain news fetch|harvest|memory, configs/news.json) keeps only stories corroborated by 2+ distinct outlets, appends dated Q/A to the experience buffer, and builds data/memory_news.pt; loop run harvests news each cycle.

<!-- dev-assistant:auto -->
_Auto-maintained by MedaCrew — do not edit inside these markers._

### Current state
**Project brief — AGI (C:\Users\midri\Documents\Projects\AGI)**

A transformer-based language brain project, trained on dialog data (DailyDialog), with supporting data pipelines, CLI, and tests.

**Built/changed:** GPT training script (`brain/train/train_gpt.py`); dialog builder (`_build_dialog_v2.py`); DailyDialog fetched and archived under `data/downloads/` (train/validation/test zips); cleaning/inspection scripts (`_clean_dd.py`, `_inspect_dd.py`, `_fetch_dd.py`, `_check_dd.py`); Holmes data pipeline (`brain/train/compare_holmes.py`, `brain/train/clean_holmes.py`); tests (`tests/test_transformer_brain.py`, `tests/test_language_brain.py`); CLI (`brain/cli.py`, `brain/__main__.py`); `README.md`; evaluation artifacts `data/_mvc_test_tok.json`, `data/_mvc_test.pt`.

**Current state:** Training running healthily — iter 3500/8000 (~44%), ~5,500 tokens/s; validation loss dropping (2500→4.94, 3000→4.83, 3500→4.76); checkpoint updated on disk.

**Next steps:** Continue training toward 8000 iterations, then evaluate and test conversation; document step-by-step training procedure.

### Stack
- Python (pip) — `requirements.txt`

### Structure
- .ai/
  - README.md
  - rules/
  - skills/
- .pytest_cache/
  - .gitignore
  - CACHEDIR.TAG
  - README.md
  - v/
- brain/
  - cli.py
  - model/
  - train/
  - view/
  - __init__.py
  - __main__.py
- configs/
  - loop.json
  - news.json
  - pipeline.json
- data/
  - alice.txt
  - alpaca_train.txt
  - alpaca_train.txt.ids.json
  - alpaca_train.txt.ids.npy
  - archive/
  - brain_wiki.npz
  - demo_corpus/
  - dialog_v2.txt
  - … +25 more
- docs/
  - brain-training-guide.pdf
- scripts/
  - README.md
  - _build_alpaca.py
  - _build_dialog_v2.py
  - _prep_wiki_facts.py
  - _probe_dialog.py
- tests/
  - test_brain.py
  - test_language_brain.py
  - test_loop.py
  - test_memory_brain.py
  - test_news.py
  - test_pipeline.py
  - test_self_play.py
  - test_tokenizer_bpe.py
  - … +1 more
- .gitignore
- AGENTS.md
- chat.bat
- LICENSE
- README.md
- requirements.txt

### Open to-dos
- [ ] Step 4 — Scale: more layers, more data, more compute
- [ ] Train GPT-2 chat brain on DailyDialog (data/gpt_dialog.pt) and verify it holds a real conversation
- [ ] Laptop scale-up: ~45M-param GPT-2 (10L/640E/512ctx/8k vocab) trained on merged dialogue corpus dialog_v2.txt (DailyDialog + Cornell + Empathetic), overnight CPU run, id-cache to skip re-encode
- [ ] Self-learning loop v1 (generate→verify→harvest→retrain) built + tested; first real selflearn step on data/gpt_v2_ft.pt after tonight's finetune, then schedule nightly runs and watch the eval history trend

_Updated 2026-12-31_
<!-- /dev-assistant:auto -->
