# MedaLM

Step-by-step experiments toward a language model. Three brains, from the
simplest to a real GPT-2, all runnable on a laptop. The code is organised as
**Model / View / Controller**, and everything is driven from one command.

## Structure (MVC)

| Layer | Folder | What lives there |
|-------|--------|------------------|
| **M — Model** | `brain/model/` | the brains: `brain.py` (MLP), `brain_lm.py` (LanguageBrain, numpy), `brain_transformer.py` (TransformerBrain, numpy), `gpt_model.py` (real GPT-2, PyTorch), `tokenizer_bpe.py` (byte-level BPE) |
| **V — View** | `brain/view/` | how you talk to a brain: `chat_gpt.py`, `chat_brain.py`, `lm_demo.py`, `main.py` (XOR) |
| **C — Controller** | `brain/train/` | build + train + data + the learning loop: `train_gpt.py`, `pipeline.py` (pretrain→finetune), `selflearn.py` (generate→verify→harvest), `loop.py` (gated retrain controller), `news.py` (external source), `train_memory.py`, `self_play.py` |
| Scripts | `scripts/` | one-off corpus builders: `_build_alpaca.py`, `_build_dialog_v2.py`, `_prep_wiki_facts.py`, `_probe_dialog.py` (see `scripts/README.md`) |
| Tests | `tests/` | `test_brain.py`, `test_language_brain.py`, `test_transformer_brain.py`, `test_memory_brain.py`, `test_pipeline.py`, `test_self_play.py`, `test_news.py` |

## Train it from a fresh clone

```bash
git clone https://github.com/MEDA-KS/medalm.git && cd medalm
pip install -r requirements.txt
python -m brain pipeline run --config configs/pipeline.json   # pretrain → finetune (a few hours on CPU)
python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765   # chat with the result
```

The dialogue corpus ships in the repo (see `data/README.md` for provenance),
so no downloads are needed: the pipeline encodes it, pretrains a GPT-2
(~45M params), then fine-tunes it on instruction data — all on CPU. Bigger
corpora or a GPU only change the numbers in `configs/pipeline.json`.

## Run — one command

```bash
python -m brain --help                 # the whole interface
python -m brain train <corpus.txt>     # build BPE + train a GPT brain
python -m brain chat data/gpt_v2_try.pt # talk to a trained brain
python -m brain demo                   # watch LanguageBrain learn a book
python -m brain selfplay A.pt B.pt     # two brains talk -> harvest training data
python -m brain chat B.pt --memory M.pt  # main brain asks memory when unsure
python -m brain memory build|learn|recall|train|dump|info   # the memory brain
python -m brain selflearn step         # generate → verify → harvest experience
python -m brain loop run|status|halt   # the gated retrain controller
python -m brain news fetch|harvest|memory  # external source: verified news
```

`train` saves the lowest-validation-loss checkpoint (not the final one), so
you don't end up with an overfit model. Same code trains on a GPU later —
torch picks CUDA automatically.

## The three brains

1. **`brain.model.Brain`** — a tiny MLP (pure Python, backpropagation). The
   classic XOR proof. Run: `python -m brain.view.main`.
2. **`brain.model.TransformerBrain`** — the GPT architecture in hand-written
   numpy: multi-head causal self-attention, positional embeddings, layer
   norm, residuals, Adam. The old language skill. Proves attention beats an
   MLP on identical data.
3. **`brain.model.GPT`** — a real GPT-2 in PyTorch with a byte-level BPE
   tokenizer. The "real LLM" path. Train small here (~5M params), scale the
   same code to 124M+ on a GPU.

## Common commands

```bash
python -m pytest                     # run all tests (70)
python brain/train/fetch_wiki.py     # download Wikipedia corpus (~2 MB)
python brain/train/train_wiki.py     # train LanguageBrain on it (numpy)
python brain/train/train_agent.py data/alice.txt   # train a numpy brain on any source
python brain/train/agent.py          # interactive shell for numpy brains
```

## Production pipeline — train the brain, then fine-tune it

The whole process is one config file and three commands (see
`brain/train/pipeline.py`):

```bash
python -m brain pipeline run --config configs/pipeline.json     # stage 1 + 2
python -m brain pipeline train    --config configs/pipeline.json  # pretrain only
python -m brain pipeline finetune --config configs/pipeline.json  # fine-tune only
python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt --port 8765
```

Stage 1 (`pretrain`) trains a BPE tokenizer + GPT on the dialogue corpus;
stage 2 (`finetune`) warm-starts from the stage-1 checkpoint
(`warm_start_from`) and trains on `Q: …\nA: …` instruction data, which is
what turns a rambling dialogue model into an answering assistant. The
instruction data for stage 2 is built from the raw download with
`python scripts/_build_alpaca.py` (8k of the 52k Alpaca examples, seeded shuffle).

Production behaviours, all from `train_gpt.py`:
- **Reproducible**: every checkpoint embeds its config, tokenizer path and
  training args; seeds are in the config file.
- **Resumable**: a crashed run is continued with `--resume-last` (or plain
  `--resume <snapshot>`); snapshots land every `ckpt-every` iterations.
- **Restart-safe**: a stage skips itself when its output checkpoint already
  exists (`--force` retrains).
- **Cached encode**: corpora encode once to `<data>.ids.npy` (the chunked
  BPE encoder is ~164x faster than full-stream Python).
- **GPU-ready**: `torch.cuda.is_available()` decides; same command trains on
  a rented GPU, only the config numbers (layers/heads/width/iters) change.

## Multi-brain self-play — turn weak brains into training data

`python -m brain selfplay A.pt B.pt --out data/selfplay.txt` makes two models
take turns continuing one shared conversation, then writes every exchange to
a `Q:`/`A:`-tagged file you can re-train on. This is how self-play turns weak
models into *more data* (the same idea behind Alpaca's data and AlphaGo's
self-play).

- **Shared tokenizer is required** — the two checkpoints must use the same BPE
  tokenizer, or A and B can't read each other's output; the script verifies and
  refuses otherwise.
- **One brain, both roles** works too: `selfplay data/gpt_v2.pt data/gpt_v2.pt`.
- Flags: `--count` (conversations), `--turns` (exchanges each), `--tokens`
  (reply length), `--temp-a/--temp-b`, `--topk`, `--openers` (seed prompts),
  `--seed`, `--out`.

## Memory brain — the main brain's knowledge channel

A SECOND, separate brain whose job is to HOLD information: a store of facts
plus a small GPT that is pretrained on a corpus and keeps training
continuously on everything it learns. The main brain consults it only when
its own reply is low-confidence — "when you don't know, ask the memory."

- **Retrieval, not hallucination.** Recall ranks facts by **BM25 lexical
  overlap** (word-matching over a lazily-built inverted index, cosine
  similarity only as a fallback when the query has no usable words). The
  memory *answers what it actually holds* — the best-matching stored fact at
  or above a similarity threshold. Scores are normalized to [0,1).
- **Continuous training.** `memory learn` stores a fact AND runs a few
  gradient steps on it; `memory train` re-trains over all stored memory and
  re-embeds the index so retrieval stays consistent with the current
  weights.
- **The learning loop closes:** `memory dump` exports every stored fact as
  plain text — feed that back into `train` to teach the MAIN brain what the
  memory learned. Self-play harvests dialogue; memory harvests knowledge.

```
python -m brain memory build data/notes.txt --out data/memory.pt
    # pretrain the small model on the corpus AND index its lines as facts
    # (--tok data/gpt_v2_tok.json reuses the main brain's tokenizer)
python -m brain memory learn data/memory.pt "Paris is the capital of France."
python -m brain memory recall data/memory.pt "capital of France" -k 3
python -m brain memory train data/memory.pt --epochs 1     # continuous refresh
python -m brain memory dump data/memory.pt data/memory_facts.txt

python -m brain chat data/gpt_v2_try.pt --memory data/memory_wiki.pt
    # replies with mean top-1 probability < --conf (default 0.45) trigger
    # a memory lookup; `mem <query>` asks the memory directly
```

Honest limits, learned the hard way:

- **Cosine retrieval collapsed, so recall is lexical now.** The small
  model's mean-pooled embeddings all landed near the same vector (~0.9 for
  every fact), so semantic cosine ranking was meaningless even after
  thousands more steps. The fix was a BM25 word-overlap retriever: it finds
  facts by literal matching (works for "capital of France", "Clint
  Eastwood") and ignores the weak embeddings. Keep the index fresh — it is
  rebuilt automatically whenever facts change.
- Keep facts as short single sentences. Mean-pooling dilutes long
  multi-fact lines, so "Dogs bark. The capital of Germany is Berlin." in
  one line blurs both facts.
- Byte-level BPE makes short queries noisy ("where" shares `r` with
  "rat"); at toy scale near-identical phrasings can tie. Recall returns top-k
  with scores — judge by the score, not just the rank.
- The confidence gate uses the model's mean top-1 token probability — a
  cheap proxy, not a calibrated uncertainty. Tune `--conf`/`--mem-sim`.

## Self-learning loop — the brain improves itself

The loop closes: the brain generates answers, **verifies** them against an
oracle, **harvests** only the verified ones into `data/experience.txt`, and
**retrains** on them — gated so it only ever gets better, never retrains on
regressions.

```
python -m brain selflearn step   # one cycle: generate → verify → harvest → measure
python -m brain loop run         # the controller: many cycles, gated retrains
python -m brain loop status|halt|resume|history
```

- **Three verification oracles, no model in the loop**: facts are checked by
  the memory brain (BM25 recall), code by executed asserts, and news only
  counts when 2+ distinct outlets corroborate it (`python -m brain news harvest`).
- **Every harvested answer is dated and attributed** — the brain can never
  present stale reporting as current.
- **The controller (loop) gates retrains** by eval trend: regression strikes,
  plateau detection, a cycle budget — a flat or declining eval curve blocks
  the expensive retrain.
- The finetune stage merges the verified experience buffer automatically via
  the `experience` key in `configs/pipeline.json`.

## Where this is heading

1. Next-character prediction ✅
2. Embeddings + real amounts of text ✅ (Alice in Wonderland)
3. Attention (transformers) ✅ (numpy, proven correct, beats MLP)
4. Real LLM path: BPE + PyTorch GPT-2, trains on this laptop ✅
5. Self-learning loop v1: generate → verify → harvest → gated retrain ✅
6. External source: cross-verified news feeds the loop ✅
7. Next: GPU scale-up (bf16/DDP/streaming data), trained evals, and RL
   (DPO/PPO) on top of the verified experience buffer