# Training Your Language Brain — Step-by-Step Guide

A practical runbook for the AGI transformer project: how to train, fine-tune, serve, and scale your own GPT-2 style language model.

## What you are building

A transformer-based language model (a GPT-2 architecture) that learns to predict the next token of text. When trained on enough dialogue, it can continue conversations and, after fine-tuning, answer questions.

The stack is your own code, in the `brain/` package:

| Piece | What it does | File |
|-------|--------------|------|
| Tokenizer | Byte-level BPE — turns text into token IDs | `brain/model/tokenizer_bpe.py` |
| Model | GPT-2 transformer (attention, embeddings, softmax) | `brain/model/gpt_model.py` |
| Trainer | Training loop, eval, checkpoints, resume | `brain/train/train_gpt.py` |
| Pipeline | Two-stage config-driven runs | `brain/cli.py` + `configs/pipeline.json` |
| Chat | Browser chat page | `brain/view/chat_server.py` |
| RAG | Retrieval-augmented generation over your documents | `brain/model/rag.py` + `brain/view/rag_chat.py` |

## Stage 1 — Train the brain (continue-the-dialogue model)

**Goal:** teach the model the shape of language and dialogue. The model learns to predict the next token.

### 1. Prepare data

Gather conversation text (DailyDialog, Cornell Movie Dialogs, Empathetic Dialogues) into one plain-text file, cleaned and shuffled:

```
data/dialog_v2.txt (79,836 dialogues, ~20.7 MB)
```

### 2. Train

```bash
python -m brain train data/dialog_v2.txt \
 --out data/gpt_v2.pt \
 --tok data/gpt_v2_tok.json \
 --vocab-size 8192 --n-layer 8 --n-head 8 \
 --n-embd 600 --block-size 512 --batch-size 16 \
 --max-iters 6000 --eval-interval 500 --ckpt-every 500
```

What each flag means:

| Flag | Meaning |
|------|---------|
| `--vocab-size` | How many tokens the BPE dictionary has |
| `--n-layer` / `--n-head` / `--n-embd` | Depth, attention heads, width — together set parameter count |
| `--block-size` | Context length (how far back the model can look) |
| `--batch-size` | Sequences trained per step |
| `--max-iters` | Total training steps |
| `--eval-interval` | How often to measure validation loss |
| `--ckpt-every` | How often to snapshot |

### 3. Watch it learn

Each 50 steps you see the training loss fall and — every 500 steps — the validation loss:

```
3500 2.0795 2.1712 ... saved -> data/gpt_v2.pt (val 2.1712)
```

Lower loss = better prediction. The best validation checkpoint is saved automatically.

## Stage 2 — Fine-tune (turn it into an assistant)

**Goal:** the dialogue model can continue text, but it doesn't answer questions. Fine-tuning on a `Q:`/`A:` format teaches it to respond to a prompt instead of just continuing it.

### 1. Build an instruction dataset

Create pairs in the assistant format:

```
Q: What is a transformer?
A: A neural network that uses attention to understand context.
```

A helper script (`_build_alpaca.py`) turns this into a clean training file: `data/alpaca_train.txt`.

### 2. Configure both stages in one file

`configs/pipeline.json` holds seeds, tokenizer, both stage configs, and the step budget.

### 3. Run the fine-tune

```bash
python -m brain pipeline finetune --config configs/pipeline.json
```

Or run everything (stage 1 → stage 2) unattended:

```bash
python -m brain pipeline run --config configs/pipeline.json
```

Key production behaviours:

- **Restart-safe** — a stage skips itself if its checkpoint exists; `--force` retrains; `--resume-last` continues a crash.
- **Warm start** — fine-tuning loads the best stage-1 checkpoint and trains more steps in the Q/A format.
- **Step budget** — it fine-tunes a fixed number of steps after whatever checkpoint it starts from (no accidental 0-step runs).
- **GPU-ready** — `torch.cuda` is detected automatically; the same command runs on CPU now, GPU later.

### 4. Chat with it

```bash
python -m brain pipeline serve --checkpoint data/gpt_v2_ft.pt
```

Opens a browser chat page. You ask; the model answers.

## Stage 3 — RAG: ground answers in your own documents

Retrieval-augmented generation answers questions from *your* documents instead of the model's memory alone. It chunks your text, builds a search index, and — for each question — retrieves the most relevant passages and feeds them to the brain as context before it answers.

```bash
# 1. Index your documents (BM25 lexical search by default; no extra deps)
python -m brain rag index docs/*.txt --out data/rag_index.pt --tok data/gpt_v2_tok.json

# 2. Ask one question, grounded in the index
python -m brain rag ask "what is attention?" --index data/rag_index.pt --brain data/gpt_v2_ft.pt --sources

# 3. Or chat interactively (prints the retrieved passages under each answer)
python -m brain rag chat --index data/rag_index.pt --brain data/gpt_v2_ft.pt
```

- **`index`** chunks each file into `--chunk`-token windows (default 256) with `--overlap` (default 32), then saves the index. `--embed` also builds a *semantic* vector index (a SentenceTransformer model, e.g. `all-MiniLM-L6-v2`; needs `pip install sentence-transformers`).
- **`ask` / `chat`** retrieve the top-`k` passages, stuff them into a `Context:` prompt, and let the brain generate the answer. `--sources` (or `/sources` in chat) prints the retrieved chunks with their scores.

**The honest boundary — retrieval works, generation is model-gated.** The retriever reliably finds the right passage (BM25 word-overlap). But the *answer* is only as good as the model reading the context: the ~45M checkpoint was never trained to extract an answer from a passage, so it often produces fluent nonsense from the `Context:` prompt. RAG grounds the answer — it does not make a weak model reason. Two honest ways to use it today:

- **Treat the sources as the answer.** `ask --sources` returns the top passage *verbatim*; for a weak model, that grounded quote is more trustworthy than its paraphrase.
- **Wait for a stronger checkpoint.** The same RAG code, pointed at a larger instruction-following model, is what turns it from "finds the right page" into "reads the page and answers".

## The full loop (cheat sheet)

```
Data > Train (dialogue) > Fine-tune (Q/A) > Serve (chat)
```

```bash
python -m brain pipeline run --config configs/pipeline.json
```

## Resources to Build Advanced AI

The model you built works. "Advanced" is the same mechanism bigger. Three things scale it: parameters, data, compute.

### Parameters — you already control these

Parameters come from architecture, not purchases. Bigger `--n-layer` / `--n-embd` = more parameters. The cost is memory + compute.

| Class | Params | Hardware |
|-------|--------|----------|
| Toy (current) | 45M | Laptop CPU |
| Small GPT | 100–500M | RTX 4060 (8 GB) |
| Competent open model | 1–7B | 24 GB GPU / quantized |
| Frontier | 70B+ | GPU clusters |

### Data — mostly free and open

| Source | What it is | How to get it |
|--------|-----------|---------------|
| **The Pile** | 800 GB of books, web, code, papers — the standard open corpus | Hugging Face `EleutherAI/the_pile` |
| **RedPajama** | 1.2 TB cleaned, open-licensed LLAMA-style data | Hugging Face `togethercomputer/RedPajama-Data` |
| **Common Crawl** | Raw web at petabyte scale (needs filtering) | commoncrawl.org |
| **Wikipedia dump** | ~20 GB clean text | dumps.wikimedia.org |
| **Gutenberg** | 60,000+ public-domain books | gutenberg.org |
| **Dialogue sets** | DailyDialog, Cornell Movies, Empathetic | research pages / HF |

### Compute — the real cost, and your plan

Your RTX 4060 (8 GB) is a genuine modern GPU — ~10–30× your CPU. Sweet spot for training: 100M–500M params. Use it!

| Path | Cost | Notes |
|------|------|-------|
| RTX 4060 (you have it) | free | 100M–500M class; same code + `--device cuda` |
| Google Colab / Kaggle | free tier | Real GPU hours, good for trials |
| Rented GPU (Vast.ai, RunPod) | ~$0.2–0.5/hr | RTX 4090 / A100 spot |
| Own bigger GPU (used 3090/4090) | $700–1,500 one-time | 7B-class fits in 24 GB |

**Installing the CUDA build of torch** (the CPU build works but wastes the GPU):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Verify the GPU is actually being used:

```bash
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

The training log also prints the device on startup (`device: cuda` or `device: cpu`).

### Recommended roadmap

1. Finish the CPU run — validates the pipeline end-to-end.
2. Port to the RTX 4060 (`--device cuda`) — jump to 100M–500M overnight.
3. Pull RedPajama / The Pile — now you have compute to use it.
4. Fine-tune on the assistant Q/A format for chat quality.

## Honest expectation

A personal 100M–1B model is genuinely impressive, fully yours, and teaches you more than any API call. It will not match ChatGPT (70B+ on thousands of GPUs — beyond individual reach). The realistic win is understanding plus a competent open-source-scale model.

---

AGI project — training & scaling runbook.
