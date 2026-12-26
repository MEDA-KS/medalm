"""memory_brain.py — the Memory Brain: what the main brain consults when it
does not know.

Two halves that work as one:

  1. THE STORE — every fact the memory has learned, embedded by the small
     model itself: the final hidden states of the text (mean-pooled over
     tokens, L2-normalized) are the retrieval vectors. recall() is cosine
     similarity over them. Retrieval is exact, not hallucinated.

  2. THE SMALL MODEL — a micro GPT (same architecture as gpt_model.GPT,
     fewer layers/width) that is PRETRAINED on a corpus when the memory is
     BUILT, and keeps training CONTINUOUSLY: every learn() runs a few
     gradient steps on the new text, and train_more() re-trains over all
     stored memory. Its weights ARE the retrieval space, so recall gets
     sharper as it learns — and the index is re-embedded after training so
     it always stays consistent with the current weights.

The memory shares the main brain's BPE tokenizer, so a fact learned here can
be recalled by any brain that uses the same tokenizer. The memory checkpoint
is self-contained (the tokenizer is embedded in it).

Model layer: contains state (facts + small model) and its learning methods;
the CLI lives in brain/train/train_memory.py, the chat integration in
brain/view/chat_gpt.py.
"""

import math
import random
import re

import torch

from brain.model.gpt_model import GPT, GPTConfig
from brain.model.tokenizer_bpe import BPETokenizer


class MemoryBrain:
    """A knowledge store + a small continuously-trained language model."""

    def __init__(self, model, tok, entries=None, stats=None):
        self.model = model
        self.tok = tok
        self.entries = list(entries) if entries else []   # {"text", "emb"}
        self.stats = dict(stats) if stats else {"facts": 0, "learn_steps": 0}
        self.opt = None                                   # shared AdamW for online steps
        # BM25 lexical index (built lazily, invalidated when entries change)
        self._lex_index = None
        self._lex_n = 0
        self._lex_lens = []
        self._lex_avglen = 1.0
        self._lex_dirty = True

    # ---------------------------------------------------------- construction
    @classmethod
    def new(cls, tok, n_layer=2, n_head=4, n_embd=128, block_size=256, seed=1337):
        """A fresh small model over an existing tokenizer (train it before
        use — `memory build` pretrains it on a corpus)."""
        cfg = GPTConfig(vocab_size=len(tok.vocab), block_size=block_size,
                        n_layer=n_layer, n_head=n_head, n_embd=n_embd)
        torch.manual_seed(seed)
        return cls(GPT(cfg).eval(), tok)

    # ------------------------------------------------------------- the store
    def __len__(self):
        return len(self.entries)

    def num_params(self):
        return self.model.num_params()

    @torch.no_grad()
    def embed(self, text):
        """Retrieval vector of `text`: the model's final hidden states,
        mean-pooled over tokens, L2-normalized. no_grad: retrieval never
        trains."""
        ids = self.tok.encode(text.strip())
        if not ids:
            ids = [0]
        x = torch.tensor([ids[-self.model.cfg.block_size:]], dtype=torch.long)
        _, _, h = self.model(x, return_hiddens=True)      # (1, T, n_embd)
        return torch.nn.functional.normalize(h.mean(dim=1)[0], dim=0)

    # ------------------------------------------------------- lexical index
    _TOKEN = re.compile(r"[A-Za-z0-9]+")

    @classmethod
    def _tokens(cls, text):
        return [t.lower() for t in cls._TOKEN.findall(text) if len(t) > 1]

    def _build_lex(self):
        """Inverted index over fact words (lowercased, alphanumeric)."""
        index = {}
        n = len(self.entries)
        lens = []
        for i, e in enumerate(self.entries):
            toks = self._tokens(e["text"])
            lens.append(len(toks))
            tfs = {}
            for t in toks:
                tfs[t] = tfs.get(t, 0) + 1
            for t, tf in tfs.items():
                index.setdefault(t, []).append((i, tf))
        self._lex_index = index
        self._lex_n = n
        self._lex_lens = lens
        self._lex_avglen = (sum(lens) / n) if n else 1.0
        self._lex_dirty = False

    def _lex_scores(self, qt):
        """BM25-style score per fact index, keyed by query token overlap.
        Robust where cosine collapses (weak embeddings all look alike)."""
        index, n, avglen = self._lex_index, self._lex_n, self._lex_avglen
        k1, b = 1.5, 0.75
        acc = {}
        for t in qt:
            post = index.get(t)
            if not post:
                continue
            df = len(post)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            for i, tf in post:
                dl = self._lex_lens[i]
                denom = tf + k1 * (1 - b + b * dl / avglen)
                acc[i] = acc.get(i, 0.0) + idf * tf * (k1 + 1) / denom
        return acc

    def _make_opt(self, lr):
        decay = [p for p in self.model.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.model.parameters() if p.dim() < 2]
        self.opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.1},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95))

    # ------------------------------------------------------------ continuous
    def learn(self, text, steps=5, lr=1e-3, refresh_limit=256):
        """Store a fact AND keep training: a few AdamW steps on the new text
        so the small model adapts (this is the 'trains continuously' part).

        After training, the index is re-embedded with the fresh weights so
        retrieval stays consistent (small memories: always; large ones: use
        train_more() / `memory train` to refresh). Returns the last loss
        (None if the text was too short to train on).
        """
        text = text.strip()
        if not text:
            return None
        ids = self.tok.encode(text)
        loss = None
        if len(ids) >= 2 and steps > 0:
            # keep the text within the model's window (like generate() does)
            chunk = ids[-(self.model.cfg.block_size):]
            x = torch.tensor([chunk[:-1]], dtype=torch.long)
            y = torch.tensor([chunk[1:]], dtype=torch.long)
            if self.opt is None:
                self._make_opt(lr)
            self.model.train()
            for _ in range(steps):
                self.opt.zero_grad(set_to_none=True)
                _, loss = self.model(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
            self.model.eval()
            self.stats["learn_steps"] += steps
        self._store(text)
        if len(self.entries) <= refresh_limit:
            self._reembed_all()           # weights moved -> refresh the index
        return loss.item() if loss is not None else None

    def _store(self, text):
        for e in self.entries:                    # exact dedupe
            if e["text"] == text:
                e["emb"] = self.embed(text)       # re-embed with fresh weights
                return
        self.entries.append({"text": text, "emb": self.embed(text)})
        self.stats["facts"] = len(self.entries)
        self._lex_dirty = True                    # new fact -> rebuild index

    def train_more(self, epochs=1, batch_size=8, lr=3e-4, seed=0, max_steps=200):
        """Continuous refresh: re-train the small model over ALL stored memory
        (a few epochs of GPT windows). Returns per-step losses."""
        texts = [e["text"] for e in self.entries if e["text"]]
        if not texts:
            return []
        ids = self.tok.encode("\n".join(texts) + "\n")
        bs = self.model.cfg.block_size
        if len(ids) <= 1:
            return []
        if self.opt is None:
            self._make_opt(lr)
        rng = random.Random(seed)
        losses = []
        self.model.train()
        if len(ids) > bs + 1:
            windowed = True               # sample windows like train_gpt
            n_avail = len(ids) - bs
        else:
            windowed = False              # tiny memory: one full-sequence chunk
            n_avail = 1
        for _ in range(epochs):
            n = min(max_steps, n_avail)   # cap per-epoch steps
            for _ in range(n):
                if windowed:
                    i = rng.randint(0, len(ids) - bs - 1)
                    x = torch.tensor([ids[i:i + bs]], dtype=torch.long)
                    y = torch.tensor([ids[i + 1:i + bs + 1]], dtype=torch.long)
                else:
                    x = torch.tensor([ids[:-1]], dtype=torch.long)
                    y = torch.tensor([ids[1:]], dtype=torch.long)
                self.opt.zero_grad(set_to_none=True)
                _, loss = self.model(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                losses.append(loss.item())
        self.model.eval()
        self.stats["learn_steps"] += len(losses)
        self._reembed_all()                       # weights moved -> refresh index
        return losses

    def _reembed_all(self):
        for e in self.entries:
            e["emb"] = self.embed(e["text"])
        self._lex_dirty = True                # texts may have changed

    # --------------------------------------------------------------- recall
    @torch.no_grad()
    def recall(self, query, k=3):
        """Top-k stored facts by BM25 lexical relevance (cosine fallback).

        Returns (text, score) with score in [0,1) so threshold semantics stay
        meaningful. Lexical ranking is the reliable path: the small model's
        mean-pooled embeddings are weak, so pure cosine collapses (everything
        scores ~0.9)."""
        if not self.entries:
            return []
        if self._lex_dirty or self._lex_index is None:
            self._build_lex()
        qt = self._tokens(query)
        if qt:
            acc = self._lex_scores(qt)
            scored = [(acc.get(i, 0.0), e["text"])
                      for i, e in enumerate(self.entries)]
        else:                                   # no usable words -> cosine
            q = self.embed(query)
            scored = [((e["emb"] @ q).item(), e["text"])
                      for e in self.entries]
        scored.sort(key=lambda t: t[0], reverse=True)
        return [(text, 1.0 - 1.0 / (1.0 + max(s, 0.0)))
                for s, text in scored[:k]]

    def answer(self, query, threshold=0.5, k=1):
        """The memory's answer: best fact if it is similar enough, else None.
        This is the 'ask the memory' contract the main brain uses."""
        hits = self.recall(query, k=k)
        if hits and hits[0][1] >= threshold:
            return hits[0]
        return None

    # ----------------------------------------------------------- generation
    @torch.no_grad()
    def speak(self, seed, max_new_tokens=60, temperature=0.8, top_k=40):
        """The memory brain speaks: continue `seed` with its small model."""
        ids = self.tok.encode(seed)
        if not ids:
            ids = [0]
        out = self.model.generate(ids, max_new_tokens,
                                  temperature=temperature, top_k=top_k or None)
        return self.tok.decode(out[len(ids):]).strip()

    # ----------------------------------------------------------- persistence
    def save(self, path):
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "model": {k: v.detach().cpu().clone()
                      for k, v in self.model.state_dict().items()},
            "config": vars(self.model.cfg),
            "tokenizer": self.tok.to_dict(),      # embedded: checkpoint is portable
            "entries": [{"text": e["text"], "emb": e["emb"].detach().cpu().clone()}
                        for e in self.entries],
            "stats": dict(self.stats),
        }, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        cfg = GPTConfig(**{k: v for k, v in ck["config"].items()
                           if k in GPTConfig.__dataclass_fields__})
        model = GPT(cfg)
        model.load_state_dict(ck["model"])
        model.eval()
        tok = BPETokenizer().from_dict(ck["tokenizer"])
        return cls(model, tok,
                   entries=[{"text": e["text"], "emb": e["emb"]}
                            for e in ck["entries"]],
                   stats=ck.get("stats"))