"""rag.py — retrieval-augmented generation for the language brain.

Knowledge lives OUTSIDE the model: chunk documents once, then for each
question retrieve the relevant chunks and let the brain answer from them
instead of from its (frozen, forgetful) weights. This is the generalisation
of the memory brain — same idea, but it retrieves PASSAGES and feeds them
into the prompt, rather than a single fact on low-confidence.

Pipeline (the classic five parts, kept dependency-free for a laptop):

  1. CHUNK    chunk_text() — split text into overlapping token windows
              (uses the brain's own BPE tokenizer, so chunks match the
              model's context size).
  2. EMBED    optional. Default is OFF: BM25 lexical retrieval, which is
              honest and reliable at small scale (the small model's own
              embeddings collapse, so we don't pretend). load_embedder()
              turns on a real SentenceTransformer (semantic) index.
  3. STORE    Retriever — an inverted BM25 index (plus, optionally, a
              vector index). Persisted with torch.save.
  4. RETRIEVE retrieve() — top-k chunks for a question.
  5. AUGMENT  RAG.answer() — stuff the chunks into a "Context: … Q: … A:"
              prompt and generate with the main brain.

The default (BM25) path needs no new dependencies. The --embed vector path
needs `pip install sentence-transformers`.

Use it through the CLI (brain/view/rag_chat.py):

    python -m brain rag index docs/*.txt --out data/rag_index.pt --tok data/gpt_v2_tok.json
    python -m brain rag ask "what is attention?" --index data/rag_index.pt --brain data/gpt_v2_ft.pt
    python -m brain rag chat --index data/rag_index.pt --brain data/gpt_v2_ft.pt
"""

import os
import re

import torch

from brain.model.tokenizer_bpe import BPETokenizer

# sentence-transformers is optional (only for --embed); imported lazily so
# the BM25 default works with zero extra dependencies.
_EMBED_MODEL = "all-MiniLM-L6-v2"


class _SentenceEmbedder:
    """Thin wrapper so the retriever can treat the embedder as a callable
    texts -> (N, d) tensor, with a .name() for saving."""

    def __init__(self, name=_EMBED_MODEL):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit(
                "vector retrieval needs `sentence-transformers`:\n"
                "    pip install sentence-transformers\n"
                "or drop --embed to use the BM25 index.")
        self.model = SentenceTransformer(name)
        self.name = name

    def __call__(self, texts):
        return torch.tensor(
            self.model.encode(list(texts), normalize_embeddings=True))


def load_embedder(name=None):
    """Return a texts -> normalized-vector callable, or None for BM25-only."""
    if not name:
        return None
    return _SentenceEmbedder(name)


# ------------------------------------------------------------------- chunk
def chunk_text(tok, text, chunk_size=256, overlap=32, source=""):
    """Split `text` into overlapping token windows (BPE ids), decoded back to
    text so a chunk is a human-readable passage. Windows are measured in the
    brain's own tokens, so a chunk fits comfortably in the model's context.
    Returns [{"text", "source", "i"}]."""
    text = text.strip()
    if not text:
        return []
    ids = tok.encode(text)
    if not ids:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    start = 0
    n = len(ids)
    while start < n:
        end = min(start + chunk_size, n)
        piece = tok.decode(ids[start:end]).strip()
        if piece:
            chunks.append({"text": piece, "source": source, "i": start})
        if end == n:
            break                    # no overlapping sliver past the end
        start += step
    return chunks


def build_chunks(files, tok, chunk_size=256, overlap=32):
    """chunk_text() over several files; {source} is the file path."""
    chunks = []
    for f in files:
        with open(f, encoding="utf-8", errors="replace") as fh:
            chunks.extend(chunk_text(tok, fh.read(), chunk_size, overlap,
                                     source=f))
    return chunks


# ----------------------------------------------------------------- retriever
class Retriever:
    """A BM25 (default) or vector (optional) index over text chunks.

    BM25 is the reliable default: it ranks by keyword overlap, which is exact
    where weak sentence embeddings collapse to near-1 cosine. Pass an embed_fn
    (from load_embedder) both at build and query time to use semantic search.
    """

    _TOKEN = re.compile(r"[A-Za-z0-9]+")

    def __init__(self, chunks=None, embs=None, embed_model=None):
        self.chunks = list(chunks) if chunks else []
        self.embs = embs                     # (N, d) tensor or None
        self.embed_model = embed_model       # name, for reload messages
        self._lex = None                     # lazy BM25 inverted index
        self._lex_n = 0
        self._lex_lens = []
        self._lex_avglen = 1.0
        self._lex_dirty = True

    def __len__(self):
        return len(self.chunks)

    @classmethod
    def _tokens(cls, text):
        return [t.lower() for t in cls._TOKEN.findall(text) if len(t) > 1]

    def _build_lex(self):
        index = {}
        lens = []
        for i, ch in enumerate(self.chunks):
            toks = self._tokens(ch["text"])
            lens.append(len(toks))
            tfs = {}
            for t in toks:
                tfs[t] = tfs.get(t, 0) + 1
            for t, tf in tfs.items():
                index.setdefault(t, []).append((i, tf))
        self._lex = index
        self._lex_n = len(self.chunks)
        self._lex_lens = lens
        self._lex_avglen = (sum(lens) / len(self.chunks)) if self.chunks else 1.0
        self._lex_dirty = False

    def _lex_scores(self, qt):
        k1, b = 1.5, 0.75
        acc = {}
        for t in qt:
            post = self._lex.get(t)
            if not post:
                continue
            df = len(post)
            idf = 1.0 + (self._lex_n - df + 0.5) / (df + 0.5)
            for i, tf in post:
                dl = self._lex_lens[i] or 1
                denom = tf + k1 * (1 - b + b * dl / (self._lex_avglen or 1.0))
                acc[i] = acc.get(i, 0.0) + idf * tf * (k1 + 1) / denom
        return acc

    def retrieve(self, query, k=3, embed_fn=None):
        """Top-k chunks for `query`, each {"text", "source", "i", "score"}.

        With embed_fn + a stored vector index -> cosine similarity; otherwise
        BM25. Scores are for ranking/display only (BM25 scores are unbounded;
        cosine is in [-1,1])."""
        out = []
        n = len(self.chunks)
        if not n:
            return out

        if self.embs is not None:
            if embed_fn is None:
                raise ValueError("this index is vector (built with --embed); "
                                 "pass the same embedder to query it")
            q = torch.nn.functional.normalize(embed_fn([query]), dim=-1)
            sims = self.embs @ q[0]                      # (N,)
            top = sims.topk(min(k, n))
            for score, i in zip(top.values.tolist(), top.indices.tolist()):
                ch = self.chunks[i]
                out.append({"text": ch["text"], "source": ch["source"],
                            "i": i, "score": float(score)})
            return out

        if self._lex_dirty or self._lex is None:
            self._build_lex()
        qt = self._tokens(query)
        if not qt:                                   # no usable words -> first k
            return [{"text": self.chunks[i]["text"], "source": self.chunks[i]["source"],
                     "i": i, "score": 0.0} for i in range(min(k, n))]
        ranked = sorted(self._lex_scores(qt).items(),
                        key=lambda kv: kv[1], reverse=True)
        for i, score in ranked[:k]:
            ch = self.chunks[i]
            out.append({"text": ch["text"], "source": ch["source"],
                        "i": i, "score": float(score)})
        return out

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "chunks": self.chunks,
            "embs": self.embs.detach().cpu() if self.embs is not None else None,
            "embed_model": self.embed_model,
        }, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        return cls(chunks=ck.get("chunks", []), embs=ck.get("embs"),
                   embed_model=ck.get("embed_model"))


# --------------------------------------------------------------------- RAG
class RAG:
    """Retrieve + augment + generate: the whole loop around a trained brain.

    model/tok come from brain.view.chat_gpt.load_checkpoint; the retriever is
    a Retriever. ask() returns (answer, hits) so you can show the sources the
    answer is grounded in."""

    def __init__(self, model, tok, retriever, embed_fn=None):
        self.model = model
        self.tok = tok
        self.retriever = retriever
        self.embed_fn = embed_fn

    def answer(self, question, k=3, max_new=120, temperature=0.8, top_k=40):
        question = question.strip()
        hits = self.retriever.retrieve(question, k=k, embed_fn=self.embed_fn)
        if hits:
            ctx = "\n".join(f"[{j + 1}] {h['text']}"
                            for j, h in enumerate(hits))
            prompt = f"Context:\n{ctx}\n\nQ: {question}\nA: "
        else:
            prompt = f"Q: {question}\nA: "          # nothing relevant -> plain Q/A
        seed = self.tok.encode(prompt)
        ids = self.model.generate(seed, max_new, temperature=temperature,
                                  top_k=top_k or None)
        ans = self.tok.decode(ids[len(seed):]).strip()
        ans = ans.split("\nQ:")[0].strip()          # stop at a fresh turn
        return ans, hits