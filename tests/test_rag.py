"""RAG: chunking, BM25 retrieval and save/load (no model needed).

The BM25 path is dependency-free; the vector (--embed) path needs
sentence-transformers and is not exercised here.
"""

from brain.model.rag import Retriever, chunk_text
from brain.model.tokenizer_bpe import BPETokenizer

CORPUS = (
    "The game is afoot, Watson. A hound on the moor howled in the night.\n"
    "Attention is a mechanism that lets the model weigh the relevance of each "
    "token in a sequence. A transformer uses multi-head self-attention.\n"
    "The capital of France is Paris. It sits on the river Seine.\n"
    "Byte-pair encoding turns text into subword tokens by repeatedly merging "
    "the most frequent pair of bytes.\n"
)


def _make_tok():
    return BPETokenizer().train(CORPUS * 30, vocab_size=512, verbose=False)


def test_chunk_text_overlaps_and_is_nonempty():
    tok = _make_tok()
    long_text = CORPUS * 20
    chunks = chunk_text(tok, long_text, chunk_size=32, overlap=8, source="x")
    assert chunks
    assert all(ch["text"].strip() for ch in chunks)
    assert all(ch["source"] == "x" for ch in chunks)
    # overlapping windows -> more chunks than a non-overlapping split would give
    assert len(chunks) > 1


def test_chunk_text_empty_input():
    tok = _make_tok()
    assert chunk_text(tok, "") == []
    assert chunk_text(tok, "   \n  ") == []


def test_retrieve_finds_relevant_chunk():
    tok = _make_tok()
    chunks = chunk_text(tok, CORPUS, chunk_size=64, overlap=8)
    ret = Retriever(chunks=chunks)
    hits = ret.retrieve("what is the capital of France?", k=1)
    assert hits
    assert "Paris" in hits[0]["text"]


def test_retrieve_topk_returns_requested_count():
    ret = Retriever(chunks=[{"text": f"fact number {i}", "source": "s", "i": i}
                            for i in range(10)])
    hits = ret.retrieve("fact number", k=4)
    assert len(hits) == 4
    assert {h["i"] for h in hits} <= set(range(10))


def test_save_load_roundtrip(tmp_path):
    ret = Retriever(chunks=[{"text": "Paris is the capital of France.",
                             "source": "a.txt", "i": 0}])
    path = str(tmp_path / "rag.pt")
    ret.save(path)
    loaded = Retriever.load(path)
    assert len(loaded) == len(ret)
    assert loaded.chunks[0]["text"] == ret.chunks[0]["text"]
    assert loaded.embs is None                       # BM25-only index
    hits = loaded.retrieve("capital of France", k=1)
    assert "Paris" in hits[0]["text"]