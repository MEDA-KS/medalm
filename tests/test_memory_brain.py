"""Tests for the Memory Brain (brain/model/memory_brain.py) and the
low-confidence gate it feeds (gpt_model.mean_top1_prob).

Run with: pytest tests/test_memory_brain.py
"""

import os
import tempfile

import torch

from brain.model.gpt_model import GPT, GPTConfig, mean_top1_prob
from brain.model.memory_brain import MemoryBrain
from brain.model.tokenizer_bpe import BPETokenizer
from brain.train.train_memory import index_corpus

CORPUS = ("the cat sat on the mat and the cat saw the rat. "
          "the dog barked at the cat all day long. " * 5)


def make_tokenizer():
    return BPETokenizer().train(CORPUS, vocab_size=300)


def pretrain(mb, steps=80, seed=5):
    """A short GPT warm-up on the corpus, like `memory build` does at
    real size. Needed so the retrieval space is learned, not random."""
    torch.manual_seed(seed)
    ids_all = mb.tok.encode(CORPUS)
    seq = torch.tensor([ids_all], dtype=torch.long)
    opt = torch.optim.AdamW(mb.model.parameters(), lr=5e-3)
    bs = mb.model.cfg.block_size
    mb.model.train()
    for _ in range(steps):
        i = torch.randint(0, len(ids_all) - bs - 1, (1,)).item()
        x = seq[:, i:i + bs]
        y = seq[:, i + 1:i + bs + 1]
        opt.zero_grad(set_to_none=True)
        _, loss = mb.model(x, y)
        loss.backward()
        opt.step()
    mb.model.eval()
    return mb


def tiny_memory(**kw):
    tok = make_tokenizer()
    defaults = dict(n_layer=1, n_head=2, n_embd=32, block_size=64)
    defaults.update(kw)
    return pretrain(MemoryBrain.new(tok, **defaults))


# ----------------------------------------------------------------------
# The store: learn -> recall
# ----------------------------------------------------------------------
def test_learn_then_recall_exact_fact():
    mb = tiny_memory()
    mb.learn("Paris is the capital of France.")
    hits = mb.recall("what is the capital of France?", k=3)
    assert hits and hits[0][0] == "Paris is the capital of France."
    assert hits[0][1] > 0.5        # near-duplicate query scores high


def test_recall_ranks_relevant_fact_first():
    mb = tiny_memory()
    mb.learn("Dogs bark loudly at night.")
    mb.learn("The capital of France is Paris.")
    hits = mb.recall("capital of France", k=3)
    assert hits[0][0] == "The capital of France is Paris."
    assert hits[0][1] > hits[1][1]


def test_answer_respects_threshold():
    mb = tiny_memory()
    mb.learn("Paris is the capital of France.")
    hit = mb.answer("what is the capital of France?", threshold=0.5)
    assert hit is not None and hit[0].startswith("Paris")
    assert mb.answer("quantum chromodynamics", threshold=0.9) is None


def test_learn_deduplicates_exact_text():
    mb = tiny_memory()
    mb.learn("Eiffel Tower is in Paris.")
    mb.learn("Eiffel Tower is in Paris.")
    assert len(mb) == 1


# ----------------------------------------------------------------------
# Continuous training: the small model keeps learning
# ----------------------------------------------------------------------
def test_learn_runs_gradient_steps_and_lowers_loss():
    mb = tiny_memory()
    fact = "The capital of France is Paris."
    ids = mb.tok.encode(fact)
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)
    mb.model.eval()
    with torch.no_grad():
        before = mb.model(x, y)[1].item()
    final_loss = mb.learn(fact, steps=10, lr=5e-3)
    with torch.no_grad():
        after = mb.model(x, y)[1].item()
    assert final_loss is not None
    assert after < before               # learning really happened
    assert mb.stats["learn_steps"] == 10


def test_train_more_refreshes_all_memory():
    mb = tiny_memory()
    for t in ["the cat sat on the mat.", "the dog ran across the field quickly."]:
        mb.learn(t, steps=2, lr=1e-3)
    losses = mb.train_more(epochs=1, lr=3e-3, max_steps=40)
    assert len(losses) > 0
    # after a refresh, retrieval still ranks the same facts
    hits = mb.recall("where did the cat sit?", k=2)
    assert hits[0][0].startswith("the cat sat")


def test_embed_vectors_are_normalized():
    mb = tiny_memory()
    e = mb.embed("some fact to embed")
    assert abs(e.norm().item() - 1.0) < 1e-5


# ----------------------------------------------------------------------
# Persistence: the checkpoint is self-contained
# ----------------------------------------------------------------------
def test_save_load_roundtrip_keeps_memory():
    mb = tiny_memory()
    mb.learn("Paris is the capital of France.", steps=3)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "memory.pt")
        mb.save(path)
        loaded = MemoryBrain.load(path)
        assert len(loaded) == 1
        assert loaded.stats["learn_steps"] == 3
        assert loaded.tok.decode(loaded.tok.encode("capital")) == "capital"
        a = mb.recall("capital of France", k=1)
        b = loaded.recall("capital of France", k=1)
        assert a == b                  # embeddings + weights survived


def test_index_corpus_stores_lines():
    mb = tiny_memory()
    n = index_corpus(mb, "line one fact.\nline two fact.\n\nshort.\n",
                     limit=100)
    assert n == 3
    assert len(mb) == 3


# ----------------------------------------------------------------------
# The confidence gate the chat uses
# ----------------------------------------------------------------------
def test_mean_top1_prob_high_for_known_low_for_unknown():
    tok = make_tokenizer()
    torch.manual_seed(7)
    model = GPT(GPTConfig(vocab_size=len(tok.vocab), block_size=32,
                          n_layer=1, n_head=2, n_embd=32))
    ids_all = tok.encode(CORPUS[:400])
    seq = torch.tensor([ids_all], dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    model.train()
    for _ in range(60):
        i = torch.randint(0, len(ids_all) - 33, (1,)).item()
        x = seq[:, i:i + 32]
        y = seq[:, i + 1:i + 33]
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        opt.step()
    model.eval()

    known = tok.encode("the cat sat on the mat and the cat")
    unsure = tok.encode("xzq vkfwm lpqqd zzjxr wqnf")   # gibberish
    p_known = mean_top1_prob(model, known)
    p_unsure = mean_top1_prob(model, unsure)
    assert 0.0 < p_known <= 1.0
    assert 0.0 < p_unsure <= 1.0
    assert p_known > p_unsure, f"known {p_known:.3f} should beat gibberish {p_unsure:.3f}"


def test_mean_top1_prob_handles_window_overflow():
    tok = make_tokenizer()
    torch.manual_seed(7)
    model = GPT(GPTConfig(vocab_size=len(tok.vocab), block_size=8,
                          n_layer=1, n_head=2, n_embd=32))
    ids = tok.encode("a long sequence " * 10)      # longer than block_size
    # generated region starts beyond the sliding window -> nothing measurable
    p = mean_top1_prob(model, ids, start=len(ids) - 1)
    assert p == 1.0                                # assume known, don't spam memory
    p2 = mean_top1_prob(model, ids, start=0)
    assert 0.0 <= p2 <= 1.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"  ok  {name}")
    print("All memory-brain tests passed.")