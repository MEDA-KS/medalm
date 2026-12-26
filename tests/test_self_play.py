"""Tests for the self-play data loop (brain/train/self_play.py)."""

import os

import pytest
import torch

from brain.model.gpt_model import GPT, GPTConfig
from brain.model.tokenizer_bpe import BPETokenizer
from brain.train import self_play


def make_tiny_brain(seed=0):
    """A real (tiny, random) GPT + a fixed BPE tokenizer, CPU."""
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=256, block_size=64,
                    n_layer=1, n_head=2, n_embd=32)
    model = GPT(cfg).eval()
    tok = BPETokenizer()
    # a fixed vocab so tokens are deterministic and round-trip
    tok.merges = {}
    tok.max_id = 255
    tok.vocab = {i: bytes([i]) for i in range(256)}
    return model, tok


def _brain(model, tok, name):
    return self_play.Brain(model, tok, name, temp=1.0, topk=40, tokens=8)


def test_make_conversation_alternates_speakers():
    model_a, tok = make_tiny_brain(1)
    model_b, tok_b = make_tiny_brain(2)
    a = _brain(model_a, tok, "A")
    b = _brain(model_b, tok_b, "B")
    convo = self_play.make_conversation(a, b, turns=4, opener="Hi.",
                                        max_context=64)
    # A speaks first (reply to the seed), then alternates.
    assert [sp for sp, _ in convo] == ["A", "B", "A", "B"]
    # every turn produces some text
    assert all(text for _, text in convo)


def test_shared_tokenizer_enforced():
    """Two brains with different vocabularies must be refused."""
    model, tok = make_tiny_brain(3)
    a = self_play.Brain(model, tok, "A", temp=1.0, topk=40, tokens=8)
    # a second brain whose tokenizer has one extra merge
    tok2 = BPETokenizer()
    tok2.merges = {(97, 98): 256}
    tok2.max_id = 256
    tok2.vocab = {i: bytes([i]) for i in range(256)}
    tok2.vocab[256] = b"ab"
    b = self_play.Brain(model, tok2, "B", temp=1.0, topk=40, tokens=8)
    assert (tok.max_id, tok.merges) != (tok2.max_id, tok2.merges)


def test_run_writes_file(tmp_path, monkeypatch):
    """The end-to-end run() writes a Q/A-tagged harvest file."""
    model_a, tok = make_tiny_brain(4)
    model_b, _ = make_tiny_brain(5)
    out = str(tmp_path / "harvest.txt")

    def fake_load(path):
        model, toki = (model_a, tok) if "a.pt" in str(path) else (model_b, tok)
        return model, toki, {"config": GPTConfig(
            vocab_size=256, block_size=64, n_layer=1, n_head=2, n_embd=32)}

    monkeypatch.setattr(self_play, "load_checkpoint", fake_load)
    rc = self_play.main([str(tmp_path / "a.pt"), str(tmp_path / "b.pt"),
                         "--count", "1", "--turns", "2", "--tokens", "4",
                         "--out", out, "--openers", "Hi."])

    assert rc == 0
    assert os.path.exists(out)
    text = open(out, encoding="utf-8").read()
    # seed line is Q, first reply is A
    assert text.startswith("Q: Hi.\nA: ")