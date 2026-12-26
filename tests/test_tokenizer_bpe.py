"""BPE tokenizer: lossless round-trip and chunked-encode correctness.

The encoder pre-tokenizes on whitespace (GPT-2 style) so merges never cross
a whitespace boundary; a single whitespace-free string must tokenize exactly
as the naive whole-stream algorithm does, and decode(encode(x)) == x must
hold for arbitrary text.
"""

import random
import re

from brain.model.tokenizer_bpe import BPETokenizer

CORPUS = (
    "The game is afoot, Watson. The game is afoot once more!\n"
    "Elementary, my dear Watson. A hound, a hound on the moor.\n"
    "221B Baker Street, London. Curiouser and curiouser, said Alice.\n"
    "It was the best of times, it was the worst of times.\n"
)


def _naive_encode(tok, text):
    """The reference whole-stream BPE encoder."""
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        from collections import Counter
        stats = Counter(zip(ids[:-1], ids[1:]))
        pair = min(stats, key=lambda p: tok.merges.get(p, float("inf")))
        if pair not in tok.merges:
            break
        a, b = pair
        new_id = tok.merges[pair]
        merged = []
        j, n = 0, len(ids)
        while j < n:
            if j < n - 1 and ids[j] == a and ids[j + 1] == b:
                merged.append(new_id)
                j += 2
            else:
                merged.append(ids[j])
                j += 1
        ids = merged
    return ids


def _make_tok():
    tok = BPETokenizer().train(CORPUS * 40, vocab_size=512)
    return tok


def test_roundtrip_lossless():
    tok = _make_tok()
    text = CORPUS * 10
    assert tok.decode(tok.encode(text)) == text


def test_roundtrip_random_slices():
    tok = _make_tok()
    text = (CORPUS * 50) + "caf\u00e9 \u00fcber \ud83d\ude00 emoji mix"
    rng = random.Random(42)
    for _ in range(10):
        start = rng.randrange(0, len(text) - 200)
        s = text[start:start + rng.randrange(50, 200)]
        assert tok.decode(tok.encode(s)) == s


def test_whitespace_free_equals_naive():
    tok = _make_tok()
    words = [w for w in re.findall(r"\S+", CORPUS * 20)]
    for w in words:
        assert tok.encode(w) == _naive_encode(tok, w)


def test_multibyte_utf8():
    tok = _make_tok()
    text = "\u4f60\u597d world \u00fcber alles"
    assert tok.decode(tok.encode(text)) == text


def test_empty_and_whitespace_only():
    tok = _make_tok()
    assert tok.encode("") == []
    for s in (" ", "\n\n", "   \t  "):
        assert tok.decode(tok.encode(s)) == s


def test_save_load_roundtrip(tmp_path):
    tok = _make_tok()
    path = str(tmp_path / "tok.json")
    tok.save(path)
    loaded = BPETokenizer().load(path)
    text = CORPUS * 5
    assert loaded.decode(loaded.encode(text)) == text
    assert loaded.encode(text) == tok.encode(text)
