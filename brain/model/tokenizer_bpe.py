"""tokenizer_bpe.py — byte-level BPE tokenizer (GPT-2 style), pure Python.

The step that separates your character-level toy from a real LLM: instead of
predicting one character at a time, the model predicts sub-word tokens.

  tok = BPETokenizer()
  tok.train(open('corpus.txt', encoding='utf-8').read(), vocab_size=4096)
  tok.save('data/gpt_tokenizer.json')

  ids   = tok.encode("The game is afoot, Watson.")
  text  = tok.decode(ids)          # exact round-trip, byte-for-byte

Train it once per corpus; save/load it so training and chatting share one
vocabulary. decode() is always lossless.
"""

import json
import re
from collections import Counter

BASE_VOCAB = 256  # every token id starts as a single byte; merges add ids >= 256

# GPT-2 style pre-tokenization: optional leading whitespace + a non-space run,
# or a pure whitespace run. Encoding is done per chunk, so a merge never
# crosses a whitespace boundary (same design as the original GPT-2 tokenizer)
# and each chunk is tiny -> ~100x faster than encoding the whole stream as
# one list. decode() stays lossless because tokens never span chunks.
_CHUNK_RE = re.compile(r"\s*\S+|\s+")


class BPETokenizer:
    def __init__(self):
        self.merges = {}                        # (a, b) int pair -> merged id
        self.vocab = {i: bytes([i]) for i in range(BASE_VOCAB)}
        self.max_id = BASE_VOCAB - 1

    # ------------------------------------------------------------------ train
    def train(self, text, vocab_size, min_freq=2, verbose=True):
        """Learn BPE merges on `text`. vocab_size is the final token count."""
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - BASE_VOCAB
        if num_merges <= 0:
            raise ValueError("vocab_size must be > 256")
        for i in range(num_merges):
            stats = Counter(zip(ids[:-1], ids[1:]))
            if not stats:
                break
            (a, b), count = max(stats.items(), key=lambda kv: kv[1])
            if count < min_freq:
                if verbose:
                    print(f"Stopped at {i} merges (best pair freq "
                          f"{count} < min_freq {min_freq})")
                break
            new_id = BASE_VOCAB + i
            self.max_id = new_id
            self.merges[(a, b)] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            # one pass replacing every occurrence of the winning pair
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
            if verbose and (i + 1) % 500 == 0:
                print(f"  merge {i + 1}/{num_merges}  {a,b} -> {new_id} "
                      f"(freq {count})")
        if verbose:
            print(f"trained {len(self.merges)} merges, "
                  f"final vocab {len(self.vocab)} tokens")
        return self

    # ----------------------------------------------------------------- encode
    def encode(self, text):
        """Text -> list of token ids (bytes -> merges).

        Chunked like GPT-2 (whitespace-separated), so merges never cross a
        whitespace boundary; a single word/sentence encodes exactly as before.
        """
        ids = []
        for chunk in _CHUNK_RE.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def _encode_chunk(self, chunk):
        """Encode one small chunk (no internal whitespace boundaries)."""
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            stats = Counter(zip(ids[:-1], ids[1:]))
            # the lowest-rank (earliest-created) pair that actually occurs
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            a, b = pair
            new_id = self.merges[pair]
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

    # ----------------------------------------------------------------- decode
    def decode(self, ids):
        """Token ids -> text. Lossless: decode(encode(t)) == t."""
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    # ------------------------------------------------------------ persistence
    def to_dict(self):
        return {
            "merges": {f"{a} {b}": m for (a, b), m in self.merges.items()},
            "max_id": self.max_id,
        }

    def from_dict(self, data):
        self.merges = {tuple(map(int, k.split())): int(m)
                       for k, m in data["merges"].items()}
        self.max_id = int(data["max_id"])
        self.vocab = {i: bytes([i]) for i in range(BASE_VOCAB)}
        for (a, b), m in self.merges.items():
            self.vocab[m] = self.vocab[a] + self.vocab[b]
        return self

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    def load(self, path):
        with open(path, encoding="utf-8") as f:
            return self.from_dict(json.load(f))


def _roundtrip_check(tok, text):
    ids = tok.encode(text)
    assert tok.decode(ids) == text, "round-trip failed!"
    return ids


if __name__ == "__main__":
    import sys
    corpus = "The game is afoot, Watson. The game is afoot once more!"
    tok = BPETokenizer().train(corpus, vocab_size=512, verbose=False)
    for phrase in ["The game", "afoot, Watson", "once more!"]:
        ids = _roundtrip_check(tok, phrase)
        print(f"{phrase!r} -> {ids} -> {tok.decode(ids)!r}")
    print("self-test OK")