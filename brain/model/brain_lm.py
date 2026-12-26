"""LanguageBrain — Brain's language skill, upgraded.

Step 2: learned embeddings + real amounts of text.

An embedding is a learned vector for each character. Instead of a
one-hot spike ("a" = one switch turned on), each character becomes a
small vector of numbers that the network adjusts during training —
characters that behave alike end up close together. Every real LLM
starts with embeddings; that is how the model turns meaning into
numbers.

Training is batched (mini-batch gradient descent), so this version
can learn from a whole book in minutes instead of hours.

Roadmap:
  1. next-character prediction      ✅
  2. embeddings + lots of text      ✅  <-- you are here
  3. attention (transformers)       ⬜
  4. scale                          ⬜

Run lm_demo.py to watch it learn a whole book.
"""

import numpy as np


def normalize(text):
    """Lowercase, keep letters/digits/plain punctuation, drop the rest."""
    text = text.lower()
    keep = set("abcdefghijklmnopqrstuvwxyz0123456789 .,!?;:'\"-")
    return "".join(c if c in keep else " " for c in text)


class LanguageBrain:
    """A small next-character predictor with learned embeddings.

    vocab:      the set of characters it knows (any iterable of chars)
    window:     how many previous characters it may look at
    embed:      numbers per character in the embedding vector
    hidden:     neurons in its hidden layer
    batch_size: characters learned from in one step
    """

    def __init__(self, vocab, window=8, embed=16, hidden=128,
                 learning_rate=0.05, batch_size=256, seed=None):
        if seed is not None:
            np.random.seed(seed)
        # Derive the vocabulary from the normalized text, so characters
        # the brain never sees during training never pollute its output.
        self.vocab = sorted(set(self._normalize(vocab)))
        self.char_to_id = {c: i for i, c in enumerate(self.vocab)}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        self.vocab_size = len(self.vocab)
        self.window = window
        self.embed = embed
        self.learning_rate = learning_rate
        self.batch_size = batch_size

        in_size = window * embed
        scale = np.sqrt(2.0 / in_size)
        self.embeddings = np.random.randn(self.vocab_size, embed) * 0.5
        self.w1 = np.random.randn(hidden, in_size) * scale
        self.b1 = np.zeros(hidden)
        self.w2 = np.random.randn(self.vocab_size, hidden) * np.sqrt(2.0 / hidden)
        self.b2 = np.zeros(self.vocab_size)

    # ------------------------------------------------------------------
    # Text plumbing
    # ------------------------------------------------------------------
    _normalize = staticmethod(normalize)

    def _to_ids(self, text):
        return [self.char_to_id[c] for c in text if c in self.char_to_id]

    # ------------------------------------------------------------------
    # Forward pass (one batch)
    # ------------------------------------------------------------------
    def _forward_batch(self, x_ids):
        """x_ids: (B, window) ids -> (B, vocab) probabilities."""
        B = len(x_ids)
        X = self.embeddings[x_ids].reshape(B, self.window * self.embed)
        H = np.tanh(X @ self.w1.T + self.b1)
        Z = H @ self.w2.T + self.b2
        e = np.exp(Z - Z.max(axis=1, keepdims=True))
        return H, e / e.sum(axis=1, keepdims=True)

    def _forward_ids(self, ids):
        """Single sample -> (vocab,) probabilities."""
        _, p = self._forward_batch(np.array(ids)[None, :])
        return p[0]

    # ------------------------------------------------------------------
    # The core LLM skill: predict the next character
    # ------------------------------------------------------------------
    def predict_next(self, window_text):
        """Probability of every character after window_text."""
        ids = self._to_ids(self._normalize(window_text))
        if not ids:
            ids = [0] * self.window
        elif len(ids) < self.window:
            ids = [ids[0]] * (self.window - len(ids)) + ids
        p = self._forward_ids(ids[-self.window:])
        return {self.id_to_char[i]: float(p[i]) for i in range(self.vocab_size)}

    # ------------------------------------------------------------------
    # Learning: mini-batch gradient descent on cross-entropy
    # ------------------------------------------------------------------
    def _train_batch(self, x_ids, targets):
        """One step of gradient descent. Returns the batch loss."""
        B = len(targets)
        H, P = self._forward_batch(x_ids)
        loss = -np.log(P[np.arange(B), targets] + 1e-12).mean()

        # Backpropagation through softmax + tanh + embedding lookup
        dZ = P
        dZ[np.arange(B), targets] -= 1.0
        dZ /= B
        dW2 = dZ.T @ H
        db2 = dZ.sum(axis=0)
        dH = dZ @ self.w2
        dZ1 = dH * (1.0 - H ** 2)                 # tanh'
        dW1 = dZ1.T @ self.embeddings[x_ids].reshape(B, self.window * self.embed)
        db1 = dZ1.sum(axis=0)
        dX = dZ1 @ self.w1
        dE = np.zeros_like(self.embeddings)
        for p in range(self.window):
            np.add.at(dE, x_ids[:, p], dX[:, p * self.embed:(p + 1) * self.embed])

        self.w2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.w1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
        self.embeddings -= self.learning_rate * dE
        return loss

    def _val_loss(self, ids, positions):
        """Average cross-entropy on held-out positions — no weight updates."""
        total, count = 0.0, 0
        for start in range(0, len(positions), self.batch_size):
            batch = positions[start:start + self.batch_size]
            x_ids = np.array(
                [[ids[i - self.window + p] for p in range(self.window)]
                 for i in batch]
            )
            targets = np.array([ids[i] for i in batch])
            _, p = self._forward_batch(x_ids)
            total += -np.log(p[np.arange(len(batch)), targets] + 1e-12).sum()
            count += len(batch)
        return total / count

    def train(self, corpus, epochs=5, verbose=1, report=None,
              validation_split=0.0, validation=None):
        """Teach Brain to predict the next character of corpus.

        Returns the average loss per epoch — watch it fall.
        report(epoch, loss) is called after every epoch, if given.
        """
        ids = self._to_ids(self._normalize(corpus))
        n = len(ids)
        if validation is not None:               # validate on a separate text
            val_ids = self._to_ids(self._normalize(validation))
            split = n
        elif validation_split:                   # or reserve the tail of the corpus
            split = int(n * (1.0 - validation_split))
            val_ids = ids
        else:
            split, val_ids = n, None
        # Training positions sit before the split; validation after it. The
        # characters leading up to the first validation position are context
        # only — never trained on as targets — so nothing leaks.
        positions = list(range(self.window, split - 1))
        if validation is not None:
            # Separate corpus: validate throughout it — fully unseen text.
            val_positions = list(range(self.window, len(val_ids) - 1))
        elif validation_split:
            # Tail of the same corpus: never trained on, so it is unseen.
            val_positions = list(range(max(self.window, split), n - 1))
        else:
            val_positions = []
        losses = []
        val_losses = []
        for epoch in range(1, epochs + 1):
            rng = np.random.default_rng(epoch)     # same shuffle each run
            rng.shuffle(positions)
            total, count = 0.0, 0
            for start in range(0, len(positions), self.batch_size):
                batch = positions[start:start + self.batch_size]
                x_ids = np.array(
                    [[ids[i - self.window + p] for p in range(self.window)]
                     for i in batch]
                )
                targets = np.array([ids[i] for i in batch])
                total += self._train_batch(x_ids, targets) * len(batch)
                count += len(batch)
            losses.append(total / count)

            # Validation: forward passes only — these characters were never
            # trained on, so this is the honest generalization number.
            if val_positions:
                val_loss = self._val_loss(val_ids, val_positions)
            else:
                val_loss = None
            val_losses.append(val_loss)

            if report is not None:
                report(epoch, losses[-1], val_loss)
            if verbose and (epoch == 1 or epoch % verbose == 0 or epoch == epochs):
                if val_loss is not None:
                    print(f"  epoch {epoch:>3}/{epochs}   train {losses[-1]:.4f}   val {val_loss:.4f}")
                else:
                    print(f"  epoch {epoch:>3}/{epochs}   loss {losses[-1]:.4f}")
        self.val_losses = val_losses if val_positions else None
        return losses

    # ------------------------------------------------------------------
    # Checkpoints: save a trained brain, load it back later
    # ------------------------------------------------------------------
    def save(self, path):
        """Save the trained brain to a .npz file."""
        np.savez(
            path,
            vocab="".join(self.vocab),
            window=self.window,
            embed=self.embed,
            hidden=self.w1.shape[0],
            learning_rate=self.learning_rate,
            batch_size=self.batch_size,
            embeddings=self.embeddings,
            w1=self.w1, b1=self.b1,
            w2=self.w2, b2=self.b2,
        )

    @classmethod
    def load(cls, path):
        """Load a brain saved with save()."""
        with np.load(path) as data:
            return cls._from_data(data)

    @classmethod
    def _from_data(cls, data):
        brain = cls(
            str(data["vocab"]),
            window=int(data["window"]),
            embed=int(data["embed"]),
            hidden=int(data["hidden"]),
            learning_rate=float(data["learning_rate"]),
            batch_size=int(data["batch_size"]),
        )
        brain.embeddings = np.asarray(data["embeddings"])
        brain.w1 = np.asarray(data["w1"])
        brain.b1 = np.asarray(data["b1"])
        brain.w2 = np.asarray(data["w2"])
        brain.b2 = np.asarray(data["b2"])
        return brain

    # ------------------------------------------------------------------
    # Talking: generate text one character at a time
    # ------------------------------------------------------------------
    def generate(self, seed, length=200, temperature=0.5):
        """Continue from seed. temperature < 1 = more predictable,
        temperature > 1 = more chaotic."""
        ids = self._to_ids(self._normalize(seed))
        out = list(self._normalize(seed))
        for _ in range(length):
            if not ids:
                ids = [0] * self.window
            elif len(ids) < self.window:
                ids = [ids[0]] * (self.window - len(ids)) + ids
            p = self._forward_ids(ids[-self.window:])
            if temperature <= 0:
                choice = int(np.argmax(p))
            else:
                logits = np.log(p + 1e-12) / temperature
                e = np.exp(logits - logits.max())
                probs = e / e.sum()
                choice = int(np.random.choice(self.vocab_size, p=probs))
            out.append(self.id_to_char[choice])
            ids.append(choice)
        return "".join(out)
