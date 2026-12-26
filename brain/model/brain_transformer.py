"""brain_transformer.py — LanguageBrain with real attention.

Step 3: a decoder-only transformer — the architecture behind GPT.

What changes vs LanguageBrain (the MLP):
  * multi-head self-attention: every position can look at every earlier
    position and DECIDE how much weight each one deserves — that is the
    long memory the MLP lacked (it could only glue window of chars to
    one flat vector)
  * positional embeddings so the model knows WHERE each char sits
  * layer norm + residual connections so deeper stacks train stably
  * same text plumbing, same train/val honesty, same save/load format
    family — swap LanguageBrain for TransformerBrain and everything
    keeps working

Everything is hand-written numpy: forward pass, backprop, Adam.
The gradients are checked numerically by test_transformer_brain.py.

Roadmap:
  1. next-character prediction      ✅
  2. embeddings + lots of text      ✅
  3. attention (transformers)       ✅  <-- you are here
  4. scale                          ⬜
"""

import numpy as np

from brain.model.brain_lm import normalize


def softmax(z, axis):
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def gelu(x):
    """GELU, tanh approximation (the one GPT-2 used)."""
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))


def gelu_d(x):
    c = np.sqrt(2.0 / np.pi)
    t = np.tanh(c * (x + 0.044715 * x ** 3))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * c * (1.0 + 3 * 0.044715 * x ** 2)


class TransformerBrain:
    """A small decoder-only transformer for next-character prediction.

    Same public interface as LanguageBrain (predict_next, generate,
    train, save, load), so it drops into chat_brain.py / train_agent.py
    unchanged.
    """

    def __init__(self, vocab, window=32, embed=64, heads=4, layers=2,
                 ff=256, learning_rate=1e-3, batch_size=64, seed=None):
        self.vocab = sorted(set(normalize(vocab)))
        self.char_to_id = {c: i for i, c in enumerate(self.vocab)}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        self.vocab_size = len(self.vocab)
        self.window = window
        self.embed = embed
        self.heads = heads
        self.head_dim = embed // heads
        assert embed % heads == 0, "embed must be divisible by heads"
        self.layers = layers
        self.ff = ff
        self.learning_rate = learning_rate
        self.batch_size = batch_size

        rng = np.random.default_rng(seed)
        def init(*shape):
            return rng.standard_normal(shape) * 0.02

        # Token + positional embeddings (learned, like modern GPTs).
        self.tok_emb = init(self.vocab_size, embed)
        self.pos_emb = init(self.window, embed)

        # Per-layer weights: attention (qkv, out), layer norms, MLP.
        self.w_qkv = [init(embed, 3 * embed) for _ in range(layers)]
        self.b_qkv = [np.zeros(3 * embed) for _ in range(layers)]
        self.w_o = [init(embed, embed) for _ in range(layers)]
        self.b_o = [np.zeros(embed) for _ in range(layers)]
        self.ln1_g = [np.ones(embed) for _ in range(layers)]
        self.ln1_b = [np.zeros(embed) for _ in range(layers)]
        self.ln2_g = [np.ones(embed) for _ in range(layers)]
        self.ln2_b = [np.zeros(embed) for _ in range(layers)]
        self.w_ff1 = [init(embed, ff) for _ in range(layers)]
        self.b_ff1 = [np.zeros(ff) for _ in range(layers)]
        self.w_ff2 = [init(ff, embed) for _ in range(layers)]
        self.b_ff2 = [np.zeros(embed) for _ in range(layers)]

        # Final: layer norm + output projection to the vocabulary.
        self.lnf_g = np.ones(embed)
        self.lnf_b = np.zeros(embed)
        self.w_head = init(embed, self.vocab_size)
        self.b_head = np.zeros(self.vocab_size)

    # ------------------------------------------------------------------
    # Text plumbing
    # ------------------------------------------------------------------
    _normalize = staticmethod(normalize)

    def _to_ids(self, text):
        return [self.char_to_id[c] for c in text if c in self.char_to_id]

    def _pad(self, ids):
        """Left-pad a short id list to self.window for inference."""
        if not ids:
            ids = [0] * self.window
        elif len(ids) < self.window:
            ids = [ids[0]] * (self.window - len(ids)) + ids
        return ids[-self.window:]

    # ------------------------------------------------------------------
    # Building blocks
    # ------------------------------------------------------------------
    @staticmethod
    def _ln(g, b, x):
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        xhat = (x - mu) / np.sqrt(var + 1e-5)
        return xhat * g + b, (xhat, mu, var)

    @staticmethod
    def _ln_bwd(dy, g, b, cache):
        xhat, mu, var = cache
        n = xhat.shape[-1]
        inv = 1.0 / np.sqrt(var + 1e-5)
        dxhat = dy * g
        dvar = (dxhat * xhat).sum(axis=-1, keepdims=True) * (-0.5) * inv ** 2
        dmu = (-inv * dxhat.sum(axis=-1, keepdims=True)
               - dvar * (2.0 / n) * xhat.sum(axis=-1, keepdims=True) * (1.0 / inv))
        dx = dxhat * inv + dvar * (2.0 / n) * (xhat / inv) + dmu / n
        dg = (dy * xhat).sum(axis=(0, 1))
        db = dy.sum(axis=(0, 1))
        return dx, dg, db

    def _attn(self, x):
        """Multi-head causal self-attention on one block of tokens.

        x: (B, T, E) -> y: (B, T, E). Returns both + a cache for bwd.
        """
        B, T, E = x.shape
        H, Dh = self.heads, self.head_dim
        qkv = x @ self.w_qkv[self._li] + self.b_qkv[self._li]
        q, k, v = np.split(qkv, 3, axis=-1)
        def heads(a):
            return a.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        q, k, v = heads(q), heads(k), heads(v)
        s = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(Dh)
        s = s + np.triu(np.full((T, T), -1e9), k=1)      # causal mask
        p = softmax(s, axis=-1)
        o = p @ v
        o_flat = o.transpose(0, 2, 1, 3).reshape(B, T, E)
        y = o_flat @ self.w_o[self._li] + self.b_o[self._li]
        return y, (x, q, k, v, p, o_flat)

    def _attn_bwd(self, dy, cache):
        x, q, k, v, p, o_flat = cache
        B, H, T = p.shape[:3]
        Dh = self.head_dim          # p's last dim is T, not head_dim
        E = self.embed
        do = dy @ self.w_o[self._li].T
        d_w_o = o_flat.reshape(B * T, E).T @ dy.reshape(B * T, E)   # (E, E)
        d_b_o = dy.sum(axis=(0, 1))
        do = do.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        dP = do @ v.transpose(0, 1, 3, 2)
        dv = p.transpose(0, 1, 3, 2) @ do
        ds = p * (dP - (dP * p).sum(axis=-1, keepdims=True))
        dq = (ds @ k) / np.sqrt(Dh)
        dk = (ds.transpose(0, 1, 3, 2) @ q) / np.sqrt(Dh)
        def unhead(a):
            return a.transpose(0, 2, 1, 3).reshape(B, T, E)
        dqkv = np.concatenate([unhead(dq), unhead(dk), unhead(dv)], axis=-1)
        dx = dqkv @ self.w_qkv[self._li].T
        d_w_qkv = x.reshape(B * T, E).T @ dqkv.reshape(B * T, 3 * E)
        d_b_qkv = dqkv.sum(axis=(0, 1))
        return dx, d_w_qkv, d_b_qkv, d_w_o, d_b_o

    def _mlp(self, h):
        g = h @ self.w_ff1[self._li] + self.b_ff1[self._li]
        a = gelu(g)
        y = a @ self.w_ff2[self._li] + self.b_ff2[self._li]
        return y, (h, g, a)

    def _mlp_bwd(self, dy, cache):
        h, g, a = cache
        B, T, E = h.shape
        d_w_ff2 = a.reshape(B * T, self.ff).T @ dy.reshape(B * T, E)
        d_b_ff2 = dy.sum(axis=(0, 1))
        da = dy @ self.w_ff2[self._li].T
        dg = da * gelu_d(g)
        d_w_ff1 = h.reshape(B * T, E).T @ dg.reshape(B * T, self.ff)
        d_b_ff1 = dg.sum(axis=(0, 1))
        dh = dg @ self.w_ff1[self._li].T
        return dh, d_w_ff1, d_b_ff1, d_w_ff2, d_b_ff2

    # ------------------------------------------------------------------
    # Forward / backward over the whole network
    # ------------------------------------------------------------------
    def _forward(self, x_ids):
        """x_ids: (B, T) -> logits (B, T, V) + cache for backward."""
        B, T = x_ids.shape
        E = self.embed
        x = self.tok_emb[x_ids] + self.pos_emb[:T][None, :, :]
        x_emb = x
        layers = []
        for i in range(self.layers):
            self._li = i
            ln1_out, ln1_c = self._ln(self.ln1_g[i], self.ln1_b[i], x)
            attn_out, attn_c = self._attn(ln1_out)
            x2 = x + attn_out
            ln2_out, ln2_c = self._ln(self.ln2_g[i], self.ln2_b[i], x2)
            mlp_out, mlp_c = self._mlp(ln2_out)
            x3 = x2 + mlp_out
            layers.append((x, ln1_c, attn_c, ln2_c, mlp_c))
            x = x3
        h_final, lnf_c = self._ln(self.lnf_g, self.lnf_b, x)
        logits = h_final @ self.w_head + self.b_head
        return logits, (x_ids, x_emb, layers, lnf_c, h_final)

    def _backward(self, x_ids, targets):
        """Gradients of mean cross-entropy wrt every parameter.

        Verified against numerical differentiation in
        test_transformer_brain.py::test_gradients_match_numerical.
        """
        logits, cache = self._forward(x_ids)
        B, T, V = logits.shape
        P = softmax(logits, axis=-1)
        loss = -np.log(P[np.arange(B)[:, None], np.arange(T)[None, :], targets]
                       + 1e-12).mean()
        dlogits = P.copy()
        dlogits[np.arange(B)[:, None], np.arange(T)[None, :], targets] -= 1.0
        dlogits /= B * T

        _, x_emb, layers, lnf_c, h_final = cache
        grads = {
            "w_head": h_final.reshape(B * T, self.embed).T @ dlogits.reshape(B * T, V),
            "b_head": dlogits.sum(axis=(0, 1)),
            "lnf_g": None, "lnf_b": None,
            "tok_emb": None, "pos_emb": None,
        }
        dx, grads["lnf_g"], grads["lnf_b"] = self._ln_bwd(
            dlogits @ self.w_head.T, self.lnf_g, self.lnf_b, lnf_c)

        for i in reversed(range(self.layers)):
            self._li = i
            x, ln1_c, attn_c, ln2_c, mlp_c = layers[i]
            dh, d_w_ff1, d_b_ff1, d_w_ff2, d_b_ff2 = self._mlp_bwd(dx, mlp_c)
            d_ln2, d_ln2_g, d_ln2_b = self._ln_bwd(dh, self.ln2_g[i], self.ln2_b[i], ln2_c)
            d_x2 = dx + d_ln2
            d_ln1, d_w_qkv, d_b_qkv, d_w_o, d_b_o = self._attn_bwd(d_x2, attn_c)
            d_x, d_ln1_g, d_ln1_b = self._ln_bwd(d_ln1, self.ln1_g[i], self.ln1_b[i], ln1_c)
            d_x = d_x + d_x2                     # residual: x2 = x + attn_out
            dx = d_x                             # feed this layer's input grad to the previous layer

            grads[f"l{i}_w_qkv"] = d_w_qkv
            grads[f"l{i}_b_qkv"] = d_b_qkv
            grads[f"l{i}_w_o"] = d_w_o
            grads[f"l{i}_b_o"] = d_b_o
            grads[f"l{i}_ln1_g"] = d_ln1_g
            grads[f"l{i}_ln1_b"] = d_ln1_b
            grads[f"l{i}_ln2_g"] = d_ln2_g
            grads[f"l{i}_ln2_b"] = d_ln2_b
            grads[f"l{i}_w_ff1"] = d_w_ff1
            grads[f"l{i}_b_ff1"] = d_b_ff1
            grads[f"l{i}_w_ff2"] = d_w_ff2
            grads[f"l{i}_b_ff2"] = d_b_ff2

        # d_x is now the gradient of the first layer's input == x_emb.
        d_tok = np.zeros_like(self.tok_emb)
        np.add.at(d_tok, x_ids, d_x)
        grads["tok_emb"] = d_tok
        grads["pos_emb"] = d_x.sum(axis=0)
        return loss, grads

    # ------------------------------------------------------------------
    # The core LLM skill: predict the next character
    # ------------------------------------------------------------------
    def _forward_ids(self, ids):
        """Single padded sample -> (vocab,) probabilities."""
        x = np.array(self._pad(ids))[None, :]
        logits, _ = self._forward(x)
        return softmax(logits[0, -1], axis=-1)

    def predict_next(self, window_text):
        """Probability of every character after window_text."""
        ids = self._to_ids(self._normalize(window_text))
        p = self._forward_ids(ids)
        return {self.id_to_char[i]: float(p[i]) for i in range(self.vocab_size)}

    # ------------------------------------------------------------------
    # Learning: Adam on cross-entropy, same train/val honesty as before
    # ------------------------------------------------------------------
    def _train_batch(self, x_ids, targets, state):
        loss, grads = self._backward(x_ids, targets)
        step = state["step"]
        lr = self.learning_rate * min(1.0, step / state["warmup"])
        for name, arr, m, v in state["adam"]:
            g = grads[name]
            m[...] = 0.9 * m + 0.1 * g
            v[...] = 0.999 * v + 0.001 * g * g
            mhat = m / (1 - 0.9 ** step)
            vhat = v / (1 - 0.999 ** step)
            arr[...] -= lr * mhat / (np.sqrt(vhat) + 1e-8)
        state["step"] = step + 1
        return loss

    def _val_loss(self, ids, positions):
        total, count = 0.0, 0
        for start in range(0, len(positions), self.batch_size):
            batch = positions[start:start + self.batch_size]
            x_ids = np.array([ids[p:p + self.window] for p in batch])
            targets = np.array([ids[p + 1:p + self.window + 1] for p in batch])
            logits, _ = self._forward(x_ids)
            P = softmax(logits, axis=-1)
            B, T = targets.shape
            total += -np.log(P[np.arange(B)[:, None], np.arange(T)[None, :],
                               targets] + 1e-12).sum()
            count += B * T
        return total / count

    def train(self, corpus, epochs=5, verbose=1, report=None,
              validation_split=0.0, validation=None):
        """Teach Brain to predict the next character of corpus.

        Returns the average loss per epoch. report(epoch, loss, val_loss)
        is called after every epoch, if given.
        """
        ids = self._to_ids(self._normalize(corpus))
        n = len(ids)
        if validation is not None:               # validate on a separate text
            val_ids = self._to_ids(self._normalize(validation))
            split = n
        elif validation_split:                   # or reserve the tail
            split = int(n * (1.0 - validation_split))
            val_ids = ids
        else:
            split, val_ids = n, None

        # Training windows and their targets both live before the split;
        # validation windows live entirely after it — no leakage.
        positions = list(range(0, split - self.window))
        if validation is not None:
            val_positions = list(range(0, len(val_ids) - self.window))
        elif validation_split:
            val_positions = list(range(split, n - self.window))
        else:
            val_positions = []

        state = {
            "step": 1,
            "warmup": 100,
            "adam": [(name, arr, np.zeros_like(arr), np.zeros_like(arr))
                     for name, arr in self._params()],
        }
        losses, val_losses = [], []
        for epoch in range(1, epochs + 1):
            rng = np.random.default_rng(epoch)
            rng.shuffle(positions)
            total, count = 0.0, 0
            for start in range(0, len(positions), self.batch_size):
                batch = positions[start:start + self.batch_size]
                x_ids = np.array([ids[p:p + self.window] for p in batch])
                targets = np.array([ids[p + 1:p + self.window + 1] for p in batch])
                total += self._train_batch(x_ids, targets, state) * (len(batch) * self.window)
                count += len(batch) * self.window
            losses.append(total / count)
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

    def _params(self):
        """Every trainable parameter, in a stable order."""
        out = [("tok_emb", self.tok_emb), ("pos_emb", self.pos_emb)]
        for i in range(self.layers):
            out += [
                (f"l{i}_w_qkv", self.w_qkv[i]), (f"l{i}_b_qkv", self.b_qkv[i]),
                (f"l{i}_w_o", self.w_o[i]), (f"l{i}_b_o", self.b_o[i]),
                (f"l{i}_ln1_g", self.ln1_g[i]), (f"l{i}_ln1_b", self.ln1_b[i]),
                (f"l{i}_ln2_g", self.ln2_g[i]), (f"l{i}_ln2_b", self.ln2_b[i]),
                (f"l{i}_w_ff1", self.w_ff1[i]), (f"l{i}_b_ff1", self.b_ff1[i]),
                (f"l{i}_w_ff2", self.w_ff2[i]), (f"l{i}_b_ff2", self.b_ff2[i]),
            ]
        out += [("lnf_g", self.lnf_g), ("lnf_b", self.lnf_b),
                ("w_head", self.w_head), ("b_head", self.b_head)]
        return out

    # ------------------------------------------------------------------
    # Checkpoints: save a trained brain, load it back later
    # ------------------------------------------------------------------
    def save(self, path):
        """Save the trained brain to a .npz file."""
        data = {
            "arch": "transformer",
            "vocab": "".join(self.vocab),
            "window": self.window, "embed": self.embed, "heads": self.heads,
            "layers": self.layers, "ff": self.ff,
            "learning_rate": self.learning_rate, "batch_size": self.batch_size,
        }
        for name, arr in self._params():
            data[name] = arr
        np.savez(path, **data)

    @classmethod
    def load(cls, path):
        """Load a brain saved with save()."""
        with np.load(path) as data:
            brain = cls(
                str(data["vocab"]),
                window=int(data["window"]), embed=int(data["embed"]),
                heads=int(data["heads"]), layers=int(data["layers"]),
                ff=int(data["ff"]), learning_rate=float(data["learning_rate"]),
                batch_size=int(data["batch_size"]),
            )
            for name, arr in brain._params():
                arr[...] = np.asarray(data[name])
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
            p = self._forward_ids(ids)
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


def load_brain(path):
    """Load any saved brain — MLP or transformer — by its arch marker."""
    with np.load(path) as data:
        arch = str(data["arch"]) if "arch" in data else "lm"
    if arch == "transformer":
        return TransformerBrain.load(path)
    return LanguageBrain.load(path)


from brain.model.brain_lm import LanguageBrain  # noqa: E402  (used by load_brain)