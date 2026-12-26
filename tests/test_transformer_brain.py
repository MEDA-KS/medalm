"""Tests for TransformerBrain — including a numerical gradient check
that proves the hand-written backprop matches true gradients.

Run with: python test_transformer_brain.py   (or pytest)
"""

import numpy as np

from brain.model.brain_transformer import TransformerBrain, softmax

CORPUS = "the cat sat on the mat and the cat saw the rat. " * 10


def tiny(**kw):
    defaults = dict(window=4, embed=8, heads=2, layers=1, ff=16,
                    batch_size=8, learning_rate=1e-3, seed=1)
    defaults.update(kw)
    return TransformerBrain(CORPUS, **defaults)


# ----------------------------------------------------------------------
# Structure
# ----------------------------------------------------------------------
def test_vocab_built_from_corpus():
    brain = tiny()
    assert "a" in brain.vocab and " " in brain.vocab
    assert len(brain.vocab) == len(set(CORPUS))


def test_embeddings_and_heads_shapes():
    brain = tiny(embed=8, heads=2)
    assert brain.tok_emb.shape == (len(brain.vocab), 8)
    assert brain.pos_emb.shape == (4, 8)
    assert brain.head_dim == 4  # embed // heads


def test_predictions_are_probabilities():
    brain = tiny()
    brain.train(CORPUS, epochs=30, verbose=0)
    probs = brain.predict_next("the cat ")
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert probs["s"] > 0.0  # "the cat s..." -> saw / sat


# ----------------------------------------------------------------------
# Learning
# ----------------------------------------------------------------------
def test_loss_decreases():
    brain = tiny()
    losses = brain.train(CORPUS, epochs=40, verbose=0)
    assert losses[-1] < losses[0]


def test_generates_text():
    brain = tiny()
    brain.train(CORPUS, epochs=20, verbose=0)
    text = brain.generate("the cat ", length=50, temperature=0.5)
    assert len(text) == 50 + len("the cat ")
    assert all(c in brain.vocab for c in text)


def test_no_validation_by_default():
    brain = tiny()
    brain.train(CORPUS, epochs=2, verbose=0)
    assert brain.val_losses is None


def test_validation_split_keeps_training_untouched():
    # The split must not change WHAT is trained — it only adds a val report.
    norm = TransformerBrain._normalize(CORPUS)
    half = len(norm) // 2
    full = tiny()
    trimmed = tiny()
    losses_full = full.train(CORPUS, epochs=5, verbose=0, validation_split=0.5)
    losses_trimmed = trimmed.train(norm[:half], epochs=5, verbose=0)
    assert losses_full == losses_trimmed          # identical training runs
    assert len(full.val_losses) == 5              # ...plus an honest val report
    assert all(v > 0 for v in full.val_losses)


def test_validation_on_separate_corpus():
    brain = tiny()
    losses = brain.train(CORPUS, epochs=3, verbose=0,
                         validation="a duck walked into a bar. " * 8)
    assert len(losses) == 3 and len(brain.val_losses) == 3
    assert all(v > 0 for v in brain.val_losses)


# ----------------------------------------------------------------------
# Save / load
# ----------------------------------------------------------------------
def test_save_and_load_roundtrip():
    import tempfile, os
    brain = tiny()
    brain.train(CORPUS, epochs=10, verbose=0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "brain.npz")
        brain.save(path)
        loaded = TransformerBrain.load(path)
        assert loaded.vocab == brain.vocab
        assert loaded.window == brain.window and loaded.layers == brain.layers
        a = brain.predict_next("the cat ")
        b = loaded.predict_next("the cat ")
        assert a == b  # same weights -> same predictions


# ----------------------------------------------------------------------
# Gradient check: analytic backprop vs numerical differentiation
# ----------------------------------------------------------------------
def _num_loss(brain, x_ids, targets):
    logits, _ = brain._forward(x_ids)
    P = softmax(logits, axis=-1)
    B, T = targets.shape
    return -np.log(P[np.arange(B)[:, None], np.arange(T)[None, :],
                     targets] + 1e-12).mean()


def test_gradients_match_numerical():
    # 2 layers exercises residual accumulation across blocks.
    brain = tiny(embed=4, heads=2, window=4, ff=8, layers=2)
    x_ids = np.array([[0, 1, 2, 3],
                      [3, 2, 1, 0]])
    targets = np.array([[1, 2, 3, 0],
                        [2, 1, 0, 1]])
    loss, grads = brain._backward(x_ids, targets)

    h = 1e-4
    worst = ("", 0.0)
    for name, arr in brain._params():
        an = grads[name].ravel()
        for idx in range(arr.size):
            orig = arr.ravel()[idx]
            arr.ravel()[idx] = orig + h
            lp = _num_loss(brain, x_ids, targets)
            arr.ravel()[idx] = orig - h
            lm = _num_loss(brain, x_ids, targets)
            arr.ravel()[idx] = orig
            numeric = (lp - lm) / (2 * h)
            err = abs(an[idx] - numeric)
            if err > worst[1]:
                worst = (f"{name}[{idx}]", err)
    assert worst[1] < 2e-5, \
        f"gradient mismatch at {worst[0]}: analytic vs numeric off by {worst[1]:.2e}"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"  ok  {name}")
    print("All tests passed.")