"""Quick sanity tests for LanguageBrain. Run with: python test_language_brain.py"""

from brain.model.brain_lm import LanguageBrain

CORPUS = "the cat sat on the mat and the cat saw the rat. " * 10


def test_vocab_built_from_corpus():
    brain = LanguageBrain(CORPUS)
    assert "a" in brain.vocab and " " in brain.vocab
    assert len(brain.vocab) == len(set(CORPUS))


def test_embeddings_exist():
    brain = LanguageBrain(CORPUS, embed=16)
    assert brain.embeddings.shape == (len(brain.vocab), 16)


def test_loss_decreases():
    brain = LanguageBrain(CORPUS, window=3, embed=8, hidden=32, seed=1)
    losses = brain.train(CORPUS, epochs=40, verbose=0)
    assert losses[-1] < losses[0]


def test_generates_text():
    brain = LanguageBrain(CORPUS, window=3, embed=8, hidden=32, seed=1)
    brain.train(CORPUS, epochs=10, verbose=0)
    text = brain.generate("the cat ", length=50, temperature=0.5)
    assert len(text) == 50 + len("the cat ")
    assert all(c in brain.vocab for c in text)


def test_predictions_are_probabilities():
    brain = LanguageBrain(CORPUS, window=3, embed=8, hidden=32, seed=1)
    probs = brain.predict_next("the cat ")
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert probs["s"] > 0.0  # "the cat s..." -> saw / sat


def test_save_and_load_roundtrip(tmp_path=None):
    import tempfile, os
    brain = LanguageBrain(CORPUS, window=3, embed=8, hidden=32, seed=1)
    brain.train(CORPUS, epochs=5, verbose=0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "brain.npz")
        brain.save(path)
        loaded = LanguageBrain.load(path)
        assert loaded.vocab == brain.vocab
        assert loaded.window == brain.window
        seed_text = "the cat "
        a = brain.predict_next(seed_text)
        b = loaded.predict_next(seed_text)
        assert a == b  # same weights -> same predictions


def test_no_validation_by_default():
    brain = LanguageBrain(CORPUS, window=3, embed=8, hidden=32, seed=1)
    brain.train(CORPUS, epochs=2, verbose=0)
    assert brain.val_losses is None


def test_validation_split_keeps_training_untouched():
    # The split must not change WHAT is trained — it only adds a val report.
    norm = LanguageBrain._normalize(CORPUS)
    half = len(norm) // 2
    full = LanguageBrain(CORPUS, window=3, embed=8, hidden=32, seed=1)
    trimmed = LanguageBrain(CORPUS, window=3, embed=8, hidden=32, seed=1)
    losses_full = full.train(CORPUS, epochs=5, verbose=0, validation_split=0.5)
    losses_trimmed = trimmed.train(norm[:half], epochs=5, verbose=0)
    assert losses_full == losses_trimmed          # identical training runs
    assert len(full.val_losses) == 5              # ...plus an honest val report
    assert all(v > 0 for v in full.val_losses)


def test_validation_on_separate_corpus():
    brain = LanguageBrain(CORPUS, window=3, embed=8, hidden=32, seed=1)
    losses = brain.train(CORPUS, epochs=3, verbose=0,
                         validation="a duck walked into a bar and ordered a drink. " * 8)
    assert len(losses) == 3 and len(brain.val_losses) == 3
    assert all(v > 0 for v in brain.val_losses)


if __name__ == "__main__":
    test_vocab_built_from_corpus()
    test_embeddings_exist()
    test_loss_decreases()
    test_generates_text()
    test_predictions_are_probabilities()
    test_save_and_load_roundtrip()
    test_no_validation_by_default()
    test_validation_split_keeps_training_untouched()
    test_validation_on_separate_corpus()
    print("All tests passed.")
