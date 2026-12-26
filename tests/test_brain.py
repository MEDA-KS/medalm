"""Quick sanity tests for Brain. Run with: python test_brain.py"""

from brain.model.brain import Brain


def test_predicts_before_training():
    brain = Brain([2, 1], seed=1)
    out = brain.predict((0.5, 0.5))
    assert len(out) == 1
    assert 0.0 < out[0] < 1.0


def test_learns_xor():
    dataset = [
        ((0, 0), (0,)),
        ((0, 1), (1,)),
        ((1, 0), (1,)),
        ((1, 1), (0,)),
    ]
    brain = Brain([2, 3, 1], learning_rate=0.5, seed=42)
    brain.train(dataset, epochs=2000)
    for inputs, expected in dataset:
        assert round(brain.predict(inputs)[0]) == expected[0], inputs


def test_learns_identity():
    # A network with no hidden layer can still learn a straight line —
    # but a sigmoid neuron can only output between 0 and 1, so the
    # target must live inside that range.
    dataset = [((x,), (0.2 + 0.6 * x,)) for x in [0.0, 0.25, 0.5, 0.75, 1.0]]
    brain = Brain([1, 1], learning_rate=0.5, seed=7)
    brain.train(dataset, epochs=5000)
    for inputs, expected in dataset:
        assert abs(brain.predict(inputs)[0] - expected[0]) < 0.05, inputs


def test_rejects_flat_network():
    try:
        Brain([1])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for a one-layer network")


if __name__ == "__main__":
    test_predicts_before_training()
    test_learns_xor()
    test_learns_identity()
    test_rejects_flat_network()
    print("All tests passed.")
