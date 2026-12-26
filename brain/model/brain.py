"""Brain — a tiny neural network that learns by example.

No libraries, no GPU, no magic: a multi-layer perceptron trained with
backpropagation (gradient descent). Small enough to read in one sitting,
but it uses the same core ideas as modern deep learning.

It can learn any small input -> output mapping, like the classic XOR
problem that a single neuron cannot solve.

Usage:
    from brain import Brain

    brain = Brain([2, 3, 1])          # 2 inputs, 3 hidden neurons, 1 output
    brain.train([((0, 0), (0,)), ...], epochs=2000)
    brain.predict((1, 0))             # -> [0.99...]
"""

import math
import random


def _sigmoid(x):
    """Squash any number into the range (0, 1)."""
    if x < -700.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


class Brain:
    """A small feed-forward neural network.

    sizes: the number of neurons per layer, e.g. [2, 3, 1] means
    2 inputs, 3 hidden neurons, 1 output.
    """

    def __init__(self, sizes, learning_rate=0.5, seed=None):
        if len(sizes) < 2:
            raise ValueError("need at least an input layer and an output layer")
        if seed is not None:
            random.seed(seed)

        self.sizes = list(sizes)
        self.learning_rate = learning_rate

        # weights[l][j][i]: connection from neuron i in layer l
        #                  to neuron j in layer l+1
        # biases[l][j]:    bias of neuron j in layer l+1
        self.weights = []
        self.biases = []
        for l in range(len(sizes) - 1):
            fan_in = sizes[l]
            scale = math.sqrt(2.0 / fan_in) if fan_in else 1.0
            self.weights.append(
                [
                    [random.uniform(-scale, scale) for _ in range(fan_in)]
                    for _ in range(sizes[l + 1])
                ]
            )
            self.biases.append([0.0 for _ in range(sizes[l + 1])])

    def predict(self, inputs):
        """Run the network forward. Returns the output layer's values."""
        layer = list(inputs)
        for weights, biases in zip(self.weights, self.biases):
            layer = [
                _sigmoid(
                    sum(w * x for w, x in zip(row, layer)) + bias
                )
                for row, bias in zip(weights, biases)
            ]
        return layer

    def train(self, dataset, epochs=1):
        """Teach Brain from examples.

        dataset: list of (inputs, expected) pairs, e.g.
                 [((0, 0), (0,)), ((0, 1), (1,)), ...]
        Returns the average squared error after each epoch, so you can
        watch it learn.
        """
        errors = []
        for _ in range(epochs):
            total_error = 0.0
            for inputs, expected in dataset:
                self._learn_one(inputs, expected)
                prediction = self.predict(inputs)
                total_error += sum(
                    (p - t) ** 2 for p, t in zip(prediction, expected)
                )
            errors.append(total_error / len(dataset))
        return errors

    # ------------------------------------------------------------------
    # Backpropagation: the learning rule
    # ------------------------------------------------------------------
    def _learn_one(self, inputs, expected):
        # 1. Forward pass: store every layer's activation.
        activations = [list(inputs)]
        for weights, biases in zip(self.weights, self.biases):
            activations.append(
                [
                    _sigmoid(
                        sum(w * x for w, x in zip(row, activations[-1])) + bias
                    )
                    for row, bias in zip(weights, biases)
                ]
            )

        # 2. Backward pass: how wrong was each neuron?
        #    deltas[l] = error signal of layer l.
        deltas = [None] * len(self.sizes)
        output = activations[-1]
        deltas[-1] = [
            (o - t) * o * (1.0 - o) for o, t in zip(output, expected)
        ]
        for l in range(len(self.sizes) - 2, 0, -1):
            next_weights = self.weights[l]
            next_deltas = deltas[l + 1]
            activations_l = activations[l]
            deltas[l] = [
                activations_l[j]
                * (1.0 - activations_l[j])
                * sum(
                    next_weights[k][j] * next_deltas[k]
                    for k in range(len(next_deltas))
                )
                for j in range(len(activations_l))
            ]

        # 3. Gradient descent: nudge every weight opposite the error.
        for l in range(len(self.weights)):
            for j in range(self.sizes[l + 1]):
                delta = deltas[l + 1][j]
                self.biases[l][j] -= self.learning_rate * delta
                for i in range(self.sizes[l]):
                    self.weights[l][j][i] -= (
                        self.learning_rate * delta * activations[l][i]
                    )
