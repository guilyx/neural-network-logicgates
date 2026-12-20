"""A single perceptron and a tiny two-layer network, written with numpy only.

Both models are trained with full-batch gradient descent on the mean squared
error (MSE). Inputs are rows of shape (n_samples, 2), targets (n_samples, 1).
"""

import time

import numpy as np


# Each activation comes with its derivative written in terms of the
# activation's OUTPUT a = f(z): that is what backprop has at hand.
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(a):
    return a * (1.0 - a)


def tanh(z):
    return np.tanh(z)


def tanh_prime(a):
    return 1.0 - a**2


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_prime),
    "tanh": (tanh, tanh_prime),
}

# tanh has a gradient up to 4x steeper than sigmoid's, so it wants smaller steps.
DEFAULT_LEARNING_RATE = {"sigmoid": 0.5, "tanh": 0.1}


def mse(predicted, target):
    return float(np.mean((predicted - target) ** 2))


def _activation(name):
    try:
        return ACTIVATIONS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown activation {name!r}, expected one of {sorted(ACTIVATIONS)}") from None


def _learning_rate(activation, learning_rate):
    return DEFAULT_LEARNING_RATE[activation.lower()] if learning_rate is None else learning_rate


def _as_batch(inputs):
    """Accept one sample [a, b] or a batch [[a, b], ...]; always return a 2D float array."""
    return np.atleast_2d(np.asarray(inputs, dtype=float))


class Perceptron:
    """One neuron: y = f(x . w + b). It can only draw a straight line."""

    def __init__(self, activation="sigmoid", learning_rate=None, seed=None):
        rng = np.random.default_rng(seed)
        self.activation, self.activation_prime = _activation(activation)
        self.learning_rate = _learning_rate(activation, learning_rate)
        self.weights = rng.uniform(-1, 1, size=(2, 1))
        self.bias = np.zeros((1, 1))
        self.losses = []
        self.training_time = 0.0

    def predict(self, inputs):
        return self.activation(_as_batch(inputs) @ self.weights + self.bias)

    def train(self, inputs, targets, epochs):
        start = time.perf_counter()
        x = _as_batch(inputs)
        n = x.shape[0]
        for _ in range(epochs):
            out = self.predict(x)
            self.losses.append(mse(out, targets))
            # dLoss/dz for MSE, averaged over the batch (the factor 2 is folded into the learning rate)
            delta = (out - targets) * self.activation_prime(out) / n
            self.weights -= self.learning_rate * (x.T @ delta)
            self.bias -= self.learning_rate * delta.sum(axis=0, keepdims=True)
        self.training_time = time.perf_counter() - start
        return self.losses[-1] if self.losses else None


class NeuralNetwork:
    """2 inputs -> `hidden` neurons -> 1 output. The hidden layer is what lets it learn XOR.

    Two hidden neurons are enough in theory, but gradient descent then gets stuck
    on XOR for some starting weights; four make it reliable (see docs/LEARNING.md).
    """

    def __init__(self, activation="sigmoid", learning_rate=None, hidden=4, seed=None):
        rng = np.random.default_rng(seed)
        self.activation, self.activation_prime = _activation(activation)
        self.learning_rate = _learning_rate(activation, learning_rate)
        self.w1 = rng.uniform(-1, 1, size=(2, hidden))
        self.b1 = np.zeros((1, hidden))
        self.w2 = rng.uniform(-1, 1, size=(hidden, 1))
        self.b2 = np.zeros((1, 1))
        self.losses = []
        self.training_time = 0.0

    def forward(self, inputs):
        x = _as_batch(inputs)
        hidden = self.activation(x @ self.w1 + self.b1)
        out = self.activation(hidden @ self.w2 + self.b2)
        return x, hidden, out

    def predict(self, inputs):
        return self.forward(inputs)[2]

    def step(self, inputs, targets):
        """One forward + backward pass and one gradient descent update. Returns the loss before the update."""
        x, hidden, out = self.forward(inputs)
        n = x.shape[0]
        # Backpropagation: push the error back through the layers with the chain rule.
        delta_out = (out - targets) * self.activation_prime(out) / n
        delta_hidden = (delta_out @ self.w2.T) * self.activation_prime(hidden)
        self.w2 -= self.learning_rate * (hidden.T @ delta_out)
        self.b2 -= self.learning_rate * delta_out.sum(axis=0, keepdims=True)
        self.w1 -= self.learning_rate * (x.T @ delta_hidden)
        self.b1 -= self.learning_rate * delta_hidden.sum(axis=0, keepdims=True)
        return mse(out, targets)

    def train(self, inputs, targets, epochs):
        start = time.perf_counter()
        for _ in range(epochs):
            self.losses.append(self.step(inputs, targets))
        self.training_time = time.perf_counter() - start
        return self.losses[-1] if self.losses else None

    def train_until(self, inputs, targets, target_loss=1e-3, max_epochs=100_000):
        """Train until the MSE drops below `target_loss`, or give up after `max_epochs`.

        Returns True when the target was reached. A False usually means the run got
        stuck in a local minimum: try another seed or more hidden neurons.
        """
        start = time.perf_counter()
        reached = False
        for _ in range(max_epochs):
            loss = self.step(inputs, targets)
            self.losses.append(loss)
            if loss < target_loss:
                reached = True
                break
        self.training_time = time.perf_counter() - start
        return reached
