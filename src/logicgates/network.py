"""A single perceptron and a tiny two-layer network, written with numpy only.

Both models are trained with full-batch gradient descent on the mean squared
error (MSE). Inputs are rows of shape (n_samples, 2), targets (n_samples, 1).

The browser playground in web/src/network.ts is a line-by-line port of this file.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


# Each activation comes with its derivative written in terms of the
# activation's OUTPUT a = f(z): that is what backprop has at hand.
def sigmoid(z: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(a: Array) -> Array:
    return a * (1.0 - a)


def tanh(z: Array) -> Array:
    return np.tanh(z)


def tanh_prime(a: Array) -> Array:
    return 1.0 - a**2


class Activation(StrEnum):
    SIGMOID = "sigmoid"
    TANH = "tanh"

    @property
    def functions(self) -> tuple[Callable[[Array], Array], Callable[[Array], Array]]:
        """(f, f') with f' taking the output of f."""
        return (sigmoid, sigmoid_prime) if self is Activation.SIGMOID else (tanh, tanh_prime)

    @property
    def default_learning_rate(self) -> float:
        # tanh has a gradient up to 4x steeper than sigmoid's, so it wants smaller steps.
        return 0.5 if self is Activation.SIGMOID else 0.1


def mse(predicted: Array, target: Array) -> float:
    return float(np.mean((predicted - target) ** 2))


def as_batch(inputs: ArrayLike) -> Array:
    """Accept one sample [a, b] or a batch [[a, b], ...]; always return a 2D float array."""
    return np.atleast_2d(np.asarray(inputs, dtype=np.float64))


@dataclass
class TrainingRun:
    """What a call to `train` did."""

    epochs: int
    final_loss: float
    seconds: float


class Perceptron:
    """One neuron: y = f(x . w + b). It can only draw a straight line."""

    def __init__(
        self,
        activation: Activation | str = Activation.SIGMOID,
        learning_rate: float | None = None,
        seed: int | None = None,
    ) -> None:
        self.activation_kind = Activation(activation)
        self.activation, self.activation_prime = self.activation_kind.functions
        self.learning_rate = learning_rate if learning_rate is not None else self.activation_kind.default_learning_rate
        rng = np.random.default_rng(seed)
        self.weights: Array = rng.uniform(-1, 1, size=(2, 1))
        self.bias: Array = np.zeros((1, 1))
        self.losses: list[float] = []

    def predict(self, inputs: ArrayLike) -> Array:
        return self.activation(as_batch(inputs) @ self.weights + self.bias)

    def step(self, inputs: ArrayLike, targets: Array) -> float:
        """One gradient descent update on the whole batch. Returns the loss before the update."""
        x = as_batch(inputs)
        out = self.predict(x)
        # dLoss/dz for MSE, averaged over the batch (the factor 2 is folded into the learning rate)
        delta = (out - targets) * self.activation_prime(out) / x.shape[0]
        self.weights -= self.learning_rate * (x.T @ delta)
        self.bias -= self.learning_rate * delta.sum(axis=0, keepdims=True)
        return mse(out, targets)

    def train(self, inputs: ArrayLike, targets: Array, epochs: int) -> TrainingRun:
        return _train(self, inputs, targets, epochs)


class NeuralNetwork:
    """2 inputs -> `hidden` neurons -> 1 output. The hidden layer is what lets it learn XOR.

    Two hidden neurons are enough in theory, but gradient descent then gets stuck
    on XOR for some starting weights; four make it reliable (see docs/LEARNING.md).
    """

    def __init__(
        self,
        activation: Activation | str = Activation.SIGMOID,
        learning_rate: float | None = None,
        hidden: int = 4,
        seed: int | None = None,
    ) -> None:
        if hidden < 1:
            raise ValueError("hidden must be at least 1")
        self.activation_kind = Activation(activation)
        self.activation, self.activation_prime = self.activation_kind.functions
        self.learning_rate = learning_rate if learning_rate is not None else self.activation_kind.default_learning_rate
        rng = np.random.default_rng(seed)
        self.w1: Array = rng.uniform(-1, 1, size=(2, hidden))
        self.b1: Array = np.zeros((1, hidden))
        self.w2: Array = rng.uniform(-1, 1, size=(hidden, 1))
        self.b2: Array = np.zeros((1, 1))
        self.losses: list[float] = []

    def forward(self, inputs: ArrayLike) -> tuple[Array, Array, Array]:
        x = as_batch(inputs)
        hidden = self.activation(x @ self.w1 + self.b1)
        out = self.activation(hidden @ self.w2 + self.b2)
        return x, hidden, out

    def predict(self, inputs: ArrayLike) -> Array:
        return self.forward(inputs)[2]

    def step(self, inputs: ArrayLike, targets: Array) -> float:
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

    def train(self, inputs: ArrayLike, targets: Array, epochs: int) -> TrainingRun:
        return _train(self, inputs, targets, epochs)

    def train_until(
        self, inputs: ArrayLike, targets: Array, target_loss: float = 1e-3, max_epochs: int = 100_000
    ) -> bool:
        """Train until the MSE drops below `target_loss`, or give up after `max_epochs`.

        Returns True when the target was reached. A False usually means the run got
        stuck in a local minimum: try another seed or more hidden neurons.
        """
        for _ in range(max_epochs):
            loss = self.step(inputs, targets)
            self.losses.append(loss)
            if loss < target_loss:
                return True
        return False


Model = Perceptron | NeuralNetwork


def _train(model: Model, inputs: ArrayLike, targets: Array, epochs: int) -> TrainingRun:
    start = time.perf_counter()
    for _ in range(epochs):
        model.losses.append(model.step(inputs, targets))
    final = mse(model.predict(inputs), targets)
    return TrainingRun(epochs=epochs, final_loss=final, seconds=time.perf_counter() - start)
