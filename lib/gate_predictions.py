"""Truth tables for two-input logic gates, and a helper that trains a model on one."""

import numpy as np

from lib.network import NeuralNetwork, Perceptron

INPUTS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)

# Expected output for each row of INPUTS.
TRUTH_TABLES = {
    "and": [0, 0, 0, 1],
    "or": [0, 1, 1, 1],
    "nand": [1, 1, 1, 0],
    "nor": [1, 0, 0, 0],
    "xor": [0, 1, 1, 0],
}

MODES = ("perceptron", "network")


def truth_table(gate):
    """Return (inputs, targets) for `gate`, targets shaped (4, 1)."""
    key = gate.lower()
    if key not in TRUTH_TABLES:
        raise ValueError(f"unknown gate {gate!r}, expected one of {sorted(TRUTH_TABLES)}")
    return INPUTS.copy(), np.array(TRUTH_TABLES[key], dtype=float).reshape(-1, 1)


class LogicGate:
    """Learn one gate with either a single perceptron or a small network."""

    def __init__(self, gate, activation="sigmoid", mode="network", learning_rate=None, hidden=4, seed=None):
        mode = mode.lower()
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
        self.gate = gate.lower()
        self.inputs, self.targets = truth_table(self.gate)
        if mode == "perceptron":
            self.model = Perceptron(activation, learning_rate, seed=seed)
        else:
            self.model = NeuralNetwork(activation, learning_rate, hidden=hidden, seed=seed)
        self.mode = mode

    def train(self, epochs=10_000):
        """Train for a fixed number of epochs; returns the final MSE."""
        return self.model.train(self.inputs, self.targets, epochs)

    def predict(self, in1, in2):
        """Raw model output for one input pair (a float, roughly 0..1)."""
        return float(self.model.predict([in1, in2])[0, 0])

    def results(self):
        """[(in1, in2, expected, predicted)] over the whole truth table."""
        out = self.model.predict(self.inputs)[:, 0]
        return [
            (int(a), int(b), int(t), float(p))
            for (a, b), t, p in zip(self.inputs, self.targets[:, 0], out, strict=True)
        ]

    def accuracy(self):
        """Fraction of truth-table rows the model gets right after rounding at 0.5."""
        rows = self.results()
        return sum((p >= 0.5) == bool(t) for _, _, t, p in rows) / len(rows)
