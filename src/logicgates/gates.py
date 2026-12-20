"""Truth tables for two-input logic gates, and a helper that trains a model on one."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from logicgates.network import Activation, Array, Model, NeuralNetwork, Perceptron, TrainingRun

INPUTS: Array = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)


class Gate(StrEnum):
    AND = "and"
    OR = "or"
    NAND = "nand"
    NOR = "nor"
    XOR = "xor"

    @property
    def outputs(self) -> tuple[int, int, int, int]:
        """Expected output for each row of INPUTS."""
        return TRUTH_TABLES[self]

    @property
    def linearly_separable(self) -> bool:
        return self is not Gate.XOR


TRUTH_TABLES: dict[Gate, tuple[int, int, int, int]] = {
    Gate.AND: (0, 0, 0, 1),
    Gate.OR: (0, 1, 1, 1),
    Gate.NAND: (1, 1, 1, 0),
    Gate.NOR: (1, 0, 0, 0),
    Gate.XOR: (0, 1, 1, 0),
}


class Mode(StrEnum):
    PERCEPTRON = "perceptron"
    NETWORK = "network"


def _parse[E: StrEnum](kind: type[E], value: E | str, what: str) -> E:
    try:
        return kind(value.lower())
    except ValueError:
        choices = ", ".join(m.value for m in kind)
        raise ValueError(f"unknown {what} {value!r}, expected one of: {choices}") from None


def truth_table(gate: Gate | str) -> tuple[Array, Array]:
    """Return (inputs, targets) for `gate`, targets shaped (4, 1)."""
    g = _parse(Gate, gate, "gate")
    return INPUTS.copy(), np.array(g.outputs, dtype=np.float64).reshape(-1, 1)


@dataclass(frozen=True)
class Row:
    in1: int
    in2: int
    expected: int
    predicted: float

    @property
    def correct(self) -> bool:
        return (self.predicted >= 0.5) == bool(self.expected)


class LogicGate:
    """Learn one gate with either a single perceptron or a small network."""

    def __init__(
        self,
        gate: Gate | str,
        activation: Activation | str = Activation.SIGMOID,
        mode: Mode | str = Mode.NETWORK,
        learning_rate: float | None = None,
        hidden: int = 4,
        seed: int | None = None,
    ) -> None:
        self.gate = _parse(Gate, gate, "gate")
        self.mode = _parse(Mode, mode, "mode")
        act = _parse(Activation, activation, "activation")
        self.inputs, self.targets = truth_table(self.gate)
        self.model: Model
        if self.mode is Mode.PERCEPTRON:
            self.model = Perceptron(act, learning_rate, seed=seed)
        else:
            self.model = NeuralNetwork(act, learning_rate, hidden=hidden, seed=seed)

    def train(self, epochs: int = 10_000) -> TrainingRun:
        return self.model.train(self.inputs, self.targets, epochs)

    def predict(self, in1: int, in2: int) -> float:
        """Raw model output for one input pair (a float, roughly 0..1)."""
        return float(self.model.predict([in1, in2])[0, 0])

    def results(self) -> list[Row]:
        """One row per truth-table line."""
        out = self.model.predict(self.inputs)[:, 0]
        return [
            Row(int(a), int(b), int(t), float(p))
            for (a, b), t, p in zip(self.inputs, self.targets[:, 0], out, strict=True)
        ]

    def accuracy(self) -> float:
        """Fraction of truth-table rows the model gets right after rounding at 0.5."""
        rows = self.results()
        return sum(r.correct for r in rows) / len(rows)
