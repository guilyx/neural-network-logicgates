"""Reference runs for the browser port: same starting weights in, same numbers out.

`logicgates fixtures` writes them to web/tests/fixtures/reference.json; the Vitest
suite rebuilds each model from the starting weights, trains it, and compares.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logicgates.gates import Gate, LogicGate, Mode
from logicgates.network import Activation, NeuralNetwork, Perceptron

EPOCHS = 2_000
CHECKPOINTS = (0, 1, 10, 100, 1_000, EPOCHS - 1)


def _params(model: Perceptron | NeuralNetwork) -> dict[str, list[list[float]]]:
    if isinstance(model, Perceptron):
        return {"weights": model.weights.tolist(), "bias": model.bias.tolist()}
    return {"w1": model.w1.tolist(), "b1": model.b1.tolist(), "w2": model.w2.tolist(), "b2": model.b2.tolist()}


def reference_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for mode, hidden in ((Mode.PERCEPTRON, 0), (Mode.NETWORK, 2), (Mode.NETWORK, 4)):
        for activation in Activation:
            for gate in (Gate.AND, Gate.XOR):
                lg = LogicGate(gate, activation, mode, hidden=max(hidden, 1), seed=7)
                start = _params(lg.model)
                lg.train(EPOCHS)
                cases.append(
                    {
                        "gate": gate.value,
                        "mode": mode.value,
                        "activation": activation.value,
                        "hidden": hidden,
                        "learningRate": lg.model.learning_rate,
                        "epochs": EPOCHS,
                        "start": start,
                        "end": _params(lg.model),
                        "losses": {str(i): lg.model.losses[i] for i in CHECKPOINTS},
                        "predictions": lg.model.predict(lg.inputs)[:, 0].tolist(),
                    }
                )
    return cases


def write(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference_cases(), indent=1) + "\n")
