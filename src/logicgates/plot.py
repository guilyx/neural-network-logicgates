"""Plot what each model learned: its output over the unit square, for every gate.

Top row: a single perceptron. Bottom row: the network with a hidden layer.
The white line is the decision boundary (output = 0.5); filled dots are the 1s of the truth table.
Run it with `logicgates plot` (needs the `plot` extra: matplotlib).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from logicgates.gates import Gate, LogicGate, Mode
from logicgates.network import Activation

# Ink & Iris (guilyx/branding)
BG, RAISED, LINE, HEADING, BODY, ACCENT = "#0d0e12", "#15171d", "#252833", "#e4e6ec", "#a5aab8", "#8b95f0"
CMAP = LinearSegmentedColormap.from_list("ink-iris", [RAISED, ACCENT])
GATES = list(Gate)


def plot_boundaries(out: Path, activation: Activation, epochs: int = 10_000, seed: int = 0) -> None:
    grid = np.linspace(-0.25, 1.25, 200)
    xx, yy = np.meshgrid(grid, grid)
    points = np.column_stack([xx.ravel(), yy.ravel()])

    fig, axes = plt.subplots(2, len(GATES), figsize=(13, 6.2), facecolor=BG)
    for row, mode in enumerate(Mode):
        for col, gate in enumerate(GATES):
            ax = axes[row, col]
            model = LogicGate(gate, activation, mode=mode, seed=seed)
            model.train(epochs)
            zz = model.model.predict(points).reshape(xx.shape)
            ax.contourf(xx, yy, zz, levels=np.linspace(min(zz.min(), 0), max(zz.max(), 1), 21), cmap=CMAP)
            ax.contour(xx, yy, zz, levels=[0.5], colors=HEADING, linewidths=1.5)
            for (a, b), target in zip(model.inputs, gate.outputs, strict=True):
                ax.scatter(a, b, s=120, c=HEADING if target else BG, edgecolors=HEADING, linewidths=1.8, zorder=3)
            ok = model.accuracy() == 1.0
            ax.set_title(
                f"{gate.upper()}  {'learned' if ok else f'{model.accuracy():.0%} right'}",
                color=HEADING if ok else "#f0a08b",
                fontsize=11,
                family="monospace",
            )
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.tick_params(colors=BODY, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color(LINE)
            ax.set_aspect("equal")
        label = "single perceptron" if mode is Mode.PERCEPTRON else "network, 1 hidden layer"
        axes[row, 0].set_ylabel(label, color=BODY, fontsize=10, family="monospace")

    fig.suptitle(
        f"What each model learned ({activation}, {epochs} epochs, seed {seed})",
        color=HEADING,
        fontsize=13,
        family="monospace",
    )
    fig.text(
        0.5,
        0.01,
        "filled dot: gate outputs 1    hollow dot: gate outputs 0    "
        "white line: model output = 0.5    brighter = higher output",
        ha="center",
        color=BODY,
        fontsize=9,
        family="monospace",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=BG)
    plt.close(fig)
