"""Plot what each model learned: its output over the unit square, for every gate.

    python scripts/plot_boundaries.py [--activation sigmoid|tanh] [--out docs/decision-boundaries.png]

Top row: a single perceptron. Bottom row: the network with a hidden layer.
The white line is the decision boundary (output = 0.5); filled dots are the 1s of the truth table.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.gate_predictions import TRUTH_TABLES, LogicGate  # noqa: E402

# Ink & Iris (guilyx/branding)
BG, RAISED, LINE, HEADING, BODY, ACCENT = "#0d0e12", "#15171d", "#252833", "#e4e6ec", "#a5aab8", "#8b95f0"
CMAP = LinearSegmentedColormap.from_list("ink-iris", [RAISED, ACCENT])
GATES = ["and", "or", "nand", "nor", "xor"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activation", default="sigmoid", choices=["sigmoid", "tanh"])
    parser.add_argument("--epochs", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="docs/decision-boundaries.png")
    args = parser.parse_args()

    grid = np.linspace(-0.25, 1.25, 200)
    xx, yy = np.meshgrid(grid, grid)
    points = np.column_stack([xx.ravel(), yy.ravel()])

    fig, axes = plt.subplots(2, len(GATES), figsize=(13, 6.2), facecolor=BG)
    for row, mode in enumerate(["perceptron", "network"]):
        for col, gate in enumerate(GATES):
            ax = axes[row, col]
            model = LogicGate(gate, args.activation, mode=mode, seed=args.seed)
            model.train(args.epochs)
            zz = model.model.predict(points).reshape(xx.shape)
            ax.contourf(xx, yy, zz, levels=np.linspace(min(zz.min(), 0), max(zz.max(), 1), 21), cmap=CMAP)
            ax.contour(xx, yy, zz, levels=[0.5], colors=HEADING, linewidths=1.5)
            for (a, b), target in zip(model.inputs, TRUTH_TABLES[gate], strict=True):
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
        label = "single perceptron" if mode == "perceptron" else "network, 1 hidden layer"
        axes[row, 0].set_ylabel(label, color=BODY, fontsize=10, family="monospace")

    fig.suptitle(
        f"What each model learned ({args.activation}, {args.epochs} epochs, seed {args.seed})",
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
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor=BG)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
