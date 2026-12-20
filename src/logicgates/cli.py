"""Command line: train a model on a gate, draw the decision boundaries, or export fixtures."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from logicgates import __version__
from logicgates.gates import Gate, LogicGate, Mode
from logicgates.network import Activation

log = logging.getLogger("logicgates")


def _train(args: argparse.Namespace) -> int:
    model = LogicGate(args.gate, args.activation, args.mode, args.lr, args.hidden, args.seed)
    print(f"{model.gate.upper()} with a {model.mode} ({args.activation}), {args.epochs} epochs")
    run = model.train(args.epochs)
    log.info("trained in %.2fs", run.seconds)
    print(f"final MSE {run.final_loss:.4f}\n")
    for row in model.results():
        mark = "ok" if row.correct else "WRONG"
        print(f"  {row.in1} {row.in2} -> {row.predicted:.3f}  (want {row.expected})  {mark}")
    print(f"\naccuracy {model.accuracy():.0%}")
    return 0 if model.accuracy() == 1.0 else 1


def _plot(args: argparse.Namespace) -> int:
    try:
        from logicgates.plot import plot_boundaries
    except ImportError:
        log.error("plotting needs matplotlib: uv sync --extra plot")
        return 2
    plot_boundaries(Path(args.out), Activation(args.activation), args.epochs, args.seed)
    print(f"wrote {args.out}")
    return 0


def _fixtures(args: argparse.Namespace) -> int:
    from logicgates.fixtures import write

    write(Path(args.out))
    print(f"wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="logicgates", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train on one gate and print its truth table")
    train.add_argument("gate", type=Gate, choices=list(Gate))
    train.add_argument("--mode", type=Mode, choices=list(Mode), default=Mode.NETWORK)
    train.add_argument("--activation", type=Activation, choices=list(Activation), default=Activation.SIGMOID)
    train.add_argument("--epochs", type=int, default=10_000)
    train.add_argument("--lr", type=float, default=None, help="learning rate (default: 0.5 sigmoid, 0.1 tanh)")
    train.add_argument("--hidden", type=int, default=4, help="hidden neurons (network mode)")
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("-v", "--verbose", action="store_true", help="log the training time")
    train.set_defaults(func=_train)

    plot = sub.add_parser("plot", help="draw every model's decision boundary (needs matplotlib)")
    plot.add_argument("--out", default="docs/decision-boundaries.png")
    plot.add_argument("--activation", type=Activation, choices=list(Activation), default=Activation.SIGMOID)
    plot.add_argument("--epochs", type=int, default=10_000)
    plot.add_argument("--seed", type=int, default=0)
    plot.set_defaults(func=_plot)

    fixtures = sub.add_parser("fixtures", help="write reference runs for the web port's tests")
    fixtures.add_argument("--out", default="web/tests/fixtures/reference.json")
    fixtures.set_defaults(func=_fixtures)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING, format="%(message)s"
    )
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
