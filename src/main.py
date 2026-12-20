"""Train a perceptron or a small neural network on a logic gate and print its truth table.

Usage:
    python src/main.py gate=xor mode=network [activation=sigmoid|tanh] [epochs=10000] [lr=0.5]
                          [seed=0] [in1=1 in2=0]
"""

import sys
from os import path

sys.path.append(path.dirname(path.dirname(path.abspath(__file__))))

from lib.gate_predictions import LogicGate  # noqa: E402


def parse_args(argv):
    args = {}
    for arg in argv:
        if "=" not in arg:
            raise SystemExit(f"bad argument {arg!r}: use key=value, e.g. gate=xor mode=network")
        key, value = arg.split("=", 1)
        args[key.lower()] = value
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    gate = args.get("gate", "xor")
    mode = args.get("mode", "network")
    activation = args.get("activation", "sigmoid")
    epochs = int(args.get("epochs", 10_000))
    seed = int(args["seed"]) if "seed" in args else None

    try:
        model = LogicGate(gate, activation, mode, learning_rate=float(args["lr"]) if "lr" in args else None, seed=seed)
    except ValueError as err:
        raise SystemExit(str(err)) from None

    print(f"{gate.upper()} with a {mode} ({activation}), {epochs} epochs")
    loss = model.train(epochs)
    print(f"trained in {model.model.training_time:.2f}s, final MSE {loss:.4f}\n")
    for a, b, expected, predicted in model.results():
        mark = "ok" if (predicted >= 0.5) == bool(expected) else "WRONG"
        print(f"  {a} {b} -> {predicted:.3f}  (want {expected})  {mark}")
    print(f"\naccuracy {model.accuracy():.0%}")

    if "in1" in args and "in2" in args:
        a, b = int(args["in1"]), int(args["in2"])
        print(f"\n{a} {gate.upper()} {b} -> {round(model.predict(a, b))}")


if __name__ == "__main__":
    main()
