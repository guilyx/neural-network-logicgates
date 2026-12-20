# neural-network-logicgates

A perceptron and a tiny neural network learning AND, OR, NAND, NOR and XOR: in plain numpy, and live in your browser.

[![CI](https://github.com/guilyx/neural-network-logicgates/actions/workflows/ci.yml/badge.svg)](https://github.com/guilyx/neural-network-logicgates/actions/workflows/ci.yml)
[![Pages](https://github.com/guilyx/neural-network-logicgates/actions/workflows/pages.yml/badge.svg)](https://github.com/guilyx/neural-network-logicgates/actions/workflows/pages.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-8b95f0?style=flat)](LICENSE)
[![Playground](https://img.shields.io/badge/playground-live-8b95f0?style=flat)](https://guilyx.github.io/neural-network-logicgates/)

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/playground-light.png">
  <img alt="Playground: a 4-neuron network has learned XOR; the decision boundary bends around the two 1s, the loss curve drops, every truth-table row is right" src="docs/playground.png">
</picture>

**Playground:** https://guilyx.github.io/neural-network-logicgates/

## Learn from this project

[**docs/LEARNING.md**](docs/LEARNING.md): why one neuron can't learn XOR, what a hidden layer buys you, how backpropagation works and how to check it, and how to port numerical code safely. 22 flashcards and 7 exercises.

## Playground

Pick a gate, perceptron or network, sigmoid or tanh, 1–8 hidden neurons, a learning rate and a seed, then press train. You see the decision boundary move, the loss on a log scale, the truth table and every weight. Settings live in the URL, so a run can be shared.

It's a port of the Python model ([`web/src/network.ts`](web/src/network.ts)), and the tests check it number for number against Python's results.

```bash
cd web && npm ci && npm run dev
```

## Python

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync
uv run logicgates train xor --seed 0                    # network: learns it
uv run logicgates train xor --mode perceptron --seed 0  # one neuron: can't
uv run logicgates plot                                  # docs/decision-boundaries.png
```

```
XOR with a network (sigmoid), 10000 epochs
final MSE 0.0011

  0 0 -> 0.028  (want 0)  ok
  0 1 -> 0.970  (want 1)  ok
  1 0 -> 0.962  (want 1)  ok
  1 1 -> 0.036  (want 0)  ok
```

`train` options: `--mode network|perceptron`, `--activation sigmoid|tanh`, `--hidden 4`, `--epochs 10000`, `--lr`, `--seed`, `-v`. It exits 1 when the model gets a row wrong.

![Decision boundaries: the perceptron learns four gates and fails XOR; the network learns all five](docs/decision-boundaries.png)

## What's inside

- `src/logicgates/network.py`: `Perceptron` and `NeuralNetwork` (2 → 4 → 1), gradient descent on mean squared error. The reference implementation.
- `src/logicgates/gates.py`: `Gate`, truth tables and `LogicGate`, which trains a model on one gate.
- `src/logicgates/cli.py`, `plot.py`, `fixtures.py`: the command line, the plot, the reference runs for the web tests.
- `web/`: the playground (Vite, TypeScript, no runtime dependencies).

## Develop

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
cd web && npm run check && npm run build
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes: [CHANGELOG.md](CHANGELOG.md).

## License

MIT
