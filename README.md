# neural-network-logicgates

A perceptron and a tiny neural network learning AND, OR, NAND, NOR and XOR, in plain numpy.

[![CI](https://github.com/guilyx/neural-network-logicgates/actions/workflows/ci.yml/badge.svg)](https://github.com/guilyx/neural-network-logicgates/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-8b95f0?style=flat)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-8b95f0?style=flat)](.github/workflows/ci.yml)

![Decision boundaries: the perceptron learns four gates and fails XOR; the network learns all five](docs/decision-boundaries.png)

## Learn from this project

[**docs/LEARNING.md**](docs/LEARNING.md): why one neuron can't learn XOR, what a hidden layer buys you, and how backpropagation works (and how to check it). 17 flashcards and 5 exercises.

## Quick start

```bash
pip install -r requirements.txt
python src/main.py gate=xor mode=network seed=0
python src/main.py gate=xor mode=perceptron   # watch it fail
```

Options: `gate=and|or|nand|nor|xor`, `mode=network|perceptron`, `activation=sigmoid|tanh`, `epochs=10000`, `lr=…`, `seed=0`, `in1=1 in2=0`.

```
XOR with a network (sigmoid), 10000 epochs
trained in 0.23s, final MSE 0.0011

  0 0 -> 0.028  (want 0)  ok
  0 1 -> 0.970  (want 1)  ok
  1 0 -> 0.962  (want 1)  ok
  1 1 -> 0.036  (want 0)  ok
```

## What's inside

- `lib/network.py`: `Perceptron` (one neuron) and `NeuralNetwork` (2 → 4 → 1), trained by gradient descent on mean squared error.
- `lib/gate_predictions.py`: the truth tables and `LogicGate`, which trains a model on one gate.
- `scripts/plot_boundaries.py`: draws the picture above (`pip install matplotlib`).

## Develop

```bash
pip install -r requirements.txt -r requirements-dev.txt
ruff check . && ruff format --check .
pytest -q
```

The tests check that the network learns every gate, that the perceptron learns the four linear ones and can never get XOR right, and that backprop matches a numerical gradient.

## License

MIT
