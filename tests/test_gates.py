"""The models learn the gates they should, and the perceptron fails XOR for the right reason."""

import numpy as np
import pytest

from lib.gate_predictions import TRUTH_TABLES, LogicGate, truth_table
from lib.network import NeuralNetwork, Perceptron, mse

LINEAR_GATES = ["and", "or", "nand", "nor"]
ACTIVATIONS = ["sigmoid", "tanh"]


@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("gate", LINEAR_GATES)
def test_perceptron_learns_linearly_separable_gates(gate, activation):
    model = LogicGate(gate, activation, mode="perceptron", seed=0)
    model.train(5_000)
    assert model.accuracy() == 1.0


@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("seed", range(5))
def test_perceptron_can_never_learn_xor(activation, seed):
    # A perceptron's decision boundary is a straight line, and no line splits XOR's
    # four points correctly. At best it gets 3 of 4 right, whatever the seed.
    model = LogicGate("xor", activation, mode="perceptron", seed=seed)
    loss = model.train(5_000)
    assert model.accuracy() <= 0.75
    assert loss > 0.15


@pytest.mark.parametrize("activation", ACTIVATIONS)
@pytest.mark.parametrize("gate", sorted(TRUTH_TABLES))
def test_network_learns_every_gate_including_xor(gate, activation):
    model = LogicGate(gate, activation, mode="network", seed=0)
    loss = model.train(10_000)
    assert model.accuracy() == 1.0
    assert loss < 0.02
    for _, _, expected, predicted in model.results():
        assert abs(predicted - expected) < 0.25


def test_training_lowers_the_loss():
    x, y = truth_table("xor")
    net = NeuralNetwork("sigmoid", seed=1)
    net.train(x, y, 2_000)
    assert net.losses[-1] < net.losses[0]


def test_train_until_stops_at_the_target_loss():
    x, y = truth_table("xor")
    net = NeuralNetwork("tanh", seed=0)
    assert net.train_until(x, y, target_loss=1e-3, max_epochs=50_000)
    assert len(net.losses) < 50_000
    assert mse(net.predict(x), y) < 1e-3


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_backprop_matches_numerical_gradient(activation):
    """Gradient check: backprop's update must equal -lr * dLoss/dw measured by finite differences."""
    x, y = truth_table("xor")
    net = NeuralNetwork(activation, learning_rate=1.0, hidden=3, seed=2)

    def loss_with(param, idx, value):
        old = param[idx]
        param[idx] = value
        _, _, out = net.forward(x)
        param[idx] = old
        # step() minimises MSE/2 (the factor 2 is folded into the learning rate)
        return 0.5 * mse(out, y)

    eps = 1e-6
    numeric = {}
    for name in ("w1", "b1", "w2", "b2"):
        param = getattr(net, name)
        grad = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            grad[idx] = (loss_with(param, idx, param[idx] + eps) - loss_with(param, idx, param[idx] - eps)) / (2 * eps)
        numeric[name] = grad

    before = {name: getattr(net, name).copy() for name in numeric}
    net.step(x, y)
    for name, grad in numeric.items():
        update = getattr(net, name) - before[name]
        np.testing.assert_allclose(update, -grad, rtol=1e-4, atol=1e-8)


def test_predict_accepts_one_sample_or_a_batch():
    model = Perceptron(seed=0)
    assert model.predict([0, 1]).shape == (1, 1)
    assert model.predict(np.zeros((4, 2))).shape == (4, 1)


def test_unknown_names_raise_clear_errors():
    with pytest.raises(ValueError, match="unknown gate"):
        LogicGate("xnor")
    with pytest.raises(ValueError, match="unknown mode"):
        LogicGate("and", mode="cnn")
    with pytest.raises(ValueError, match="unknown activation"):
        LogicGate("and", activation="relu")


def test_gate_names_are_case_insensitive():
    model = LogicGate("XOR", "Sigmoid", mode="Network", seed=0)
    model.train(10_000)
    assert round(model.predict(1, 0)) == 1
    assert round(model.predict(1, 1)) == 0
