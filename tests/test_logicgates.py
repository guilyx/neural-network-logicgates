"""The models learn the gates they should, and the perceptron fails XOR for the right reason."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from logicgates import Activation, Gate, LogicGate, Mode, NeuralNetwork, Perceptron, mse, truth_table
from logicgates.network import Array, sigmoid, tanh

LINEAR_GATES = [g for g in Gate if g.linearly_separable]


@pytest.mark.parametrize("activation", list(Activation))
@pytest.mark.parametrize("gate", LINEAR_GATES)
def test_perceptron_learns_linearly_separable_gates(gate: Gate, activation: Activation) -> None:
    model = LogicGate(gate, activation, Mode.PERCEPTRON, seed=0)
    model.train(5_000)
    assert model.accuracy() == 1.0


@pytest.mark.parametrize("activation", list(Activation))
@pytest.mark.parametrize("seed", range(5))
def test_perceptron_can_never_learn_xor(activation: Activation, seed: int) -> None:
    # A perceptron's decision boundary is a straight line, and no line splits XOR's
    # four points correctly. At best it gets 3 of 4 right, whatever the seed.
    model = LogicGate(Gate.XOR, activation, Mode.PERCEPTRON, seed=seed)
    run = model.train(5_000)
    assert model.accuracy() <= 0.75
    assert run.final_loss > 0.15


@pytest.mark.parametrize("activation", list(Activation))
@pytest.mark.parametrize("gate", list(Gate))
def test_network_learns_every_gate_including_xor(gate: Gate, activation: Activation) -> None:
    model = LogicGate(gate, activation, Mode.NETWORK, seed=0)
    run = model.train(10_000)
    assert model.accuracy() == 1.0
    assert run.final_loss < 0.02
    for row in model.results():
        assert abs(row.predicted - row.expected) < 0.25


def test_training_lowers_the_loss() -> None:
    x, y = truth_table("xor")
    net = NeuralNetwork("sigmoid", seed=1)
    net.train(x, y, 2_000)
    assert net.losses[-1] < net.losses[0]


def test_train_until_stops_at_the_target_loss() -> None:
    x, y = truth_table(Gate.XOR)
    net = NeuralNetwork(Activation.TANH, seed=0)
    assert net.train_until(x, y, target_loss=1e-3, max_epochs=50_000)
    assert len(net.losses) < 50_000
    assert mse(net.predict(x), y) < 1e-3


def _numerical_gradients(net: NeuralNetwork, x: Array, y: Array, eps: float = 1e-6) -> dict[str, Array]:
    def loss() -> float:
        # step() minimises MSE/2 (the factor 2 is folded into the learning rate)
        return 0.5 * mse(net.forward(x)[2], y)

    grads: dict[str, Array] = {}
    for name in ("w1", "b1", "w2", "b2"):
        param: Array = getattr(net, name)
        grad = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            up = loss()
            param[idx] = old - eps
            down = loss()
            param[idx] = old
            grad[idx] = (up - down) / (2 * eps)
        grads[name] = grad
    return grads


@settings(max_examples=25, deadline=None)
@given(
    activation=st.sampled_from(list(Activation)),
    hidden=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    gate=st.sampled_from(list(Gate)),
)
def test_backprop_matches_numerical_gradient(activation: Activation, hidden: int, seed: int, gate: Gate) -> None:
    """Gradient check: backprop's update must equal -lr * dLoss/dw measured by finite differences."""
    x, y = truth_table(gate)
    net = NeuralNetwork(activation, learning_rate=1.0, hidden=hidden, seed=seed)
    numeric = _numerical_gradients(net, x, y)
    before = {name: getattr(net, name).copy() for name in numeric}
    net.step(x, y)
    for name, grad in numeric.items():
        np.testing.assert_allclose(getattr(net, name) - before[name], -grad, rtol=1e-4, atol=1e-8)


@given(st.floats(min_value=-30, max_value=30))
def test_activation_ranges(z: float) -> None:
    s = float(sigmoid(np.array(z))[()])
    t = float(tanh(np.array(z))[()])
    assert 0.0 <= s <= 1.0
    assert -1.0 <= t <= 1.0
    # tanh is a stretched sigmoid: tanh(z) = 2 * sigmoid(2z) - 1
    assert t == pytest.approx(2 * float(sigmoid(np.array(2 * z))[()]) - 1, abs=1e-12)


def test_same_seed_same_model() -> None:
    a = NeuralNetwork(seed=3)
    b = NeuralNetwork(seed=3)
    np.testing.assert_array_equal(a.w1, b.w1)
    np.testing.assert_array_equal(a.w2, b.w2)


def test_predict_accepts_one_sample_or_a_batch() -> None:
    model = Perceptron(seed=0)
    assert model.predict([0, 1]).shape == (1, 1)
    assert model.predict(np.zeros((4, 2))).shape == (4, 1)


def test_unknown_names_raise_clear_errors() -> None:
    with pytest.raises(ValueError, match="unknown gate"):
        LogicGate("xnor")
    with pytest.raises(ValueError, match="unknown mode"):
        LogicGate("and", mode="cnn")
    with pytest.raises(ValueError, match="unknown activation"):
        LogicGate("and", activation="relu")
    with pytest.raises(ValueError, match="hidden"):
        NeuralNetwork(hidden=0)


def test_gate_names_are_case_insensitive() -> None:
    model = LogicGate("XOR", "Sigmoid", mode="Network", seed=0)
    model.train(10_000)
    assert round(model.predict(1, 0)) == 1
    assert round(model.predict(1, 1)) == 0
