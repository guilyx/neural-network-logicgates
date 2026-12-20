"""A perceptron and a tiny neural network learning logic gates, in plain numpy."""

from logicgates.gates import Gate, LogicGate, Mode, Row, truth_table
from logicgates.network import Activation, NeuralNetwork, Perceptron, TrainingRun, mse

__version__ = "2.0.0"

__all__ = [
    "Activation",
    "Gate",
    "LogicGate",
    "Mode",
    "NeuralNetwork",
    "Perceptron",
    "Row",
    "TrainingRun",
    "mse",
    "truth_table",
]
