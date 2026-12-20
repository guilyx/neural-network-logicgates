import { describe, expect, it } from 'vitest';
import reference from './fixtures/reference.json';
import { accuracy, GATES, INPUTS, targets, type Gate } from '../src/gates';
import {
  ACTIVATIONS,
  NeuralNetwork,
  Perceptron,
  type ActivationName,
  type Matrix,
  type Model,
} from '../src/network';

interface ReferenceCase {
  gate: Gate;
  mode: 'perceptron' | 'network';
  activation: ActivationName;
  hidden: number;
  learningRate: number;
  epochs: number;
  start: Record<string, Matrix>;
  end: Record<string, Matrix>;
  losses: Record<string, number>;
  predictions: number[];
}

// JSON imports are typed from their contents; this file is written by `logicgates fixtures`.
const cases = reference as unknown as ReferenceCase[];

function fromStart(c: ReferenceCase): Model & { params: object } {
  const s = structuredClone(c.start);
  return c.mode === 'perceptron'
    ? new Perceptron(c.activation, c.learningRate, { weights: s.weights!, bias: s.bias! })
    : new NeuralNetwork(c.activation, c.learningRate, {
        w1: s.w1!,
        b1: s.b1!,
        w2: s.w2!,
        b2: s.b2!,
      });
}

function expectClose(actual: Matrix, expected: Matrix): void {
  expect(actual.length).toBe(expected.length);
  actual.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(expected[i]![j]!, 10)));
}

describe('port of src/logicgates/network.py', () => {
  it('has reference runs to compare against', () => {
    expect(cases.length).toBeGreaterThanOrEqual(12);
  });

  it.each(
    cases.map(
      (c) => [`${c.mode}${c.hidden ? ` h=${c.hidden}` : ''} ${c.activation} ${c.gate}`, c] as const,
    ),
  )('%s: same weights, losses and outputs as Python after training', (_, c) => {
    const model = fromStart(c);
    const y = targets(c.gate);
    for (let e = 0; e < c.epochs; e++) model.step(INPUTS, y);
    for (const [epoch, loss] of Object.entries(c.losses)) {
      expect(model.losses[Number(epoch)]).toBeCloseTo(loss, 10);
    }
    for (const [name, value] of Object.entries(c.end)) {
      expectClose((model.params as Record<string, Matrix>)[name]!, value);
    }
    model.predict(INPUTS).forEach((row, i) => expect(row[0]).toBeCloseTo(c.predictions[i]!, 10));
  });
});

describe('what the models can learn', () => {
  const train = (model: Model, gate: Gate, epochs: number): number => {
    const y = targets(gate);
    for (let e = 0; e < epochs; e++) model.step(INPUTS, y);
    return accuracy(model.predict(INPUTS), gate);
  };

  it.each(GATES.filter((g) => g !== 'xor'))('a perceptron learns %s', (gate) => {
    expect(train(Perceptron.create('sigmoid', 1), gate, 5000)).toBe(1);
  });

  it.each([1, 2, 3, 4, 5])('a perceptron never gets XOR right (seed %i)', (seed) => {
    expect(train(Perceptron.create('sigmoid', seed), 'xor', 3000)).toBeLessThanOrEqual(0.75);
  });

  it.each(['sigmoid', 'tanh'] as const)('the default network learns XOR with %s', (act) => {
    expect(train(NeuralNetwork.create(act, 4, 1), 'xor', 10000)).toBe(1);
  });

  it('uses smaller default steps for tanh', () => {
    expect(ACTIVATIONS.tanh.defaultLearningRate).toBeLessThan(
      ACTIVATIONS.sigmoid.defaultLearningRate,
    );
  });

  it('is deterministic for a seed', () => {
    expect(NeuralNetwork.create('tanh', 3, 9).params).toEqual(
      NeuralNetwork.create('tanh', 3, 9).params,
    );
    expect(NeuralNetwork.create('tanh', 3, 9).params).not.toEqual(
      NeuralNetwork.create('tanh', 3, 10).params,
    );
  });

  it('rejects an empty hidden layer', () => {
    expect(() => NeuralNetwork.create('sigmoid', 0, 1)).toThrow(/hidden/);
  });
});
