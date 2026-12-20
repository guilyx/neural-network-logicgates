/**
 * Port of src/logicgates/network.py (the reference implementation).
 * Same model, same update rule, same order of operations; matrices are number[][].
 */
import { mulberry32, uniform } from './rng';

export type Matrix = number[][];
export type ActivationName = 'sigmoid' | 'tanh';

interface Activation {
  f: (z: number) => number;
  /** Derivative written in terms of the OUTPUT a = f(z), as backprop has it. */
  prime: (a: number) => number;
  defaultLearningRate: number;
}

export const ACTIVATIONS: Record<ActivationName, Activation> = {
  sigmoid: {
    f: (z) => 1 / (1 + Math.exp(-z)),
    prime: (a) => a * (1 - a),
    defaultLearningRate: 0.5,
  },
  // tanh's gradient is up to 4x steeper than sigmoid's, so it wants smaller steps.
  tanh: { f: (z) => Math.tanh(z), prime: (a) => 1 - a ** 2, defaultLearningRate: 0.1 },
};

// ---------- tiny matrix helpers ----------
export function matmul(a: Matrix, b: Matrix): Matrix {
  const inner = b.length;
  const cols = b[0]?.length ?? 0;
  return a.map((row) => {
    const out = new Array<number>(cols).fill(0);
    for (let k = 0; k < inner; k++) {
      const v = row[k]!;
      const bk = b[k]!;
      for (let j = 0; j < cols; j++) out[j]! += v * bk[j]!;
    }
    return out;
  });
}
export const transpose = (m: Matrix): Matrix => (m[0] ?? []).map((_, j) => m.map((row) => row[j]!));
/** a + b, broadcasting a single-row b over every row of a (like numpy). */
const addRow = (a: Matrix, b: Matrix): Matrix => a.map((row) => row.map((v, j) => v + b[0]![j]!));
const map = (m: Matrix, f: (v: number) => number): Matrix => m.map((row) => row.map(f));
const zip = (a: Matrix, b: Matrix, f: (x: number, y: number) => number): Matrix =>
  a.map((row, i) => row.map((v, j) => f(v, b[i]![j]!)));
const sumRows = (m: Matrix): Matrix => [
  (m[0] ?? []).map((_, j) => m.reduce((s, row) => s + row[j]!, 0)),
];
const clone = (m: Matrix): Matrix => m.map((row) => [...row]);
/** param -= lr * grad, in place. */
function descend(param: Matrix, grad: Matrix, lr: number): void {
  param.forEach((row, i) => row.forEach((v, j) => (row[j] = v - lr * grad[i]![j]!)));
}

export function mse(predicted: Matrix, target: Matrix): number {
  let s = 0;
  let n = 0;
  predicted.forEach((row, i) =>
    row.forEach((v, j) => {
      s += (v - target[i]![j]!) ** 2;
      n++;
    }),
  );
  return s / n;
}

export interface Model {
  readonly activation: ActivationName;
  learningRate: number;
  readonly losses: number[];
  predict(x: Matrix): Matrix;
  /** One gradient descent update on the whole batch; returns the loss before it. */
  step(x: Matrix, y: Matrix): number;
}

export interface PerceptronParams {
  weights: Matrix;
  bias: Matrix;
}

/** One neuron: y = f(x . w + b). It can only draw a straight line. */
export class Perceptron implements Model {
  readonly losses: number[] = [];
  private readonly act: Activation;

  constructor(
    readonly activation: ActivationName,
    public learningRate: number,
    readonly params: PerceptronParams,
  ) {
    this.act = ACTIVATIONS[activation];
  }

  static create(activation: ActivationName, seed: number, learningRate?: number): Perceptron {
    const rand = mulberry32(seed);
    const lr = learningRate ?? ACTIVATIONS[activation].defaultLearningRate;
    return new Perceptron(activation, lr, { weights: uniform(rand, 2, 1), bias: [[0]] });
  }

  predict(x: Matrix): Matrix {
    return map(addRow(matmul(x, this.params.weights), this.params.bias), this.act.f);
  }

  step(x: Matrix, y: Matrix): number {
    const out = this.predict(x);
    const n = x.length;
    const delta = zip(
      zip(out, y, (o, t) => o - t),
      map(out, this.act.prime),
      (e, p) => (e * p) / n,
    );
    descend(this.params.weights, matmul(transpose(x), delta), this.learningRate);
    descend(this.params.bias, sumRows(delta), this.learningRate);
    const loss = mse(out, y);
    this.losses.push(loss);
    return loss;
  }
}

export interface NetworkParams {
  w1: Matrix;
  b1: Matrix;
  w2: Matrix;
  b2: Matrix;
}

/** 2 inputs -> `hidden` neurons -> 1 output. The hidden layer is what lets it learn XOR. */
export class NeuralNetwork implements Model {
  readonly losses: number[] = [];
  private readonly act: Activation;

  constructor(
    readonly activation: ActivationName,
    public learningRate: number,
    readonly params: NetworkParams,
  ) {
    this.act = ACTIVATIONS[activation];
  }

  static create(
    activation: ActivationName,
    hidden: number,
    seed: number,
    learningRate?: number,
  ): NeuralNetwork {
    if (hidden < 1) throw new Error('hidden must be at least 1');
    const rand = mulberry32(seed);
    const lr = learningRate ?? ACTIVATIONS[activation].defaultLearningRate;
    return new NeuralNetwork(activation, lr, {
      w1: uniform(rand, 2, hidden),
      b1: [new Array<number>(hidden).fill(0)],
      w2: uniform(rand, hidden, 1),
      b2: [[0]],
    });
  }

  get hidden(): number {
    return this.params.b1[0]!.length;
  }

  forward(x: Matrix): { hidden: Matrix; out: Matrix } {
    const p = this.params;
    const hidden = map(addRow(matmul(x, p.w1), p.b1), this.act.f);
    const out = map(addRow(matmul(hidden, p.w2), p.b2), this.act.f);
    return { hidden, out };
  }

  predict(x: Matrix): Matrix {
    return this.forward(x).out;
  }

  step(x: Matrix, y: Matrix): number {
    const p = this.params;
    const { hidden, out } = this.forward(x);
    const n = x.length;
    // Backpropagation: push the error back through the layers with the chain rule.
    const deltaOut = zip(
      zip(out, y, (o, t) => o - t),
      map(out, this.act.prime),
      (e, d) => (e * d) / n,
    );
    const deltaHidden = zip(
      matmul(deltaOut, transpose(p.w2)),
      map(hidden, this.act.prime),
      (e, d) => e * d,
    );
    descend(p.w2, matmul(transpose(hidden), deltaOut), this.learningRate);
    descend(p.b2, sumRows(deltaOut), this.learningRate);
    descend(p.w1, matmul(transpose(x), deltaHidden), this.learningRate);
    descend(p.b1, sumRows(deltaHidden), this.learningRate);
    const loss = mse(out, y);
    this.losses.push(loss);
    return loss;
  }

  snapshot(): NetworkParams {
    return {
      w1: clone(this.params.w1),
      b1: clone(this.params.b1),
      w2: clone(this.params.w2),
      b2: clone(this.params.b2),
    };
  }
}
