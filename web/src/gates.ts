/** Truth tables, as in src/logicgates/gates.py. */
import type { Matrix } from './network';

export type Gate = 'and' | 'or' | 'nand' | 'nor' | 'xor';
export const GATES: readonly Gate[] = ['and', 'or', 'nand', 'nor', 'xor'];

export const INPUTS: Matrix = [
  [0, 0],
  [0, 1],
  [1, 0],
  [1, 1],
];

export const TRUTH_TABLES: Record<Gate, readonly [number, number, number, number]> = {
  and: [0, 0, 0, 1],
  or: [0, 1, 1, 1],
  nand: [1, 1, 1, 0],
  nor: [1, 0, 0, 0],
  xor: [0, 1, 1, 0],
};

export const targets = (gate: Gate): Matrix => TRUTH_TABLES[gate].map((t) => [t]);
export const linearlySeparable = (gate: Gate): boolean => gate !== 'xor';

/** Fraction of rows right after rounding the output at 0.5. */
export function accuracy(outputs: Matrix, gate: Gate): number {
  const t = TRUTH_TABLES[gate];
  return outputs.filter((row, i) => row[0]! >= 0.5 === (t[i] === 1)).length / outputs.length;
}
