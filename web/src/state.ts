/** Playground settings, and their round trip through the URL hash (shareable links). */
import { GATES, type Gate } from './gates';
import type { ActivationName } from './network';

export type Mode = 'perceptron' | 'network';

export interface Settings {
  gate: Gate;
  mode: Mode;
  activation: ActivationName;
  hidden: number;
  learningRate: number;
  seed: number;
}

export const DEFAULTS: Settings = {
  gate: 'xor',
  mode: 'network',
  activation: 'sigmoid',
  hidden: 4,
  learningRate: 0.5,
  seed: 1,
};

export const HIDDEN_RANGE = [1, 8] as const;
export const LR_RANGE = [0.01, 2] as const;

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

export function toHash(s: Settings): string {
  const p = new URLSearchParams({
    gate: s.gate,
    mode: s.mode,
    act: s.activation,
    hidden: String(s.hidden),
    lr: String(s.learningRate),
    seed: String(s.seed),
  });
  return `#${p.toString()}`;
}

/** Anything missing or invalid falls back to the default. */
export function fromHash(hash: string): Settings {
  const p = new URLSearchParams(hash.replace(/^#/, ''));
  const gate = p.get('gate');
  const mode = p.get('mode');
  const act = p.get('act');
  const num = (key: string): number | null => {
    const raw = p.get(key);
    if (raw === null || raw.trim() === '') return null;
    const v = Number(raw);
    return Number.isFinite(v) ? v : null;
  };
  const hidden = num('hidden');
  const lr = num('lr');
  const seed = num('seed');
  return {
    gate: GATES.includes(gate as Gate) ? (gate as Gate) : DEFAULTS.gate,
    mode: mode === 'perceptron' || mode === 'network' ? mode : DEFAULTS.mode,
    activation: act === 'sigmoid' || act === 'tanh' ? act : DEFAULTS.activation,
    hidden: hidden === null ? DEFAULTS.hidden : clamp(Math.round(hidden), ...HIDDEN_RANGE),
    learningRate: lr === null ? DEFAULTS.learningRate : clamp(lr, ...LR_RANGE),
    seed: seed === null ? DEFAULTS.seed : Math.abs(Math.trunc(seed)) % 2 ** 32,
  };
}
