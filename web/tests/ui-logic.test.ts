import { describe, expect, it } from 'vitest';
import { contour } from '../src/contour';
import { DEFAULTS, fromHash, toHash } from '../src/state';
import { mulberry32 } from '../src/rng';

describe('contour', () => {
  it('finds a vertical line through a left-to-right ramp', () => {
    const field = Array.from({ length: 5 }, () => [0, 0.25, 0.5, 0.75, 1]);
    const segs = contour(field, 0.6);
    expect(segs).toHaveLength(4);
    for (const [[x1], [x2]] of segs) {
      expect(x1).toBeCloseTo(2.4);
      expect(x2).toBeCloseTo(2.4);
    }
  });

  it('returns nothing when the field never crosses the level', () => {
    expect(
      contour(
        [
          [0, 0.1],
          [0.2, 0.3],
        ],
        0.5,
      ),
    ).toEqual([]);
  });

  it('draws a closed loop around a bump', () => {
    const field = [
      [0, 0, 0],
      [0, 1, 0],
      [0, 0, 0],
    ];
    expect(contour(field, 0.5)).toHaveLength(4);
  });
});

describe('url state', () => {
  it('round-trips', () => {
    const s = {
      gate: 'nand',
      mode: 'perceptron',
      activation: 'tanh',
      hidden: 3,
      learningRate: 0.2,
      seed: 42,
    } as const;
    expect(fromHash(toHash(s))).toEqual(s);
  });

  it('falls back to defaults on junk', () => {
    expect(fromHash('#gate=xnor&mode=cnn&act=relu&hidden=abc&lr=&seed=')).toEqual(DEFAULTS);
  });

  it('clamps numbers into range', () => {
    const s = fromHash('#hidden=99&lr=50&seed=-7');
    expect(s.hidden).toBe(8);
    expect(s.learningRate).toBe(2);
    expect(s.seed).toBe(7);
  });
});

describe('rng', () => {
  it('is in [0, 1) and repeatable', () => {
    const a = mulberry32(5);
    const b = mulberry32(5);
    for (let i = 0; i < 1000; i++) {
      const v = a();
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
      expect(b()).toBe(v);
    }
  });
});
