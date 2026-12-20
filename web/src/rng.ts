/**
 * Seeded random numbers for the starting weights (mulberry32).
 * numpy's default_rng uses PCG64, so seed 3 here is NOT the same network as
 * seed 3 in Python. The maths after initialisation is identical: the tests
 * load Python's starting weights and compare every number after training.
 */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A rows x cols matrix of uniform values in [low, high). */
export function uniform(
  rand: () => number,
  rows: number,
  cols: number,
  low = -1,
  high = 1,
): number[][] {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => low + (high - low) * rand()),
  );
}
