/**
 * Marching squares: the line where a sampled field crosses `level`.
 * `values[j][i]` is the field at column i, row j. Returns segments in grid
 * coordinates (0..cols-1, 0..rows-1), each point linearly interpolated.
 */
export type Point = [number, number];
export type Segment = [Point, Point];

export function contour(values: number[][], level: number): Segment[] {
  const segments: Segment[] = [];
  const rows = values.length;
  const cols = values[0]?.length ?? 0;
  const at = (i: number, j: number): number => values[j]![i]!;
  // where along an edge from a to b the field equals level (0..1)
  const t = (a: number, b: number): number => (a === b ? 0.5 : (level - a) / (b - a));

  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < cols - 1; i++) {
      const tl = at(i, j);
      const tr = at(i + 1, j);
      const br = at(i + 1, j + 1);
      const bl = at(i, j + 1);
      const code =
        (tl >= level ? 8 : 0) |
        (tr >= level ? 4 : 0) |
        (br >= level ? 2 : 0) |
        (bl >= level ? 1 : 0);
      if (code === 0 || code === 15) continue;
      const top: Point = [i + t(tl, tr), j];
      const right: Point = [i + 1, j + t(tr, br)];
      const bottom: Point = [i + t(bl, br), j + 1];
      const left: Point = [i, j + t(tl, bl)];
      // The 14 crossing cases; 5 and 10 are saddles, split using the cell's mean.
      const mid = (tl + tr + br + bl) / 4 >= level;
      switch (code) {
        case 1:
        case 14:
          segments.push([left, bottom]);
          break;
        case 2:
        case 13:
          segments.push([bottom, right]);
          break;
        case 3:
        case 12:
          segments.push([left, right]);
          break;
        case 4:
        case 11:
          segments.push([top, right]);
          break;
        case 6:
        case 9:
          segments.push([top, bottom]);
          break;
        case 7:
        case 8:
          segments.push([left, top]);
          break;
        case 5:
          if (mid) segments.push([left, top], [bottom, right]);
          else segments.push([left, bottom], [top, right]);
          break;
        case 10:
          if (mid) segments.push([left, bottom], [top, right]);
          else segments.push([left, top], [bottom, right]);
          break;
      }
    }
  }
  return segments;
}
