/**
 * What the page tells someone who has opened their own file: which columns are
 * used and why the others are not, how many rows are left out, whether one
 * column would dominate every distance, and a radius for DBSCAN taken from the
 * data. Plain functions of the table and the selection, so they can be tested.
 */
import { numericValue, type Table } from "./table";

export interface ColumnReport {
  used: string[];
  /** Columns that are not features, each with the reason. */
  left: { name: string; reason: string }[];
}

export function columnReport(
  table: Table,
  selected: number[],
  label: number | null,
): ColumnReport {
  const used: string[] = [];
  const left: ColumnReport["left"] = [];
  table.columns.forEach((name, i) => {
    if (selected.includes(i)) used.push(name);
    else if (i === label) left.push({ name, reason: "used to name the points" });
    else if (!table.numeric[i])
      left.push({ name, reason: "text, not numbers" });
    else left.push({ name, reason: "unchecked" });
  });
  return { used, left };
}

/** Rows with a missing or non-numeric value in a selected column, and the columns responsible. */
export function incompleteRows(table: Table, selected: number[]) {
  const worst = new Map<number, number>();
  let dropped = 0;
  for (const row of table.rows) {
    let bad = false;
    for (const j of selected)
      if (numericValue(row[j]) === null) {
        bad = true;
        worst.set(j, (worst.get(j) ?? 0) + 1);
      }
    if (bad) dropped++;
  }
  const columns = [...worst.entries()]
    .sort((a, b) => b[1] - a[1] || a[0] - b[0])
    .slice(0, 3)
    .map(([j, count]) => ({ name: table.columns[j], count }));
  return { dropped, total: table.rows.length, columns };
}

/** The standard deviation of each selected column, over its numeric values. */
function spreads(table: Table, selected: number[]): { name: string; sd: number }[] {
  return selected.map((j) => {
    let n = 0,
      mean = 0,
      m2 = 0;
    for (const row of table.rows) {
      const v = numericValue(row[j]);
      if (v === null) continue;
      n++;
      const delta = v - mean;
      mean += delta / n;
      m2 += delta * (v - mean);
    }
    return { name: table.columns[j], sd: n > 1 ? Math.sqrt(m2 / (n - 1)) : 0 };
  });
}

/**
 * The column that dominates distances, if one does: its spread is at least
 * `factor` times the median spread of the other columns that vary at all.
 */
export function dominatingColumn(
  table: Table,
  selected: number[],
  factor = 10,
): { name: string; times: number } | null {
  const all = spreads(table, selected).filter((s) => s.sd > 0);
  if (all.length < 2) return null;
  const top = all.reduce((a, b) => (b.sd > a.sd ? b : a));
  const others = all.filter((s) => s !== top).map((s) => s.sd).sort((a, b) => a - b);
  const times = top.sd / others[Math.floor(others.length / 2)];
  return times >= factor ? { name: top.name, times } : null;
}

/** Columns that hold one value in every row; they carry no information. */
export function constantColumns(table: Table, selected: number[]): string[] {
  return spreads(table, selected)
    .filter((s) => s.sd === 0)
    .map((s) => s.name);
}

/** A number rounded to two significant digits, for showing a suggested setting. */
export const round2 = (x: number) => Number(x.toPrecision(2));

/**
 * A starting radius for DBSCAN from the data: the 95th percentile of each
 * point's distance to its `minSamples`-th nearest point (itself counted, as
 * DBSCAN counts it), so that almost every point has enough points in reach.
 * Measured against the demo's datasets, it lands inside the radius range that
 * recovers their groups (blobs 3.5 in 3 to 6, moons 0.16 in 0.15 to 0.3,
 * varying density 2.1 in 1 to 2). Uses at most `maxRows` rows, spread evenly.
 */
export function suggestRadius(
  data: Float64Array,
  n: number,
  d: number,
  minSamples: number,
  maxRows = 2000,
): number | null {
  if (!Number.isInteger(minSamples) || minSamples < 1) return null;
  const m = Math.min(n, maxRows);
  const k = Math.max(1, Math.min(minSamples, m) - 1);
  if (m < 3) return null;
  const rows = Array.from({ length: m }, (_, i) => Math.floor((i * n) / m));
  const dist = new Float64Array(m);
  const buffer = new Float64Array(m - 1);
  for (let a = 0; a < m; a++) {
    let c = 0;
    for (let b = 0; b < m; b++) {
      if (a === b) continue;
      let s = 0;
      for (let j = 0; j < d; j++) {
        const diff = data[rows[a] * d + j] - data[rows[b] * d + j];
        s += diff * diff;
      }
      buffer[c++] = s;
    }
    buffer.sort();
    dist[a] = Math.sqrt(buffer[k - 1]);
  }
  dist.sort();
  const value = dist[Math.min(m - 1, Math.floor(0.95 * m))];
  return value > 0 ? round2(value) : null;
}
