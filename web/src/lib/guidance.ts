/**
 * What the page tells someone who has opened their own file: which columns are
 * used and why the others are not, how many rows are left out, whether one
 * column would dominate every distance, and a radius for DBSCAN taken from the
 * data. Plain functions of the table and the selection, so they can be tested.
 */
import { numericValue, sampleIndices, type Table } from "./table";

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

/** One feature's name and its standard deviation over the rows the fit uses. */
export interface Spread {
  name: string;
  sd: number;
}

/**
 * The spread of each feature of the prepared rows, the rows a fit actually
 * uses: complete rows, after any sampling, not standardized. (Spread computed
 * column by column over each column's own numbers would describe rows the fit
 * drops.)
 */
export function columnSpreads(
  data: Float64Array,
  n: number,
  d: number,
  names: string[],
): Spread[] {
  const out: Spread[] = [];
  for (let j = 0; j < d; j++) {
    let mean = 0,
      m2 = 0;
    for (let i = 0; i < n; i++) {
      const v = data[i * d + j];
      const delta = v - mean;
      mean += delta / (i + 1);
      m2 += delta * (v - mean);
    }
    out.push({ name: names[j], sd: n > 1 ? Math.sqrt(m2 / (n - 1)) : 0 });
  }
  return out;
}

/**
 * The columns that dominate distances: those whose spread is at least `factor`
 * times the spread of the typical column (the lower median of the columns that
 * vary at all), largest first. Several columns can dominate together.
 */
export function dominatingColumns(
  spreads: Spread[],
  factor = 10,
): { names: string[]; times: number } | null {
  const varying = spreads.filter((s) => s.sd > 0).sort((a, b) => b.sd - a.sd);
  if (varying.length < 2) return null;
  const ascending = varying.map((v) => v.sd).reverse();
  const typical = ascending[Math.floor((ascending.length - 1) / 2)];
  const top = varying.filter((s) => s.sd >= factor * typical);
  return top.length ? { names: top.map((s) => s.name), times: top[0].sd / typical } : null;
}

/** Columns that hold one value in every row used; they carry no information. */
export function constantColumns(spreads: Spread[]): string[] {
  return spreads.filter((s) => s.sd === 0).map((s) => s.name);
}

/** A number rounded up to two significant digits, so a rounded setting still meets what it was chosen for. */
export const ceil2 = (x: number) => {
  const step = 10 ** (Math.floor(Math.log10(x)) - 1);
  return Number((Math.ceil(x / step - 1e-9) * step).toPrecision(2));
};
/** A number rounded to two significant digits, for showing. */
export const round2 = (x: number) => Number(x.toPrecision(2));

export type RadiusMetric = "euclidean" | "manhattan" | "cosine";

function distance(metric: RadiusMetric, data: Float64Array, d: number, a: number, b: number): number {
  let s = 0;
  if (metric === "cosine") {
    let dot = 0,
      na = 0,
      nb = 0;
    for (let j = 0; j < d; j++) {
      const x = data[a * d + j],
        y = data[b * d + j];
      dot += x * y;
      na += x * x;
      nb += y * y;
    }
    // The library's convention: a zero vector is at distance 1 from any other, 0 from a zero vector.
    if (na === 0 || nb === 0) return na === 0 && nb === 0 ? 0 : 1;
    return 1 - dot / Math.sqrt(na * nb);
  }
  for (let j = 0; j < d; j++) {
    const diff = data[a * d + j] - data[b * d + j];
    s += metric === "manhattan" ? Math.abs(diff) : diff * diff;
  }
  return metric === "manhattan" ? s : Math.sqrt(s);
}

/**
 * A starting radius for DBSCAN, from the prepared rows (the rows the fit uses,
 * standardized as it will be) and the distance the fit uses. DBSCAN counts a
 * point itself among its `minSamples`, so a point has enough neighbors when it
 * is within `radius` of its (`minSamples` - 1)-th nearest other point. The
 * radius is the smallest two-significant-digit value for which 95% of the
 * sampled points do (at most `maxRows` rows, drawn with a fixed seed). `null`
 * when no radius means anything: one sample (`minSamples` of 1 makes every point
 * core at any radius), more points required than the sample has, or points that
 * coincide.
 */
export function suggestRadius(
  data: Float64Array,
  n: number,
  d: number,
  minSamples: number,
  metric: RadiusMetric = "euclidean",
  maxRows = 2000,
): { radius: number; rows: number } | null {
  if (!Number.isInteger(minSamples) || minSamples < 2) return null;
  const m = Math.min(n, maxRows);
  if (minSamples > m) return null;
  const rows = m < n ? sampleIndices(n, m, 42) : Array.from({ length: n }, (_, i) => i);
  const k = minSamples - 1;
  const reach = new Float64Array(m);
  const buffer = new Float64Array(m - 1);
  for (let a = 0; a < m; a++) {
    let c = 0;
    for (let b = 0; b < m; b++) if (a !== b) buffer[c++] = distance(metric, data, d, rows[a], rows[b]);
    buffer.sort();
    reach[a] = buffer[k - 1];
  }
  reach.sort();
  const value = reach[Math.min(m - 1, Math.ceil(0.95 * m) - 1)];
  return value > 0 ? { radius: ceil2(value), rows: m } : null;
}
