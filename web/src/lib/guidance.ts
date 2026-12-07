/**
 * What the page tells someone who has opened their own file: which columns are
 * used and why the others are not, how many rows are left out, whether one
 * column would dominate every distance, and a radius for DBSCAN taken from the
 * data. Plain functions of the table and the selection, so they can be tested.
 */
import { numericValue, prepare, sampleIndices, type Prepared, type Selection, type Table } from "./table";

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

/**
 * The smallest number with two significant digits that is not below `x`, so a
 * rounded setting still meets what it was chosen for. Never rounds down, however
 * close `x` is to a two-digit value.
 */
export function ceil2(x: number): number {
  let r = Number(x.toPrecision(2));
  for (let i = 0; i < 4 && r < x; i++) {
    const step = 10 ** (Math.floor(Math.log10(r)) - 1);
    r = Number((r + step).toPrecision(2));
  }
  return r;
}
/** A number rounded to two significant digits, for showing. */
export const round2 = (x: number) => Number(x.toPrecision(2));

export type RadiusMetric = "euclidean" | "manhattan" | "cosine";

/**
 * A distance between two rows, accumulated so that large and small coordinates do
 * not overflow or underflow (squares of 1e200 are infinite; 1e-170 squared is 0)
 * and agree with the library's to within rounding. `Infinity` when the distance
 * itself is not representable.
 */
function distance(metric: RadiusMetric, data: Float64Array, d: number, a: number, b: number): number {
  if (metric === "cosine") {
    // The library's expression: half the squared distance between the unit vectors,
    // each normalized after scaling by its largest coordinate. (One minus the dot
    // product loses everything to cancellation for nearly parallel vectors.)
    let sa = 0,
      sb = 0;
    for (let j = 0; j < d; j++) {
      sa = Math.max(sa, Math.abs(data[a * d + j]));
      sb = Math.max(sb, Math.abs(data[b * d + j]));
    }
    // A zero vector is at distance 1 from any other, 0 from a zero vector.
    if (sa === 0 || sb === 0) return sa === 0 && sb === 0 ? 0 : 1;
    let na = 0,
      nb = 0;
    for (let j = 0; j < d; j++) {
      na += (data[a * d + j] / sa) ** 2;
      nb += (data[b * d + j] / sb) ** 2;
    }
    na = Math.sqrt(na);
    nb = Math.sqrt(nb);
    let s = 0;
    for (let j = 0; j < d; j++) s += (data[a * d + j] / sa / na - data[b * d + j] / sb / nb) ** 2;
    return Math.min(2, Math.max(0, 0.5 * s));
  }
  let m = 0;
  for (let j = 0; j < d; j++) m = Math.max(m, Math.abs(data[a * d + j] - data[b * d + j]));
  if (m === 0 || !Number.isFinite(m)) return m;
  let s = 0;
  for (let j = 0; j < d; j++) {
    const r = Math.abs(data[a * d + j] - data[b * d + j]) / m;
    s += metric === "manhattan" ? r : r * r;
  }
  return metric === "manhattan" ? m * s : m * Math.sqrt(s);
}

/**
 * A starting radius for DBSCAN, from the prepared rows (the rows the fit uses,
 * standardized as it will be) and the distance the fit uses. DBSCAN counts a
 * point itself among its `minSamples`, so a point has enough neighbors when it
 * is within `radius` of its (`minSamples` - 1)-th nearest other point. The
 * radius is a two-significant-digit value, never below the distance at which 95%
 * of the sampled points (at most `maxRows`, drawn with a fixed seed) have enough
 * neighbors. `null`, with the reason left to the caller, when no radius means
 * anything or none can be computed: `minSamples` of 1 (every point is core at any
 * radius), more points required than the sample has, coincident points, or
 * distances too large to represent.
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
  // A margin of a few units in the last place covers the difference between this
  // arithmetic and the library's, so the radius is never below the true distance.
  const radius = ceil2(value * (1 + 1e-12));
  return value > 0 && Number.isFinite(radius) && radius > 0 ? { radius, rows: m } : null;
}

/** Why the rows a fit would use cannot be prepared, or the rows. */
export type PreparationState =
  | { kind: "ok"; rows: Prepared }
  | { kind: "no-features" }
  | { kind: "no-complete-rows"; columns: string[] }
  | { kind: "one-complete-row" }
  | { kind: "invalid"; message: string };

export function prepareForGuidance(table: Table, selection: Selection): PreparationState {
  if (!selection.features.length) return { kind: "no-features" };
  const gaps = incompleteRows(table, selection.features);
  const complete = gaps.total - gaps.dropped;
  if (complete === 0) return { kind: "no-complete-rows", columns: gaps.columns.map((c) => c.name) };
  if (complete === 1) return { kind: "one-complete-row" };
  try {
    return { kind: "ok", rows: prepare(table, selection) };
  } catch (e) {
    return { kind: "invalid", message: e instanceof Error ? e.message : String(e) };
  }
}
