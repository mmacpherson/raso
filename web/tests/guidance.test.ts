import { expect, test } from "bun:test";
import { beforeAll, setDefaultTimeout } from "bun:test";
import {
  ceil2,
  columnReport,
  columnSpreads,
  constantColumns,
  dominatingColumns,
  incompleteRows,
  prepareForGuidance,
  suggestRadius,
  type RadiusMetric,
} from "../src/lib/guidance";
import { cluster } from "../src/lib/clustering";
import { DATASETS } from "../src/lib/datasets";
import { defaultClustering } from "../src/lib/playground";
import { makeTable, prepare, type Selection } from "../src/lib/table";
import { loadWasm } from "./support/wasm";

setDefaultTimeout(60_000);
let wasm: Awaited<ReturnType<typeof loadWasm>>;
beforeAll(async () => {
  wasm = await loadWasm();
});

const table = makeTable(
  "sample",
  ["id", "age", "salary", "flag", "note"],
  [
    ["a", 30, 52000, 1, "x"],
    ["b", 41, 61000, 1, "y"],
    ["c", 25, "", 1, "z"],
    ["d", "NaN", 90000, 1, "w"],
    ["e", 55, 120000, 1, "v"],
  ],
);
const selection = (features: number[], over: Partial<Selection> = {}): Selection => ({
  features,
  label: null,
  standardize: false,
  sample: null,
  seed: 42,
  ...over,
});
/** The spreads of the rows a fit would use. */
const spreadsOf = (t: ReturnType<typeof makeTable>, features: number[], over: Partial<Selection> = {}) => {
  const p = prepare(t, selection(features, over));
  return columnSpreads(p.data, p.nSamples, p.nFeatures, p.featureNames);
};

test("each column is used, or left out with a reason", () => {
  expect(columnReport(table, [1, 2, 3], 0)).toEqual({
    used: ["age", "salary", "flag"],
    left: [
      { name: "id", reason: "used to name the points" },
      { name: "note", reason: "text, not numbers" },
    ],
  });
  expect(columnReport(table, [1, 2], null).left.map((l) => [l.name, l.reason])).toContainEqual(["flag", "unchecked"]);
});

test("rows with a missing or non-finite value are counted, with the columns responsible", () => {
  const r = incompleteRows(table, [1, 2, 3]);
  expect(r.dropped).toBe(2);
  expect(r.total).toBe(5);
  expect(r.columns).toEqual([
    { name: "age", count: 1 },
    { name: "salary", count: 1 },
  ]);
  expect(incompleteRows(table, [3]).dropped).toBe(0);
});

test("spread and constant columns describe the rows the fit uses, not each column's own numbers", () => {
  // The third row is dropped (y is missing). Over the rows used, x changes by 1 and y by 100:
  // y dominates. Over x's own three numbers, x would look 8 million times wider.
  const t = makeTable("two", ["x", "y"], [[0, 0], [1, 100], [1e9, ""]]);
  const spreads = spreadsOf(t, [0, 1]);
  expect(spreads.map((s) => s.name)).toEqual(["x", "y"]);
  const d = dominatingColumns(spreads)!;
  expect(d.names).toEqual(["y"]);
  expect(d.times).toBeGreaterThan(50);
  expect(d.times).toBeLessThan(150);
  // A column that is constant only over the rows used is constant: x here.
  const u = makeTable("u", ["x", "y"], [[5, 1], [5, 2], [9, ""]]);
  expect(constantColumns(spreadsOf(u, [0, 1]))).toEqual(["x"]);
  // Sampling changes the rows used, and with them the spread.
  const many = makeTable(
    "many",
    ["x", "y"],
    Array.from({ length: 200 }, (_, i) => [i, i < 100 ? 0 : i]),
  );
  const sampled = spreadsOf(many, [0, 1], { sample: 20 });
  expect(sampled[0].sd).not.toBeCloseTo(spreadsOf(many, [0, 1])[0].sd, 0);
});

test("a column with a far larger spread is named; several large columns are named together; equal ones are not", () => {
  const spreads = spreadsOf(table, [1, 2, 3]);
  expect(dominatingColumns(spreads)!.names).toEqual(["salary"]);
  expect(constantColumns(spreads)).toEqual(["flag"]);
  const wide = makeTable(
    "wide",
    ["a", "b", "c", "d"],
    Array.from({ length: 50 }, (_, i) => [i * 1000, ((i * 7) % 50) * 900, i % 5, (i * 3) % 7]),
  );
  expect(dominatingColumns(spreadsOf(wide, [0, 1, 2, 3]))!.names.sort()).toEqual(["a", "b"]);
  const blobs = DATASETS[0];
  const t = makeTable(
    "blobs",
    Array.from({ length: blobs.nFeatures }, (_, j) => `f${j}`),
    Array.from({ length: blobs.nSamples }, (_, i) => Array.from(blobs.data.slice(i * blobs.nFeatures, (i + 1) * blobs.nFeatures))),
  );
  expect(dominatingColumns(spreadsOf(t, [...Array(blobs.nFeatures).keys()]))).toBeNull();
});

test("a selected column with no numbers leaves no rows to describe", () => {
  const t = makeTable("empty", ["x", "y"], [[1, ""], [2, ""], [3, ""]]);
  expect(() => prepare(t, selection([0, 1]))).toThrow(/complete rows/);
});

const radiusFor = (id: string, minSamples: number, metric: RadiusMetric = "euclidean") => {
  const d = DATASETS.find((x) => x.id === id)!;
  return suggestRadius(d.data, d.nSamples, d.nFeatures, minSamples, metric);
};
const dbscan = (id: string, eps: number, minSamples: number, metric: RadiusMetric = "euclidean") => {
  const d = DATASETS.find((x) => x.id === id)!;
  const labels = cluster("dbscan", d, { ...defaultClustering(), eps, minSamples, metric }, wasm).labels;
  return { groups: new Set(labels.filter((l) => l >= 0)).size, noise: labels.filter((l) => l < 0).length };
};

test("at the suggested radius, DBSCAN recovers the groups of the datasets that have them", () => {
  // Measured with Euclidean distance and minimum samples 5: the suggestion is 3.5, 0.16 and 2.1
  // (ARI against the truth 1.00, 1.00 and 0.92: the varying-density set keeps 8 noise rows).
  const blobs = radiusFor("blobs-10d", 5)!;
  expect(dbscan("blobs-10d", blobs.radius, 5)).toEqual({ groups: 5, noise: 0 });
  const moons = radiusFor("moons", 5)!;
  expect(dbscan("moons", moons.radius, 5)).toEqual({ groups: 2, noise: 0 });
  const varying = radiusFor("varying-density", 5)!;
  const found = dbscan("varying-density", varying.radius, 5);
  expect(found.groups).toBe(3);
  expect(found.noise).toBeLessThan(15);
});

test("the suggestion follows the selected distance: 95% of the sampled points have enough neighbors under it", () => {
  const d = DATASETS[0];
  const r = { euclidean: 0, manhattan: 0, cosine: 0 } as Record<RadiusMetric, number>;
  for (const metric of ["euclidean", "manhattan", "cosine"] as const) {
    r[metric] = radiusFor("blobs-10d", 5, metric)!.radius;
    // DBSCAN's own count: a point plus the others within the radius, at least minimum samples.
    const labels = cluster("dbscan", d, { ...defaultClustering(), eps: r[metric], minSamples: 5, metric }, wasm);
    expect(labels.labels.filter((l) => l < 0).length / d.nSamples).toBeLessThan(0.1);
  }
  // Manhattan distances are larger than Euclidean ones, so its radius is too.
  expect(r.manhattan).toBeGreaterThan(r.euclidean);
});

test("no radius is suggested when none means anything", () => {
  const one = (xs: number[], minSamples: number) =>
    suggestRadius(new Float64Array(xs), xs.length, 1, minSamples);
  expect(one([0, 1, 3], 5)).toBeNull(); // five points cannot be within reach of each other among three
  expect(one([0, 1, 3, 7, 9, 12], 1)).toBeNull(); // minimum samples 1: every point is core at any radius
  expect(one([2, 2, 2, 2, 2, 2], 3)).toBeNull(); // coincident points
  expect(one([0, 1, 3, 7, 9, 12], 3)).not.toBeNull();
});

test("the radius is rounded up to two significant digits and the sample is fixed", () => {
  expect(ceil2(0.1587)).toBe(0.16);
  expect(ceil2(3.01)).toBe(3.1);
  expect(ceil2(2)).toBe(2);
  const n = 3000;
  const data = new Float64Array(n * 2).map((_, i) => ((i * 7919) % 1000) / 10);
  const a = suggestRadius(data, n, 2, 5)!;
  expect(a.rows).toBe(2000);
  expect(suggestRadius(data, n, 2, 5)).toEqual(a);
});

// The suggestion must meet its own stated property exactly: at the radius shown,
// at least 95% of the points have enough neighbors, as the library counts them.
function coreShare(data: Float64Array, n: number, d: number, radius: number, minSamples: number, metric: RadiusMetric) {
  const r = wasm.dbscan_fit(data, n, d, radius, minSamples, metric);
  return r.coreSampleIndices.length / n;
}

test("the rounding never goes down, however near a two-digit value", () => {
  for (const x of [1.00000000001, 1.0000000000000002, 2.0000000001, 9.95000000001, 9.999999999999, 0.0999999999999, 1e200 * 1.0000001, 1e-170 * 1.0000001, 123456789]) {
    const r = ceil2(x);
    expect(r, String(x)).toBeGreaterThanOrEqual(x);
    expect(Number(r.toPrecision(2)), String(x)).toBe(r);
  }
  expect(ceil2(1)).toBe(1);
  expect(ceil2(1.00000000001)).toBe(1.1);
  expect(ceil2(9.96)).toBe(10);
});

test("the review's counterexamples: a value just above a rounding boundary, and extreme magnitudes", () => {
  const cases: [number[], string][] = [
    [[0, 1.00000000001], "just above 1"],
    [[0, 1e200], "1e200"],
    [[0, 1e-170], "1e-170"],
    [[0, 1.0000000000000002], "one ulp above 1"],
  ];
  for (const [xs, name] of cases) {
    const got = suggestRadius(new Float64Array(xs), xs.length, 1, 2);
    expect(got, name).not.toBeNull();
    expect(Number.isFinite(got!.radius), name).toBe(true);
    expect(coreShare(new Float64Array(xs), xs.length, 1, got!.radius, 2, "euclidean"), name).toBe(1);
  }
  // A distance too large to represent gives no suggestion, not NaN.
  expect(suggestRadius(new Float64Array([-1e308, 1e308]), 2, 1, 2)).toBeNull();
  expect(suggestRadius(new Float64Array([0, 0, 1e308, 1e308]), 2, 2, 2, "manhattan")).toBeNull();
});

test("property: adversarial points near rounding boundaries and at extreme scales", () => {
  let seed = 7;
  const rnd = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
  const scales = [1, 1e-170, 1e-30, 1e-9, 1e9, 1e100, 1e200];
  const near = [1, 1 + 1e-11, 1 + 1e-15, 2, 2 + 1e-9, 9.95, 9.95 + 1e-12, 0.1, 0.1 + 1e-17, 3, 3.0000000001];
  let checked = 0;
  for (let c = 0; c < 400; c++) {
    const d = 1 + Math.floor(rnd() * 3);
    const n = 3 + Math.floor(rnd() * 10);
    const scale = scales[Math.floor(rnd() * scales.length)];
    const data = new Float64Array(n * d);
    for (let i = 0; i < n * d; i++)
      data[i] = (rnd() < 0.5 ? near[Math.floor(rnd() * near.length)] * Math.floor(rnd() * 4) : rnd() * 10) * scale;
    const minSamples = 2 + Math.floor(rnd() * Math.min(3, n - 1));
    for (const metric of ["euclidean", "manhattan"] as const) {
      const got = suggestRadius(data, n, d, minSamples, metric);
      if (got === null) continue;
      expect(Number.isFinite(got.radius) && got.radius > 0).toBe(true);
      const share = coreShare(data, n, d, got.radius, minSamples, metric);
      expect(share, `case ${c} ${metric} scale ${scale} min ${minSamples}`).toBeGreaterThanOrEqual(Math.ceil(0.95 * n) / n);
      checked++;
    }
  }
  expect(checked).toBeGreaterThan(300);
});

test("each way the rows can fail to prepare has its own state", () => {
  const sel = (features: number[], over: Partial<Selection> = {}): Selection => ({ features, label: null, standardize: false, sample: null, seed: 42, ...over });
  expect(prepareForGuidance(makeTable("t", ["x", "y"], [[1, 2], [3, 4]]), sel([])).kind).toBe("no-features");
  const none = prepareForGuidance(makeTable("t", ["x", "y"], [[1, ""], [2, ""]]), sel([0, 1]));
  expect(none).toEqual({ kind: "no-complete-rows", columns: ["y"] });
  // One fully numeric row is not "no complete rows".
  expect(prepareForGuidance(makeTable("t", ["x", "y"], [[1, 2]]), sel([0, 1])).kind).toBe("one-complete-row");
  expect(prepareForGuidance(makeTable("t", ["x", "y"], [[1, 2], [3, 4], [5, ""]]), sel([0, 1])).kind).toBe("ok");
  const bad = prepareForGuidance(makeTable("t", ["x", "y"], [[1, 2], [3, 4], [5, 6]]), sel([0, 1], { sample: 1 }));
  expect(bad.kind).toBe("invalid");
  expect(bad.kind === "invalid" && bad.message).toMatch(/Sample size/);
});

test("cosine: the review's nearly parallel pair meets the property, at any scale", () => {
  for (const second of [2.5e-8, 4e-8, 1e-7, 1e-4, 0.5])
    for (const scale of [1, 1e-200, 1e200, 3e-30]) {
      const data = new Float64Array([scale, 0, scale, second * scale]);
      const got = suggestRadius(data, 2, 2, 2, "cosine");
      expect(got, `${second} x ${scale}`).not.toBeNull();
      expect(coreShare(data, 2, 2, got!.radius, 2, "cosine"), `${second} x ${scale}`).toBe(1);
    }
});

test("property under cosine distance: nearly parallel vectors, tiny and huge norms, zero vectors", () => {
  let seed = 11;
  const rnd = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
  const scales = [1, 1e-200, 1e-60, 1e60, 1e200];
  const tilts = [1e-12, 1e-9, 2.5e-8, 1e-5, 1e-2, 0.5, 1, 3];
  let checked = 0;
  for (let c = 0; c < 400; c++) {
    const d = 2 + Math.floor(rnd() * 2);
    const n = 3 + Math.floor(rnd() * 8);
    const data = new Float64Array(n * d);
    const tilt = tilts[Math.floor(rnd() * tilts.length)]; // one tilt per case: the rows are nearly parallel
    for (let i = 0; i < n; i++) {
      const scale = scales[Math.floor(rnd() * scales.length)];
      const zero = rnd() < 0.08;
      for (let j = 0; j < d; j++)
        data[i * d + j] = zero ? 0 : scale * (j === 0 ? 1 : tilt * (rnd() < 0.5 ? 1 : -1) * (0.5 + rnd()));
    }
    const minSamples = 2 + Math.floor(rnd() * Math.min(3, n - 1));
    const got = suggestRadius(data, n, d, minSamples, "cosine");
    if (got === null) continue;
    expect(Number.isFinite(got.radius) && got.radius > 0 && got.radius <= 2.1).toBe(true);
    const share = coreShare(data, n, d, got.radius, minSamples, "cosine");
    expect(share, `case ${c} min ${minSamples}`).toBeGreaterThanOrEqual(Math.ceil(0.95 * n) / n);
    checked++;
  }
  expect(checked).toBeGreaterThan(200);
});
