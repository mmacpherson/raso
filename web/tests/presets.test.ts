// Each built-in dataset opens with a method and coloring chosen to show its structure,
// and a line saying what to look for. These tests run each opening view and check the line.
import { beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { cluster } from "../src/lib/clustering";
import { DATASETS } from "../src/lib/datasets";
import { PRESETS, clusteringOf, matchesPreset, presetFor, projectionOf, type View } from "../src/lib/presets";
import { project } from "../src/lib/projection";
import { loadWasm } from "./support/wasm";

setDefaultTimeout(60_000);
let wasm: Awaited<ReturnType<typeof loadWasm>>;
beforeAll(async () => {
  wasm = await loadWasm();
});
const get = (id: string) => DATASETS.find((d) => d.id === id)!;
const input = (id: string) => {
  const d = get(id);
  return { data: d.data, nSamples: d.nSamples, nFeatures: d.nFeatures };
};

/** Share of each point's 10 nearest neighbors in the plot that have the same truth. */
function purity(coords: Float64Array, truth: number[], k = 10) {
  const n = truth.length;
  let same = 0;
  for (let i = 0; i < n; i++) {
    const d = Array.from({ length: n }, (_, j) => [
      (coords[2 * i] - coords[2 * j]) ** 2 + (coords[2 * i + 1] - coords[2 * j + 1]) ** 2,
      j,
    ]).filter(([, j]) => j !== i);
    d.sort((x, y) => x[0] - y[0]);
    same += d.slice(0, k).filter(([, j]) => truth[j] === truth[i]).length / k;
  }
  return same / n;
}

/** Spearman correlation of two lists (ties get average ranks). */
function spearman(x: number[], y: number[]) {
  const rank = (v: number[]) => {
    const order = v.map((value, i) => [value, i]).sort((p, q) => p[0] - q[0]);
    const r = new Array(v.length);
    for (let i = 0; i < order.length; ) {
      let j = i;
      while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
      for (let k = i; k <= j; k++) r[order[k][1]] = (i + j) / 2;
      i = j + 1;
    }
    return r;
  };
  const a = rank(x), b = rank(y), n = a.length;
  const ma = a.reduce((s, v) => s + v) / n, mb = b.reduce((s, v) => s + v) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) ** 2;
    sbb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(saa * sbb);
}

/** Adjusted Rand index; every distinct label, noise included, is one group. */
function ari(a: number[], b: number[]) {
  const n = a.length;
  const pairs = (m: number) => (m * (m - 1)) / 2;
  const cell = new Map<string, number>(), ra = new Map<number, number>(), rb = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    cell.set(`${a[i]},${b[i]}`, (cell.get(`${a[i]},${b[i]}`) ?? 0) + 1);
    ra.set(a[i], (ra.get(a[i]) ?? 0) + 1);
    rb.set(b[i], (rb.get(b[i]) ?? 0) + 1);
  }
  const sumCell = [...cell.values()].reduce((s, m) => s + pairs(m), 0);
  const sumA = [...ra.values()].reduce((s, m) => s + pairs(m), 0);
  const sumB = [...rb.values()].reduce((s, m) => s + pairs(m), 0);
  const expected = (sumA * sumB) / pairs(n);
  return (sumCell - expected) / ((sumA + sumB) / 2 - expected);
}

test("every built-in dataset has a preset with a line to show; other tables get the generic pair", () => {
  for (const d of DATASETS) expect(PRESETS[d.id]?.expect.length).toBeGreaterThan(40);
  expect(presetFor(null).coloring).toBe("none");
  expect(presetFor("uploaded").a.method).toBe("pca");
});

test("blobs: UMAP keeps each group's neighbors in the same group", () => {
  const p = PRESETS["blobs-10d"];
  const r = project(p.a.method, input("blobs-10d"), projectionOf(p.a).options, wasm);
  expect(purity(r.coords, get("blobs-10d").truth)).toBeGreaterThan(0.97);
});

test("roll: PaCMAP orders the points along the roll", () => {
  const p = PRESETS["swiss-roll"];
  const r = project(p.a.method, input("swiss-roll"), projectionOf(p.a).options, wasm);
  const t = get("swiss-roll").truth;
  let best = 0;
  for (let k = 0; k < 90; k++) {
    const angle = (Math.PI * k) / 90;
    const along = t.map((_, i) => r.coords[2 * i] * Math.cos(angle) + r.coords[2 * i + 1] * Math.sin(angle));
    best = Math.max(best, Math.abs(spearman(along, t)));
  }
  expect(best).toBeGreaterThan(0.9);
});

for (const [id, floor] of [["moons", 0.95], ["varying-density", 0.85]] as const)
  test(`${id}: the preset's HDBSCAN finds the dataset's groups (ARI above ${floor})`, () => {
    const p = PRESETS[id];
    expect(p.coloring).toBe("hdbscan");
    const o = clusteringOf(p);
    const labels = cluster("hdbscan", input(id), o, wasm).labels;
    expect(ari(labels, get(id).truth)).toBeGreaterThan(floor);
  });

const viewOf = (id: string, over: Partial<View> = {}): View => {
  const p = PRESETS[id];
  return {
    mode: "single",
    a: projectionOf(p.a),
    b: projectionOf(p.b),
    coloring: p.coloring,
    clustering: clusteringOf(p),
    preparation: { standardize: false, subsample: false, allFeatures: true },
    ...over,
  };
};

test("the line about what to look for holds only for the preset's own view", () => {
  for (const id of Object.keys(PRESETS)) expect(matchesPreset(PRESETS[id], viewOf(id))).toBe(true);
  const moons = PRESETS.moons;
  // A setting that makes the result differ takes it away (HDBSCAN finds no group at 220).
  expect(matchesPreset(moons, viewOf("moons", { clustering: { ...clusteringOf(moons), minClusterSize: 220 } }))).toBe(false);
  expect(matchesPreset(moons, viewOf("moons", { coloring: "kmeans" }))).toBe(false);
  // PCA has no distance setting, so a leftover one says nothing; UMAP's matters.
  expect(matchesPreset(moons, viewOf("moons", { a: { ...projectionOf(moons.a), options: { ...projectionOf(moons.a).options, metric: "cosine" } } }))).toBe(true);
  const blobs = PRESETS["blobs-10d"];
  expect(matchesPreset(blobs, viewOf("blobs-10d", { a: { ...projectionOf(blobs.a), options: { ...projectionOf(blobs.a).options, metric: "cosine" } } }))).toBe(false);
  // Settings of a method that is not in use do not count: UMAP's iterations changed,
  // then back to PCA, is still the preset's view.
  expect(matchesPreset(moons, viewOf("moons", { a: { ...projectionOf(moons.a), options: { ...projectionOf(moons.a).options, nEpochs: 20 } } }))).toBe(true);
  expect(matchesPreset(moons, viewOf("moons", { clustering: { ...clusteringOf(moons), nClusters: 9, eps: 7 } }))).toBe(true);
  // So do the rows and columns the fit uses.
  for (const preparation of [
    { standardize: true, subsample: false, allFeatures: true },
    { standardize: false, subsample: true, allFeatures: true },
    { standardize: false, subsample: false, allFeatures: false },
  ])
    expect(matchesPreset(moons, viewOf("moons", { preparation }))).toBe(false);
  // The second plot counts only in comparison mode; a new seed changes nothing about what is shown.
  const roll = PRESETS["swiss-roll"];
  const other = { ...projectionOf(roll.b), method: "mds" as const };
  expect(matchesPreset(roll, viewOf("swiss-roll", { b: other }))).toBe(true);
  expect(matchesPreset(roll, viewOf("swiss-roll", { mode: "compare", b: other }))).toBe(false);
  const reseeded = { ...projectionOf(roll.a), options: { ...projectionOf(roll.a).options, seed: 7 } };
  expect(matchesPreset(roll, viewOf("swiss-roll", { a: reseeded }))).toBe(true);
});
