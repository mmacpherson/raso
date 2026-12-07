import { beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { CLUSTER_METHODS } from "../src/lib/clustering";
import { cluster } from "../src/lib/clustering";
import { activeProjectionKeys, CLUSTER_KEYS, effectiveClustering, effectiveProjection, effectiveSelection } from "../src/lib/effective";
import { defaultClustering, defaultProjection, type RunConfig } from "../src/lib/playground";
import { METHODS, project } from "../src/lib/projection";
import { makeTable, prepare } from "../src/lib/table";
import { configProblem } from "../src/lib/validate";
import { loadWasm } from "./support/wasm";

setDefaultTimeout(120_000);
let wasm: Awaited<ReturnType<typeof loadWasm>>;
beforeAll(async () => {
  wasm = await loadWasm();
});
// A small fixed point cloud (every method is quick on it, and the same on every branch).
const roll = (() => {
  let a = 12345;
  const next = () => ((a = (a * 1664525 + 1013904223) % 4294967296) / 4294967296);
  const n = 240;
  const data = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const t = 4 + 10 * (i / n);
    data[i * 3] = t * Math.cos(t) + next() * 0.3;
    data[i * 3 + 1] = next() * 10;
    data[i * 3 + 2] = t * Math.sin(t) + next() * 0.3;
  }
  return { data, nSamples: n, nFeatures: 3 };
})();

const poisoned = <T extends object>(o: T) =>
  Object.fromEntries(Object.keys(o).map((k) => [k, null])) as unknown as T;

test("only the active controls' values survive; every other setting is its default", () => {
  for (const { id } of METHODS) {
    const shown = { method: id, options: { ...defaultProjection(), ...poisoned(defaultProjection()) } };
    // Give the active controls valid values, leave every hidden one broken.
    for (const key of activeProjectionKeys(id, shown.options))
      (shown.options as Record<string, unknown>)[key] = (defaultProjection() as unknown as Record<string, unknown>)[key];
    const effective = effectiveProjection(shown);
    expect(effective.options).toEqual(defaultProjection());
  }
  const umap = { method: "umap" as const, options: { ...defaultProjection(), nEpochs: 20, tsneIter: null as never } };
  const e = effectiveProjection(umap).options;
  expect(e.nEpochs).toBe(20);
  expect(e.tsneIter).toBe(defaultProjection().tsneIter);
  // Kernel PCA's controls depend on its kernel.
  const kpca = (kernel: "rbf" | "poly" | "cosine") =>
    effectiveProjection({ method: "kernel_pca", options: { ...defaultProjection(), kernel, kernelGamma: 3, kernelDegree: 4 } }).options;
  expect([kpca("rbf").kernelGamma, kpca("rbf").kernelDegree]).toEqual([3, defaultProjection().kernelDegree]);
  expect([kpca("poly").kernelGamma, kpca("poly").kernelDegree]).toEqual([3, 4]);
  expect([kpca("cosine").kernelGamma, kpca("cosine").kernelDegree]).toEqual([defaultProjection().kernelGamma, defaultProjection().kernelDegree]);
});

test("clustering options in use are those of the coloring method; nothing else", () => {
  const loud = { ...defaultClustering(), nClusters: 9, eps: 7, minClusterSize: 33, regCovar: 0.5 };
  expect(effectiveClustering("none", loud)).toEqual(defaultClustering());
  expect(effectiveClustering("truth", loud)).toEqual(defaultClustering());
  expect(effectiveClustering("kmeans", loud).nClusters).toBe(9);
  expect(effectiveClustering("kmeans", loud).eps).toBe(defaultClustering().eps);
  expect(effectiveClustering("dbscan", loud).eps).toBe(7);
  expect(effectiveClustering("dbscan", loud).nClusters).toBe(defaultClustering().nClusters);
  for (const { id } of CLUSTER_METHODS) {
    const e = effectiveClustering(id, poisoned(defaultClustering()));
    // Every active key is the (broken) value passed in; every other key is the default.
    const changed = Object.keys(e).filter((k) => (e as Record<string, unknown>)[k] === null);
    expect(changed.length).toBeGreaterThan(0);
    expect(Object.keys(e)).toEqual(Object.keys(defaultClustering()));
  }
});

// Nothing the visitor cannot see may fail a fit: break every control that is not in use
// (empty it) and run every method.
test("every projection method runs with every hidden setting emptied", () => {
  for (const { id } of METHODS) {
    const options = poisoned(defaultProjection()) as Record<string, unknown>;
    for (const key of activeProjectionKeys(id, { ...defaultProjection(), kernel: "rbf" }))
      options[key] = (defaultProjection() as unknown as Record<string, unknown>)[key];
    options.kernel = "rbf";
    const shown = { method: id, options: options as unknown as ReturnType<typeof defaultProjection> };
    const effective = effectiveProjection(shown);
    const config: RunConfig = {
      mode: "compare",
      a: effective,
      b: effective,
      coloring: "none",
      clustering: effectiveClustering("none", poisoned(defaultClustering())),
    };
    expect(configProblem(config, { subsample: false, sampleSize: null, sampleSeed: null }), id).toBeNull();
    const r = project(id, roll, effective.options, wasm);
    expect(r.coords.length, id).toBe(roll.nSamples * 2);
  }
});

test("every clustering method runs with every hidden setting emptied", () => {
  for (const { id } of CLUSTER_METHODS) {
    const shown = poisoned(defaultClustering()) as Record<string, unknown>;
    // The controls in view keep valid values.
    for (const key of CLUSTER_KEYS[id])
      shown[key] = key === "eps" ? 2 : (defaultClustering() as unknown as Record<string, unknown>)[key];
    const effective = effectiveClustering(id, shown as never);
    const config: RunConfig = {
      mode: "single",
      a: effectiveProjection({ method: "pca", options: poisoned(defaultProjection()) }),
      b: effectiveProjection({ method: "pca", options: poisoned(defaultProjection()) }),
      coloring: id,
      clustering: effective,
    };
    expect(configProblem(config), id).toBeNull();
    expect(cluster(id, roll, effective, wasm).labels.length, id).toBe(roll.nSamples);
  }
});

test("the row selection ignores sampling settings while sampling is off, and every combination prepares", () => {
  const table = makeTable("t", ["x", "y"], Array.from({ length: 30 }, (_, i) => [i, (i * 7) % 11]));
  for (const subsample of [false, true])
    for (const standardize of [false, true]) {
      const hidden = subsample
        ? { sampleSize: 10, sampleSeed: 7 }
        : { sampleSize: null as never, sampleSeed: null as never };
      const selection = effectiveSelection({ features: [0, 1], label: null, standardize, subsample, ...hidden });
      expect(prepare(table, selection).nSamples).toBe(subsample ? 10 : 30);
      expect(configProblem(
        { mode: "single", a: effectiveProjection({ method: "pca", options: defaultProjection() }), b: effectiveProjection({ method: "pca", options: defaultProjection() }), coloring: "none", clustering: defaultClustering() },
        { subsample, ...hidden },
      )).toBeNull();
    }
  // With sampling on, an emptied seed is still named.
  expect(configProblem(
    { mode: "single", a: effectiveProjection({ method: "pca", options: defaultProjection() }), b: effectiveProjection({ method: "pca", options: defaultProjection() }), coloring: "none", clustering: defaultClustering() },
    { subsample: true, sampleSize: 10, sampleSeed: null },
  )).toMatch(/Seed/);
});
