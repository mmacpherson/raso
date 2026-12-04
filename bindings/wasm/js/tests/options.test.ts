// Every option of every estimator must reach Rust: changing it changes the fit
// or is refused.
import { beforeAll, expect, test } from "bun:test";
import * as raso from "../src/index";

beforeAll(async () => {
  await raso.init(await Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());
});

/** Deterministic pseudo-random rows. */
function table(rows: number, cols: number, value: (r: number, c: number, noise: number) => number) {
  let s = 11;
  const next = () => (s = (s * 48271) % 2147483647) / 2147483647 - 0.5;
  return Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => value(r, c, next())));
}
// Three overlapping groups.
const X = table(60, 4, (r, c, n) => (r % 3) * 1.2 * ((c % 2) + 1) + 3 * n);
const WIDE = table(40, 120, (r, c, n) => (r % 2) * (c % 5) + 2 * n);
// Dense groups of different sizes and spreads, for HDBSCAN.
const CLUMPS = table(150, 2, (r, c, n) => {
  const [cx, cy, w] = r < 40 ? [0, 0, 1] : r < 65 ? [2.2, 0, 0.8] : r < 80 ? [3.4, 0.3, 0.5] : [9, 9, 6];
  return (c === 0 ? cx : cy) + w * n;
});
const distances = X.map((a) => X.map((b) => Math.hypot(...a.map((v, i) => v - b[i]))));
const affinity = distances.map((row, i) => row.map((d, j) => (i === j ? 0 : Math.exp(-d * d))));

/** Every getter of a model, and its out-of-sample methods on the training rows. */
function fingerprint(model: raso.Model<never>, data: number[][]): string {
  const m = model as unknown as Record<string, unknown>;
  const names = Object.getOwnPropertyNames(Object.getPrototypeOf(model));
  const getters = names.filter((n) => Object.getOwnPropertyDescriptor(Object.getPrototypeOf(model), n)!.get);
  const out: unknown[] = getters.map((n) => m[n]);
  for (const method of ["transform", "predict"])
    if (names.includes(method)) out.push((m[method] as (x: unknown) => unknown).call(model, data.slice(0, 5)));
  return JSON.stringify(out, (_, v) => (ArrayBuffer.isView(v) ? Array.from(v as Float64Array) : v));
}

type Fit = (x: number[][], options: object) => raso.Model<never>;
type Case = [key: string, value: unknown, base?: object, data?: number[][]];
const sweep = (name: string, fit: unknown, base: object, data: number[][], cases: Case[]) => {
  for (const [key, value, extra, other] of cases)
    test(`${name}: ${key} reaches Rust`, () => {
      const x = other ?? data;
      const run = (options: object) => {
        using model = (fit as Fit)(x, options);
        return fingerprint(model, x);
      };
      const before = { ...base, ...extra };
      expect(run({ ...before, [key]: value })).not.toBe(run(before));
    });
};

sweep("Pca", raso.Pca.fit, {}, X, [["nComponents", 3]]);
sweep("TruncatedSvd", raso.TruncatedSvd.fit, {}, X, [["nComponents", 3]]);
sweep("KernelPca", raso.KernelPca.fit, {}, X, [
  ["nComponents", 3], ["kernel", "cosine"], ["gamma", 0.1],
  ["degree", 2, { kernel: "poly" }], ["coef0", 3, { kernel: "poly" }],
]);
const em = { solver: "em", tol: 1e-9 };
sweep("Ppca", raso.Ppca.fit, {}, X, [
  ["nComponents", 3], ["solver", "em"], ["maxIter", 2, em], ["tol", 0.5, em], ["randomState", 9, { solver: "em", maxIter: 2 }],
]);
sweep("Mds", raso.Mds.fit, {}, X, [["nComponents", 3]]);
sweep("Mds.fitDistances", raso.Mds.fitDistances, {}, distances, [["nComponents", 3]]);
const graph = { nNeighbors: 20 };
sweep("SpectralEmbedding", raso.SpectralEmbedding.fit, graph, X, [["nComponents", 3], ["nNeighbors", 30]]);
sweep("SpectralEmbedding.fitAffinity", raso.SpectralEmbedding.fitAffinity, {}, affinity, [["nComponents", 3]]);
sweep("Isomap", raso.Isomap.fit, graph, X, [["nComponents", 3], ["nNeighbors", 30]]);
sweep("Pacmap", raso.Pacmap.fit, { numIters: [10, 10, 20] }, X, [
  ["nComponents", 3], ["nNeighbors", 5], ["mnRatio", 1], ["fpRatio", 1], ["learningRate", 0.3],
  ["numIters", [5, 5, 10]], ["randomState", 9], ["init", "random"], ["applyPca", false, {}, WIDE],
]);
sweep("Tsne", raso.Tsne.fit, { perplexity: 10, nIter: 60, earlyExaggerationIter: 30 }, X, [
  ["nComponents", 3], ["perplexity", 5], ["learningRate", 50], ["nIter", 80], ["earlyExaggeration", 4],
  ["earlyExaggerationIter", 50], ["metric", "manhattan"], ["randomState", 9],
  ["initialEmbedding", X.map((r) => [r[0] * 1e-3, r[1] * 1e-3])],
]);
sweep("Umap", raso.Umap.fit, { nEpochs: 30, nNeighbors: 8 }, X, [
  ["nNeighbors", 12], ["nComponents", 3], ["minDist", 0.8], ["spread", 3], ["metric", "cosine"], ["nEpochs", 60],
  ["learningRate", 0.3], ["negativeSampleRate", 2], ["randomState", 9], ["init", "random"],
]);
sweep("Hdbscan", raso.Hdbscan.fit, { minClusterSize: 5 }, CLUMPS, [
  ["minClusterSize", 30], ["minSamples", 20], ["metric", "manhattan"], ["clusterSelectionEpsilon", 3],
  ["clusterSelectionMethod", "leaf", { minClusterSize: 3 }], ["allowSingleCluster", true, { minClusterSize: 60 }],
]);
sweep("KMeans", raso.KMeans.fit, { nClusters: 5, nInit: 1 }, X, [
  ["nClusters", 3], ["nInit", 20], ["maxIter", 1], ["tol", 10], ["randomState", 9], ["initCenters", X.slice(0, 5)],
]);
sweep("Dbscan", raso.Dbscan.fit, { eps: 1.8, minSamples: 4 }, X, [["eps", 1.2], ["minSamples", 9], ["metric", "manhattan"]]);
sweep("Agglomerative", raso.Agglomerative.fit, { linkage: "average" }, X, [
  ["nClusters", 4], ["linkage", "single"], ["metric", "manhattan"],
]);
const mix = { nComponents: 3, covarianceType: "diag" };
sweep("GaussianMixture", raso.GaussianMixture.fit, mix, X, [
  ["nComponents", 2], ["covarianceType", "tied"], ["regCovar", 0.5], ["maxIter", 1], ["tol", 10], ["nInit", 8, { nComponents: 5 }],
  ["randomState", 9, { nComponents: 5 }], ["weightsInit", [0.1, 0.1, 0.8], { maxIter: 1 }], ["meansInit", X.slice(0, 3), { maxIter: 1 }],
  ["precisionsInit", { type: "diag", data: new Array(12).fill(5), shape: [3, 4] }, { maxIter: 1 }],
]);
