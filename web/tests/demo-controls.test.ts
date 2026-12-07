// Every method setting the demo offers must change the result, or be refused
// with a message. `support/controls.json` lists the settings; the browser test
// checks that list against the page.
import { beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { cluster, type ClusterMethod, type ClusterOptions } from "../src/lib/clustering";
import { DATASETS, makeSwissRoll } from "../src/lib/datasets";
import { defaultClustering, defaultProjection } from "../src/lib/playground";
import { project, type ProjectionMethod, type ProjectionOptions } from "../src/lib/projection";
import controls from "./support/controls.json";
import { loadWasm } from "./support/wasm";

// These tests run real fits in WebAssembly. Bun's 5 s default leaves too
// little room on a loaded machine or CI runner, where they run several times
// slower than on a quiet one.
setDefaultTimeout(60_000);

let wasm: Awaited<ReturnType<typeof loadWasm>>;
beforeAll(async () => {
  wasm = await loadWasm();
});
// The roll is 1,000 points in the demo; these tests run each method twice, and
// Isomap, spectral embedding and kernel PCA take half a minute on 1,000 points.
const smallRoll = makeSwissRoll(240);
const dataset = (id: string) =>
  id === "swiss-roll" ? smallRoll : DATASETS.find((d) => d.id === id)!;

type Change<O> = { data: string; set: Partial<O>; base?: Partial<O> };
const roll = "swiss-roll";
const varying = "varying-density";
const shortTsne = { tsneIter: 100 };

const PROJECTION: Record<string, Record<string, Change<ProjectionOptions>>> = {
  umap: {
    nNeighbors: { data: roll, set: { nNeighbors: 5 } },
    minDist: { data: roll, set: { minDist: 0.8 } },
    nEpochs: { data: roll, set: { nEpochs: 100 } },
    metric: { data: roll, set: { metric: "cosine" } },
    seed: { data: roll, set: { seed: 7 } },
  },
  // Exact t-SNE is the demo's slowest fit and each case runs two. A setting only
  // has to reach the fit, so these use short runs; the quality tests cover the
  // demo's own iteration count.
  tsne: {
    tsnePerplexity: { data: roll, base: shortTsne, set: { tsnePerplexity: 10 } },
    tsneIter: { data: roll, base: shortTsne, set: { tsneIter: 60 } },
    metric: { data: roll, base: shortTsne, set: { metric: "cosine" } },
    seed: { data: roll, base: shortTsne, set: { seed: 7 } },
  },
  kernel_pca: {
    kernel: { data: roll, set: { kernel: "cosine" } },
    kernelGamma: { data: roll, set: { kernelGamma: 1 } },
    kernelDegree: { data: roll, base: { kernel: "poly" }, set: { kernelDegree: 2 } },
  },
  spectral: { graphNeighbors: { data: roll, set: { graphNeighbors: 8 } } },
  isomap: { graphNeighbors: { data: roll, set: { graphNeighbors: 8 } } },
  pacmap: {
    graphNeighbors: { data: roll, set: { graphNeighbors: 5 } },
    pacmapIter: { data: roll, set: { pacmapIter: 100 } },
    seed: { data: roll, set: { seed: 7 } },
  },
};

const CLUSTERING: Record<string, Record<string, Change<ClusterOptions>>> = {
  hdbscan: {
    minClusterSize: { data: roll, set: { minClusterSize: 40 } },
    selection: { data: roll, set: { selection: "leaf" } },
    clusterEpsilon: { data: varying, set: { clusterEpsilon: 5 } },
    allowSingle: { data: roll, set: { allowSingle: true } },
    minSamples: { data: roll, set: { minSamples: 30 } },
    metric: { data: roll, set: { metric: "cosine" } },
  },
  kmeans: {
    nClusters: { data: roll, set: { nClusters: 3 } },
    nInit: { data: roll, set: { nInit: 1 } },
    maxIter: { data: roll, set: { maxIter: 1 } },
    tol: { data: roll, set: { tol: 10 } },
    seed: { data: roll, set: { seed: 7 } },
  },
  dbscan: {
    eps: { data: roll, set: { eps: 3 } },
    minSamples: { data: varying, set: { minSamples: 30 } },
    metric: { data: roll, set: { metric: "cosine" } },
  },
  agglomerative: {
    nClusters: { data: roll, set: { nClusters: 3 } },
    linkage: { data: roll, set: { linkage: "single" } },
    metric: { data: roll, base: { linkage: "average" }, set: { metric: "cosine" } },
  },
  gmm: {
    nClusters: { data: roll, set: { nClusters: 3 } },
    covarianceType: { data: roll, set: { covarianceType: "full" } },
    regCovar: { data: roll, set: { regCovar: 1 } },
    nInit: { data: varying, set: { nInit: 1 } },
    maxIter: { data: roll, set: { maxIter: 1 } },
    tol: { data: roll, set: { tol: 10 } },
    seed: { data: roll, set: { seed: 7 } },
  },
};

const listed = (group: Record<string, Record<string, string>>) =>
  Object.entries(group)
    .flatMap(([method, c]) => Object.values(c).map((key) => `${method}.${key}`))
    .sort();
const tested = (group: Record<string, Record<string, unknown>>) =>
  Object.entries(group)
    .flatMap(([method, c]) => Object.keys(c).map((key) => `${method}.${key}`))
    .sort();

test("every listed setting has a case here", () => {
  expect(tested(PROJECTION)).toEqual(listed(controls.projection));
  expect(tested(CLUSTERING)).toEqual(listed(controls.clustering));
});

for (const [method, cases] of Object.entries(PROJECTION))
  for (const [key, c] of Object.entries(cases))
    test(`${method}: ${key} changes the layout`, () => {
      const before = { ...defaultProjection(), ...c.base };
      const run = (o: ProjectionOptions) =>
        Array.from(project(method as ProjectionMethod, dataset(c.data), o, wasm).coords);
      expect(run({ ...before, ...c.set })).not.toEqual(run(before));
    });

for (const [method, cases] of Object.entries(CLUSTERING))
  for (const [key, c] of Object.entries(cases))
    test(`${method}: ${key} changes the grouping`, () => {
      const before = { ...defaultClustering(), ...c.base };
      const run = (o: ClusterOptions) =>
        cluster(method as ClusterMethod, dataset(c.data), o, wasm).labels;
      expect(run({ ...before, ...c.set })).not.toEqual(run(before));
    });

for (const [name, method, set, message] of [
  ["spacing above 1", "umap", { minDist: 1.5 }, "Minimum spacing must be between 0 and 1."],
  ["negative spacing", "umap", { minDist: -0.1 }, "Minimum spacing must be between 0 and 1."],
  ["no t-SNE iterations", "tsne", { tsneIter: 0 }, "Iterations must be a positive integer"],
  ["no neighbors", "isomap", { graphNeighbors: 0 }, "Neighbors must be a positive integer"],
] as const)
  test(`${name} is refused with a message`, () => {
    expect(() =>
      project(method, dataset(roll), { ...defaultProjection(), ...set }, wasm),
    ).toThrow(message);
  });

test("Ward with another distance is refused with a message", () => {
  expect(() =>
    cluster("agglomerative", dataset(roll), { ...defaultClustering(), metric: "cosine" }, wasm),
  ).toThrow(/ward/i);
});

for (const rows of [2, 4, 5, 6])
  test(`HDBSCAN runs on ${rows} rows at the default minimum samples`, () => {
    const input = {
      data: Float64Array.from({ length: 2 * rows }, (_, i) => Math.sin(i * 2.3) * 3),
      nSamples: rows,
      nFeatures: 2,
    };
    expect(cluster("hdbscan", input, defaultClustering(), wasm).labels.length).toBe(rows);
  });
