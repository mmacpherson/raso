import { expect, test } from "bun:test";
import { clusteringSummary, projectionSummary } from "../src/lib/summary";
import { configProblem } from "../src/lib/validate";
import { defaultClustering, defaultProjection, type RunConfig } from "../src/lib/playground";

const config = (over: Partial<RunConfig> = {}): RunConfig => ({
  mode: "single",
  a: { method: "umap", options: defaultProjection() },
  b: { method: "pca", options: defaultProjection() },
  coloring: "none",
  clustering: defaultClustering(),
  ...over,
});

test("a summary names the settings in one line", () => {
  const o = defaultProjection();
  expect(projectionSummary("umap", o)).toBe("15 neighbors, spacing 0.1, 250 iterations, seed 42");
  expect(projectionSummary("umap", { ...o, metric: "cosine", nNeighbors: 1 })).toBe(
    "1 neighbor, spacing 0.1, 250 iterations, seed 42, cosine distance",
  );
  expect(projectionSummary("tsne", o)).toBe("perplexity 30, 1000 iterations, seed 42");
  expect(projectionSummary("pacmap", o)).toBe("15 neighbors, 450 iterations, seed 42");
  expect(projectionSummary("isomap", o)).toBe("15 neighbors");
  expect(projectionSummary("kernel_pca", o)).toBe("RBF kernel, gamma 0.1");
  expect(projectionSummary("pca", o)).toBe("");
  const c = defaultClustering();
  expect(clusteringSummary("kmeans", c)).toBe("5 clusters");
  expect(clusteringSummary("hdbscan", c)).toBe("minimum cluster size 5, minimum samples 5");
  expect(clusteringSummary("gmm", c)).toBe("5 components, diag covariance");
});

test("settings that cannot run say why, and half-typed values wait", () => {
  expect(configProblem(config())).toBeNull();
  const umap = (patch: object) => config({ a: { method: "umap", options: { ...defaultProjection(), ...patch } } });
  expect(configProblem(umap({ nEpochs: 2.5 }))).toMatch(/Iterations must be a whole number/);
  expect(configProblem(umap({ nNeighbors: null }))).toMatch(/Neighbors/);
  expect(configProblem(umap({ minDist: 1.5 }))).toMatch(/between 0 and 1/);
  expect(configProblem(umap({ seed: -1 }))).toMatch(/Seed/);
  // Only the methods in use are checked: B is hidden in single mode.
  const bad = { method: "tsne" as const, options: { ...defaultProjection(), tsnePerplexity: 0 } };
  expect(configProblem(config({ b: bad }))).toBeNull();
  expect(configProblem(config({ b: bad, mode: "compare" }))).toMatch(/Perplexity/);
  expect(configProblem(config({ coloring: "kmeans", clustering: { ...defaultClustering(), nClusters: 0 } }))).toMatch(
    /Number of clusters/,
  );
  expect(configProblem(config({ coloring: "truth", clustering: { ...defaultClustering(), nClusters: 0 } }))).toBeNull();
  expect(configProblem(config({ coloring: "hdbscan", clustering: { ...defaultClustering(), minClusterSize: 1 } }))).toMatch(
    /at least 2/,
  );
});
