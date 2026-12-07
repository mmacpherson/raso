import { expect, test } from "bun:test";
import { CLUSTER_METHODS } from "../src/lib/clustering";
import { effectiveClustering, effectiveProjection, activeProjectionKeys } from "../src/lib/effective";
import { defaultClustering, defaultProjection } from "../src/lib/playground";
import { METHODS } from "../src/lib/projection";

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
