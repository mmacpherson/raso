// Every control the page shows must reach the fit. The inventory below is written out
// from the controls themselves, not derived from effective.ts, so a control wrongly
// treated as dormant fails here instead of being silently ignored.
import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { CLUSTER_METHODS } from "../src/lib/clustering";
import { effectiveClustering, effectiveProjection } from "../src/lib/effective";
import { defaultClustering, defaultProjection } from "../src/lib/playground";
import { METHODS, type ProjectionMethod } from "../src/lib/projection";

type Record_ = Record<string, unknown>;
const SHOWN_PROJECTION: Record<string, string[]> = {
  pca: [],
  ppca: [],
  svd: [],
  mds: [],
  umap: ["nNeighbors", "minDist", "nEpochs", "metric", "seed"],
  tsne: ["tsnePerplexity", "tsneIter", "metric", "seed"],
  pacmap: ["graphNeighbors", "pacmapIter", "seed"],
  isomap: ["graphNeighbors"],
  spectral: ["graphNeighbors"],
  kernel_pca: ["kernel", "kernelGamma"], // for the default RBF kernel; polynomial adds the degree
};
const SHOWN_CLUSTERING: Record<string, string[]> = {
  kmeans: ["nClusters", "nInit", "maxIter", "tol", "seed"],
  gmm: ["nClusters", "covarianceType", "regCovar", "maxIter", "tol", "nInit", "seed"],
  agglomerative: ["nClusters", "linkage", "metric"],
  dbscan: ["eps", "minSamples", "metric"],
  hdbscan: ["minClusterSize", "minSamples", "metric", "selection", "clusterEpsilon", "allowSingle"],
};

/** A different, valid value for a setting. */
function changed(key: string, value: unknown): unknown {
  if (typeof value === "number") return key === "minDist" ? 0.7 : value + 3;
  if (typeof value === "boolean") return !value;
  const swaps: Record<string, Record<string, string>> = {
    metric: { euclidean: "manhattan" },
    kernel: { rbf: "poly" },
    selection: { eom: "leaf" },
    linkage: { ward: "average" },
    covarianceType: { diag: "full" },
  };
  return swaps[key]?.[value as string] ?? `${value}-other`;
}

test("every visible projection control changes the effective settings; hidden ones do not", () => {
  for (const { id } of METHODS) {
    const base = { method: id as ProjectionMethod, options: defaultProjection() };
    const before = effectiveProjection(base).options;
    for (const key of Object.keys(defaultProjection())) {
      const options = { ...defaultProjection() } as Record_;
      options[key] = changed(key, options[key]);
      const after = effectiveProjection({ method: id as ProjectionMethod, options: options as never }).options as Record_;
      const differs = JSON.stringify(after) !== JSON.stringify(before);
      expect(differs, `${id}: ${key}`).toBe(SHOWN_PROJECTION[id].includes(key));
    }
  }
  // The polynomial kernel shows its degree; the cosine kernel shows neither number.
  const poly = (extra: Record_) => effectiveProjection({ method: "kernel_pca", options: { ...defaultProjection(), kernel: "poly", ...extra } as never }).options;
  expect(poly({ kernelDegree: 5 })).not.toEqual(poly({ kernelDegree: 6 }));
  expect(poly({ kernelGamma: 5 })).not.toEqual(poly({ kernelGamma: 6 }));
  const cosine = (extra: Record_) => effectiveProjection({ method: "kernel_pca", options: { ...defaultProjection(), kernel: "cosine", ...extra } as never }).options;
  expect(cosine({ kernelGamma: 5 })).toEqual(cosine({ kernelGamma: 6 }));
});

test("every visible clustering control changes the effective settings; hidden ones do not", () => {
  for (const { id } of CLUSTER_METHODS) {
    const before = effectiveClustering(id, defaultClustering());
    for (const key of Object.keys(defaultClustering())) {
      const options = { ...defaultClustering() } as Record_;
      options[key] = changed(key, options[key]);
      const after = effectiveClustering(id, options as never);
      const differs = JSON.stringify(after) !== JSON.stringify(before);
      expect(differs, `${id}: ${key}`).toBe(SHOWN_CLUSTERING[id].includes(key));
    }
  }
  for (const key of Object.keys(defaultClustering()))
    for (const coloring of ["none", "truth"] as const) {
      const options = { ...defaultClustering() } as Record_;
      options[key] = changed(key, options[key]);
      expect(effectiveClustering(coloring, options as never), `${coloring}: ${key}`).toEqual(defaultClustering());
    }
});

test("the inventory matches the controls in the source", () => {
  const bound = (file: string) =>
    new Set([...readFileSync(new URL(`../src/lib/components/${file}`, import.meta.url), "utf8").matchAll(/options\.(\w+)/g)].map((m) => m[1]));
  const projectionKeys = new Set([...Object.values(SHOWN_PROJECTION).flat(), "kernelDegree"]);
  const clusteringKeys = new Set(Object.values(SHOWN_CLUSTERING).flat());
  expect([...bound("ProjectionControls.svelte")].sort()).toEqual([...projectionKeys].sort());
  expect([...bound("ClusterControls.svelte")].sort()).toEqual([...clusteringKeys].sort());
});
