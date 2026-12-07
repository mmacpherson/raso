import {
  project,
  TSNE_ITERATIONS,
  type ProjectionMethod,
  type ProjectionOptions,
  type ProjectionResult,
} from "./projection";
import { cluster, type ClusterMethod, type ClusterOptions } from "./clustering";
import type { Prepared } from "./table";
import type { DemoBackend } from "./backend";
export type Mode = "single" | "compare";
/** How points are coloured: by a clustering, by the dataset's own truth, or not at all. */
export type Coloring = ClusterMethod | "none" | "truth";

/** Whether a coloring needs a clustering fitted. */
export const clusters = (c: Coloring): c is ClusterMethod => c !== "none" && c !== "truth";
export interface ProjectionConfig {
  method: ProjectionMethod;
  options: ProjectionOptions;
}
export interface RunConfig {
  mode: Mode;
  a: ProjectionConfig;
  b: ProjectionConfig;
  coloring: Coloring;
  clustering: ClusterOptions;
}
export interface RunResult {
  a: ProjectionResult;
  b?: ProjectionResult;
  labels: number[];
  clusterMs: number;
  converged?: boolean;
  input: Omit<Prepared, "data">;
  config: RunConfig;
}
export function defaultProjection(): ProjectionOptions {
  return {
    nNeighbors: 15,
    minDist: 0.1,
    nEpochs: 250,
    metric: "euclidean",
    seed: 42,
    tsnePerplexity: 30,
    tsneIter: TSNE_ITERATIONS,
    kernel: "rbf",
    kernelGamma: 0.1,
    kernelDegree: 3,
    pacmapIter: 450,
    graphNeighbors: 15,
  };
}
export function defaultClustering(): ClusterOptions {
  return {
    nClusters: 5,
    eps: 1,
    minSamples: 5,
    minClusterSize: 5,
    metric: "euclidean",
    linkage: "ward",
    covarianceType: "diag",
    seed: 42,
    nInit: 3,
    maxIter: 300,
    tol: 1e-4,
    regCovar: 1e-6,
    selection: "eom",
    clusterEpsilon: 0,
    allowSingle: false,
  };
}
export function runPlayground(
  input: Prepared,
  config: RunConfig,
  backend: DemoBackend,
  progress: (stage: string) => void = () => {},
): RunResult {
  progress("Grouping points…");
  const grouping =
    !clusters(config.coloring)
      ? {
          labels: Array<number>(input.nSamples).fill(0),
          elapsedMs: 0,
          converged: undefined,
        }
      : cluster(config.coloring, input, config.clustering, backend);
  progress(
    config.mode === "single" ? "Fitting projection…" : "Fitting projection A…",
  );
  const a = project(config.a.method, input, config.a.options, backend);
  let b: ProjectionResult | undefined;
  if (config.mode === "compare") {
    progress("Fitting projection B…");
    b = project(config.b.method, input, config.b.options, backend);
  }
  const { data: _data, ...metadata } = input;
  return {
    a,
    b,
    labels: grouping.labels,
    clusterMs: grouping.elapsedMs,
    converged: grouping.converged,
    input: metadata,
    config,
  };
}
export function sizeAdvisory(
  rows: number,
  features: number,
  config: RunConfig,
): string | null {
  const methods = [
    config.a.method,
    ...(config.mode === "compare" ? [config.b.method] : []),
  ];
  const dense: string[] = methods.filter(
    (m) => !["pca", "ppca", "svd"].includes(m),
  );
  if (["hdbscan", "dbscan", "agglomerative"].includes(config.coloring))
    dense.push(config.coloring);
  if (rows > 2000 && dense.length)
    return `${[...new Set(dense)].map((m) => m.replace("_", " ").toUpperCase()).join(", ")} compare many pairs of rows. At ${rows.toLocaleString()} rows, one full distance matrix alone is about ${((8 * rows * rows) / 1024 ** 3).toFixed(2)} GiB; fitting can need several matrices and much more time. Try a seeded subsample first, or use PCA, PPCA or SVD with no clustering, k-Means or a Gaussian mixture. You can cancel a run.`;
  // PCA and SVD diagonalize a columns-square matrix; closed-form PPCA one of
  // the smaller of rows and columns.
  if (
    features > 100 &&
    (methods.some((m) => ["pca", "svd"].includes(m)) ||
      (methods.includes("ppca") && rows > 100) ||
      (config.coloring === "gmm" &&
        ["full", "tied"].includes(config.clustering.covarianceType)))
  )
    return "Many selected columns can make PCA, SVD, PPCA and full-covariance mixtures expensive. PPCA is cheaper than PCA only when there are fewer rows than columns. Consider fewer columns or a diagonal mixture.";
  return null;
}
