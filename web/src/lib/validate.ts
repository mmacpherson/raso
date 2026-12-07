/**
 * Whether the current settings can be run. A run starts by itself after a change,
 * so an empty or invalid field must wait and be named instead of running with a
 * default nobody chose. A number that is valid as typed ("2" on the way to
 * "250") cannot be told from a finished one and runs after the pause. Every
 * number a run reads is checked here, before a run or a timing probe starts;
 * the fit functions still refuse what it lets through, with their own messages.
 */
import { clusters, type RunConfig } from "./playground";
import type { ProjectionConfig } from "./playground";

const whole = (v: unknown, name: string, min = 1) =>
  typeof v === "number" && Number.isSafeInteger(v) && v >= min
    ? null
    : `${name} must be a whole number of at least ${min}.`;
const positive = (v: unknown, name: string) =>
  typeof v === "number" && Number.isFinite(v) && v > 0 ? null : `${name} must be greater than 0.`;
const seed = (v: unknown) =>
  typeof v === "number" && Number.isSafeInteger(v) && v >= 0 && v <= 0xffffffff
    ? null
    : "Seed must be a whole number from 0 to 4,294,967,295.";

function projectionProblem(p: ProjectionConfig): string | null {
  const o = p.options;
  switch (p.method) {
    case "umap":
      return (
        whole(o.nNeighbors, "Neighbors") ??
        whole(o.nEpochs, "Iterations") ??
        (typeof o.minDist === "number" && o.minDist >= 0 && o.minDist <= 1
          ? null
          : "Minimum spacing must be between 0 and 1.") ??
        seed(o.seed)
      );
    case "tsne":
      return (
        positive(o.tsnePerplexity, "Perplexity") ??
        whole(o.tsneIter, "Iterations") ??
        seed(o.seed)
      );
    case "pacmap":
      return whole(o.graphNeighbors, "Neighbors") ?? whole(o.pacmapIter, "Iterations", 3) ?? seed(o.seed);
    case "isomap":
    case "spectral":
      return whole(o.graphNeighbors, "Neighbors");
    case "kernel_pca":
      return (
        (o.kernel === "cosine" ? null : positive(o.kernelGamma, "Gamma")) ??
        (o.kernel === "poly" ? whole(o.kernelDegree, "Degree") : null)
      );
    default:
      return null;
  }
}

const atLeast0 = (v: unknown, name: string) =>
  typeof v === "number" && Number.isFinite(v) && v >= 0 ? null : `${name} must be 0 or more.`;

function groupingProblem(config: RunConfig): string | null {
  const c = config.clustering;
  switch (config.coloring) {
    case "kmeans":
      return (
        whole(c.nClusters, "Number of clusters") ??
        whole(c.nInit, "Restarts") ??
        whole(c.maxIter, "Iteration limit") ??
        atLeast0(c.tol, "Convergence tolerance") ??
        seed(c.seed)
      );
    case "gmm":
      return (
        whole(c.nClusters, "Number of clusters") ??
        whole(c.nInit, "Restarts") ??
        whole(c.maxIter, "Iteration limit") ??
        atLeast0(c.tol, "Convergence tolerance") ??
        atLeast0(c.regCovar, "Regularization") ??
        seed(c.seed)
      );
    case "agglomerative":
      return whole(c.nClusters, "Number of clusters");
    case "dbscan":
      return positive(c.eps, "Neighborhood radius") ?? whole(c.minSamples, "Minimum samples");
    case "hdbscan":
      return (
        whole(c.minClusterSize, "Minimum cluster size", 2) ??
        whole(c.minSamples, "Minimum samples", 0) ??
        (typeof c.clusterEpsilon === "number" && c.clusterEpsilon >= 0
          ? null
          : "Merge radius must be 0 or more.")
      );
    default:
      return null;
  }
}

/** The row sampling a run reads. */
export interface Preparation {
  subsample: boolean;
  sampleSize: unknown;
  sampleSeed: unknown;
}

/** The first thing wrong with the settings that will be used, or null. */
export function configProblem(config: RunConfig, preparation?: Preparation): string | null {
  return (
    (preparation?.subsample
      ? whole(preparation.sampleSize, "Sample rows", 2) ?? seed(preparation.sampleSeed)
      : null) ??
    projectionProblem(config.a) ??
    (config.mode === "compare" ? projectionProblem(config.b) : null) ??
    (clusters(config.coloring) ? groupingProblem(config) : null)
  );
}
