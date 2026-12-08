// The five clusterers. Each has `fit` (returns a model to free) and
// `fitPredict`, which returns the labels directly.
import * as raw from "./wasm/raso.js";
import { type Handle, fitTransaction } from "./lifecycle.js";
import { type FitHooks, type Progress, adapter } from "./progress.js";
import { type IndexMatrix, type Matrix, type MatrixInput, type PrecisionsInput, type Seed, type SpecFor, type VectorInput, matrix, normalize } from "./input.js";
import { INTERNAL, Model, oneShot } from "./model.js";
import type { Metric } from "./projection.js";

const METRIC: { readonly [K in Metric]: true } = { euclidean: true, cosine: true, manhattan: true };

/**
 * One fit through the transaction: hooks are validated (after the options),
 * the input is converted, and the raw fit runs with the progress adapter,
 * or without one when there is no `onProgress`.
 */
function fitWith<R extends Handle>(
  estimator: string,
  fit: (
    data: Float64Array,
    rows: number,
    cols: number,
    options: unknown,
    progress: ((progress: Progress) => number) | undefined,
  ) => R,
  x: MatrixInput,
  options: Record<string, unknown> | undefined,
  hooks: FitHooks | undefined,
): R {
  const hook = adapter(estimator, hooks);
  const m = matrix(estimator, x);
  return fitTransaction(estimator, hook, () => fit(m.data, m.rows, m.cols, options, hook?.call));
}

// ------------------------------------------------------------------ HDBSCAN

/** Options for {@link Hdbscan}. */
export interface HdbscanOptions {
  /** Minimum cluster size (default 5), at least 2. */
  minClusterSize?: number;
  /**
   * Neighbours for the core distance, excluding the point itself (as the
   * `hdbscan` package; scikit-learn's value is this plus one). Default:
   * `minClusterSize`, clamped to `nSamples - 1`; an explicit value must be
   * below `nSamples`.
   */
  minSamples?: number;
  /** Distance metric (default `"euclidean"`). */
  metric?: Metric;
  /** Merge selected clusters born below this distance (default 0). */
  clusterSelectionEpsilon?: number;
  /** `"eom"` (default) or `"leaf"`. */
  clusterSelectionMethod?: "eom" | "leaf";
  /** Allow a single cluster (default false). */
  allowSingleCluster?: boolean;
}

/** A fitted HDBSCAN clustering. Free it with `free()`. It has no `predict`. */
export class HdbscanModel extends Model {
  /** Cluster label per sample; -1 is noise. */
  get labels(): Int32Array {
    return this.read((r: raw.RawHdbscan) => r.labels());
  }
  /** Membership strength per sample; 0 for noise. */
  get probabilities(): Float64Array {
    return this.read((r: raw.RawHdbscan) => r.probabilities());
  }
  /** Normalised stability per cluster, in [0, 1]. */
  get clusterPersistence(): Float64Array {
    return this.read((r: raw.RawHdbscan) => r.cluster_persistence());
  }
}

/** HDBSCAN density clustering. */
export const Hdbscan = Object.freeze({
  fit(x: MatrixInput, options?: HdbscanOptions, hooks?: FitHooks): HdbscanModel {
    const o = normalize("Hdbscan", options, {
      minClusterSize: "count",
      minSamples: "count",
      metric: METRIC,
      clusterSelectionEpsilon: "number",
      clusterSelectionMethod: { eom: true, leaf: true },
      allowSingleCluster: "boolean",
    });
    return new HdbscanModel(INTERNAL, "Hdbscan", fitWith("Hdbscan", raw.hdbscan_fit, x, o, hooks));
  },
  fitPredict(x: MatrixInput, options?: HdbscanOptions, hooks?: FitHooks): Int32Array {
    return oneShot(Hdbscan.fit(x, options, hooks), (model) => model.labels);
  },
});

// ------------------------------------------------------------------ k-means

/** Options for {@link KMeans}. */
export interface KMeansOptions {
  /** Clusters (default 8), between 1 and the number of samples. */
  nClusters?: number;
  /**
   * Greedy k-means++ restarts (default 10); the lowest inertia is kept. Each
   * centre after the first is the best of `2 + floor(ln k)` candidates drawn by
   * squared distance, as in scikit-learn.
   */
  nInit?: number;
  /** Lloyd iterations per run (default 300). */
  maxIter?: number;
  /** Convergence tolerance (default 1e-4). */
  tol?: number;
  /** Seed for k-means++ (default 42). */
  randomState?: Seed;
  /** Fixed starting centres, `(nClusters, nFeatures)`; then one run, `nInit` ignored. */
  initCenters?: MatrixInput;
}

/** A fitted k-means clustering. Free it with `free()`. */
export class KMeansModel extends Model {
  /** Whether `onProgress` stopped the fit; the model is then the best run so far. */
  get stoppedEarly(): boolean {
    return this.read((r: raw.RawKMeans) => r.stopped_early());
  }
  /** Training labels. */
  get labels(): Int32Array {
    return this.read((r: raw.RawKMeans) => r.labels());
  }
  /** Centres, `(nClusters, nFeatures)`. */
  get clusterCenters(): Matrix {
    return this.read((r: raw.RawKMeans) => r.cluster_centers());
  }
  /** Sum of squared distances of training samples to their centres. */
  get inertia(): number {
    return this.read((r: raw.RawKMeans) => r.inertia());
  }
  /** Lloyd iterations of the kept run. */
  get nIter(): number {
    return this.read((r: raw.RawKMeans) => r.n_iter());
  }
  /** Nearest centre of each row. */
  predict(x: MatrixInput): Int32Array {
    this.live();
    const m = matrix("KMeans", x);
    return this.read((r: raw.RawKMeans) => r.predict(m.data, m.rows, m.cols));
  }
  /** Euclidean distance of each row to each centre. */
  transform(x: MatrixInput): Matrix {
    this.live();
    const m = matrix("KMeans", x);
    return this.read((r: raw.RawKMeans) => r.transform(m.data, m.rows, m.cols));
  }
}

/** Lloyd k-means with k-means++ restarts. */
export const KMeans = Object.freeze({
  fit(x: MatrixInput, options?: KMeansOptions, hooks?: FitHooks): KMeansModel {
    const o = normalize("KMeans", options, {
      nClusters: "count",
      nInit: "count",
      maxIter: "count",
      tol: "number",
      randomState: "seed",
      initCenters: "matrix",
    });
    return new KMeansModel(INTERNAL, "KMeans", fitWith("KMeans", raw.kmeans_fit, x, o, hooks));
  },
  fitPredict(x: MatrixInput, options?: KMeansOptions, hooks?: FitHooks): Int32Array {
    return oneShot(KMeans.fit(x, options, hooks), (model) => model.labels);
  },
});

// ------------------------------------------------------------------- DBSCAN

/** Options for {@link Dbscan}. */
export interface DbscanOptions {
  /** Neighbourhood radius (default 0.5). */
  eps?: number;
  /** Points within `eps` for a core point, including itself (default 5). */
  minSamples?: number;
  /** Distance metric (default `"euclidean"`). */
  metric?: Metric;
}

/** A fitted DBSCAN clustering. Free it with `free()`. It has no `predict`. */
export class DbscanModel extends Model {
  get labels(): Int32Array {
    return this.read((r: raw.RawDbscan) => r.labels());
  }
  /** Indices of the core samples, ascending. */
  get coreSampleIndices(): Uint32Array {
    return this.read((r: raw.RawDbscan) => r.core_sample_indices());
  }
}

/** DBSCAN with closed radius neighbourhoods. */
export const Dbscan = Object.freeze({
  fit(x: MatrixInput, options?: DbscanOptions, hooks?: FitHooks): DbscanModel {
    const o = normalize("Dbscan", options, { eps: "number", minSamples: "count", metric: METRIC });
    return new DbscanModel(INTERNAL, "Dbscan", fitWith("Dbscan", raw.dbscan_fit, x, o, hooks));
  },
  fitPredict(x: MatrixInput, options?: DbscanOptions, hooks?: FitHooks): Int32Array {
    return oneShot(Dbscan.fit(x, options, hooks), (model) => model.labels);
  },
});

// ------------------------------------------------------------ Agglomerative

/** Options for {@link Agglomerative}. */
export interface AgglomerativeOptions {
  /** Clusters to cut the tree into (default 2). */
  nClusters?: number;
  /** `"ward"` (default), `"complete"`, `"average"` or `"single"`. */
  linkage?: "ward" | "complete" | "average" | "single";
  /** Distance metric (default `"euclidean"`); Ward needs Euclidean. */
  metric?: Metric;
}

/** A fitted agglomerative clustering. Free it with `free()`. It has no `predict`. */
export class AgglomerativeModel extends Model {
  get labels(): Int32Array {
    return this.read((r: raw.RawAgglomerative) => r.labels());
  }
  /** Merges, `(nSamples - 1, 2)`: row i joins two nodes into node `nSamples + i`. */
  get children(): IndexMatrix {
    return this.read((r: raw.RawAgglomerative) => r.children());
  }
  /** Height of each merge, non-decreasing. */
  get distances(): Float64Array {
    return this.read((r: raw.RawAgglomerative) => r.distances());
  }
}

/** Agglomerative clustering (the full merge tree, cut at `nClusters`). */
export const Agglomerative = Object.freeze({
  fit(x: MatrixInput, options?: AgglomerativeOptions, hooks?: FitHooks): AgglomerativeModel {
    const o = normalize("Agglomerative", options, {
      nClusters: "count",
      linkage: { ward: true, complete: true, average: true, single: true },
      metric: METRIC,
    });
    return new AgglomerativeModel(
      INTERNAL,
      "Agglomerative",
      fitWith("Agglomerative", raw.agglomerative_fit, x, o, hooks),
    );
  },
  fitPredict(x: MatrixInput, options?: AgglomerativeOptions, hooks?: FitHooks): Int32Array {
    return oneShot(Agglomerative.fit(x, options, hooks), (model) => model.labels);
  },
});

// -------------------------------------------------------- Gaussian mixture

/** Covariances or precisions of a mixture, by covariance type. */
export interface Tagged {
  /** `full`: `[k, d, d]`; `tied`: `[d, d]`; `diag`: `[k, d]`; `spherical`: `[k]`. */
  type: "full" | "tied" | "diag" | "spherical";
  data: Float64Array;
  shape: number[];
}

/** Options for {@link GaussianMixture}. */
export interface GaussianMixtureOptions {
  /** Components (default 1). */
  nComponents?: number;
  /** `"full"` (default), `"tied"`, `"diag"` or `"spherical"`. */
  covarianceType?: "full" | "tied" | "diag" | "spherical";
  /** Added to covariance diagonals (default 1e-6). */
  regCovar?: number;
  /** EM iterations per restart (default 100). */
  maxIter?: number;
  /** Convergence tolerance on the mean log likelihood (default 1e-3). */
  tol?: number;
  /** Restarts (default 1). */
  nInit?: number;
  /** Seed (default 0). */
  randomState?: Seed;
  /** Initial weights, `(nComponents,)`, summing to 1. */
  weightsInit?: VectorInput;
  /** Initial means, `(nComponents, nFeatures)`. */
  meansInit?: MatrixInput;
  /** Initial precisions (inverse covariances), matching `covarianceType`. */
  precisionsInit?: PrecisionsInput;
}

/** A fitted Gaussian mixture. Free it with `free()`. */
export class GaussianMixtureModel extends Model {
  /** Whether `onProgress` stopped the fit; the model is then the best run so far. */
  get stoppedEarly(): boolean {
    return this.read((r: raw.RawGaussianMixture) => r.stopped_early());
  }
  /** Component weights. */
  get weights(): Float64Array {
    return this.read((r: raw.RawGaussianMixture) => r.weights());
  }
  /** Component means, `(nComponents, nFeatures)`. */
  get means(): Matrix {
    return this.read((r: raw.RawGaussianMixture) => r.means());
  }
  /** Covariances in the layout of the covariance type. */
  get covariances(): Tagged {
    return this.read((r: raw.RawGaussianMixture) => r.covariances());
  }
  /** Whether the kept restart met the tolerance. */
  get converged(): boolean {
    return this.read((r: raw.RawGaussianMixture) => r.converged());
  }
  /** EM iterations of the kept restart. */
  get nIter(): number {
    return this.read((r: raw.RawGaussianMixture) => r.n_iter());
  }
  /** Mean log likelihood of the returned parameters. */
  get lowerBound(): number {
    return this.read((r: raw.RawGaussianMixture) => r.lower_bound());
  }
  /** Most likely component of each row; ties choose the first. */
  predict(x: MatrixInput): Int32Array {
    this.live();
    const m = matrix("GaussianMixture", x);
    return this.read((r: raw.RawGaussianMixture) => r.predict(m.data, m.rows, m.cols));
  }
  /** Posterior component probabilities of each row. */
  predictProba(x: MatrixInput): Matrix {
    this.live();
    const m = matrix("GaussianMixture", x);
    return this.read((r: raw.RawGaussianMixture) => r.predict_proba(m.data, m.rows, m.cols));
  }
  /** Log mixture density of each row. */
  scoreSamples(x: MatrixInput): Float64Array {
    this.live();
    const m = matrix("GaussianMixture", x);
    return this.read((r: raw.RawGaussianMixture) => r.score_samples(m.data, m.rows, m.cols));
  }
  /** Akaike information criterion of `x` (smaller is better). */
  aic(x: MatrixInput): number {
    this.live();
    const m = matrix("GaussianMixture", x);
    return this.read((r: raw.RawGaussianMixture) => r.aic(m.data, m.rows, m.cols));
  }
  /** Bayesian information criterion of `x` (smaller is better). */
  bic(x: MatrixInput): number {
    this.live();
    const m = matrix("GaussianMixture", x);
    return this.read((r: raw.RawGaussianMixture) => r.bic(m.data, m.rows, m.cols));
  }
}

/** Gaussian mixtures fitted by EM with k-means initialisation. */
export const GaussianMixture = Object.freeze({
  fit(x: MatrixInput, options?: GaussianMixtureOptions, hooks?: FitHooks): GaussianMixtureModel {
    const o = normalize("GaussianMixture", options, {
      nComponents: "count",
      covarianceType: { full: true, tied: true, diag: true, spherical: true },
      regCovar: "number",
      maxIter: "count",
      tol: "number",
      nInit: "count",
      randomState: "seed",
      weightsInit: "vector",
      meansInit: "matrix",
      precisionsInit: "precisions",
    });
    return new GaussianMixtureModel(
      INTERNAL,
      "GaussianMixture",
      fitWith("GaussianMixture", raw.gaussian_mixture_fit, x, o, hooks),
    );
  },
  /** Fit, then predict on the same rows (as scikit-learn's `fit_predict`). */
  fitPredict(x: MatrixInput, options?: GaussianMixtureOptions, hooks?: FitHooks): Int32Array {
    const m = matrix("GaussianMixture", x);
    return oneShot(GaussianMixture.fit(m, options, hooks), (model) => model.predict(m));
  },
});
