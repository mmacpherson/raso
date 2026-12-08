// The ten projections. Each has `fit` (returns a model to free) and a
// one-shot convenience that returns the result array directly.
import * as raw from "./wasm/raso.js";
import { type Handle, fitTransaction } from "./lifecycle.js";
import { type FitHooks, type Progress, adapter } from "./progress.js";
import { type IndexMatrix, type Matrix, type MatrixInput, type Seed, type SpecFor, matrix, normalize } from "./input.js";
import { INTERNAL, Model, oneShot } from "./model.js";

/** Distance metric for UMAP, t-SNE and the clusterers. Under cosine distance a
 * zero vector is at distance 1 from any nonzero vector and 0 from another zero vector. */
export type Metric = "euclidean" | "cosine" | "manhattan";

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

// ---------------------------------------------------------------------- PCA

/** Options for {@link Pca}. */
export interface PcaOptions {
  /** Retained components (default 2), in `1..=min(nSamples, nFeatures)`. */
  nComponents?: number;
}

const COMPONENTS_ONLY: SpecFor<PcaOptions> = { nComponents: "count" };

/** A fitted PCA. Free it with `free()`. */
export class PcaModel extends Model {
  /** Component axes, `(nComponents, nFeatures)` rows, orthonormal. */
  get components(): Matrix {
    return this.read((r: raw.RawPca) => r.components());
  }
  /** Training feature means. */
  get mean(): Float64Array {
    return this.read((r: raw.RawPca) => r.mean());
  }
  /** Sample variance (divisor n - 1) along each component, descending. */
  get explainedVariance(): Float64Array {
    return this.read((r: raw.RawPca) => r.explained_variance());
  }
  /** Explained variances divided by the total variance of all features. */
  get explainedVarianceRatio(): Float64Array {
    return this.read((r: raw.RawPca) => r.explained_variance_ratio());
  }
  /** Project rows onto the components (centred with the training mean). */
  transform(x: MatrixInput): Matrix {
    this.live();
    const m = matrix("Pca", x);
    return this.read((r: raw.RawPca) => r.transform(m.data, m.rows, m.cols));
  }
  /** Map component scores back to feature space. */
  inverseTransform(scores: MatrixInput): Matrix {
    this.live();
    const m = matrix("Pca", scores);
    return this.read((r: raw.RawPca) => r.inverse_transform(m.data, m.rows, m.cols));
  }
}

/**
 * Centred PCA: a symmetric eigensolver diagonalises the covariance matrix.
 *
 * Accuracy: the solver forms the covariance matrix and diagonalises it, which
 * squares the condition number of the data. This can introduce eigenvalue
 * errors on the scale of machine precision (2.2e-16) times the largest
 * eigenvalue, with constants that depend on the data and its dimensions.
 * Components whose variance is near or below that scale (about 1e-16 of the
 * largest) may lose all relative accuracy, be reported as zero or be dominated
 * by roundoff, and their axes can be wrong. The potential relative error grows
 * as a component's variance shrinks relative to the largest.
 *
 * Features of very different scales and nearly collinear columns are the usual
 * cause. Standardise or rescale the features when their scales differ, and use
 * an SVD of the centred data (LAPACK) when trailing components matter. PPCA's
 * closed form takes the same covariance or Gram approach.
 */
export const Pca = Object.freeze({
  /** Fit PCA to `x`. */
  fit(x: MatrixInput, options?: PcaOptions, hooks?: FitHooks): PcaModel {
    const o = normalize("Pca", options, COMPONENTS_ONLY);
    return new PcaModel(INTERNAL, "Pca", fitWith("Pca", raw.pca_fit, x, o, hooks));
  },
  /** Fit and return the component scores of `x`. */
  fitTransform(x: MatrixInput, options?: PcaOptions, hooks?: FitHooks): Matrix {
    const m = matrix("Pca", x);
    return oneShot(Pca.fit(m, options, hooks), (model) => model.transform(m));
  },
});

// ------------------------------------------------------------ Truncated SVD

/** Options for {@link TruncatedSvd}. */
export interface TruncatedSvdOptions {
  /** Retained components (default 2), in `1..=min(nSamples, nFeatures)`. */
  nComponents?: number;
}

/** A fitted truncated SVD. Free it with `free()`. */
export class TruncatedSvdModel extends Model {
  /** Right singular vectors, `(nComponents, nFeatures)` rows. */
  get components(): Matrix {
    return this.read((r: raw.RawTruncatedSvd) => r.components());
  }
  /** Singular values of the uncentred input, descending. */
  get singularValues(): Float64Array {
    return this.read((r: raw.RawTruncatedSvd) => r.singular_values());
  }
  /** Variance of the training scores along each axis (divisor n). */
  get explainedVariance(): Float64Array {
    return this.read((r: raw.RawTruncatedSvd) => r.explained_variance());
  }
  /** Explained variances divided by the total variance of all features. */
  get explainedVarianceRatio(): Float64Array {
    return this.read((r: raw.RawTruncatedSvd) => r.explained_variance_ratio());
  }
  /** Project rows onto the axes, without centring. */
  transform(x: MatrixInput): Matrix {
    this.live();
    const m = matrix("TruncatedSvd", x);
    return this.read((r: raw.RawTruncatedSvd) => r.transform(m.data, m.rows, m.cols));
  }
  /** Map scores back as `scores · components`. */
  inverseTransform(scores: MatrixInput): Matrix {
    this.live();
    const m = matrix("TruncatedSvd", scores);
    return this.read((r: raw.RawTruncatedSvd) => r.inverse_transform(m.data, m.rows, m.cols));
  }
}

/**
 * Dense uncentred truncated SVD: a symmetric eigensolver diagonalises the Gram
 * matrix.
 *
 * Accuracy: the solver forms the Gram matrix `XᵀX` of the uncentred data and
 * diagonalises it. Its eigenvalues are the squared singular values, so this
 * squares the condition number of the data, and can introduce eigenvalue errors
 * on the scale of machine precision (2.2e-16) times the largest eigenvalue,
 * with constants that depend on the data and its dimensions. Singular values
 * near or below about 1e-8 of the largest may lose all relative accuracy, be
 * reported as zero or be dominated by roundoff, and their axes can be wrong. A
 * large mean can dominate the uncentred Gram spectrum without contributing to
 * centred score variance.
 *
 * `explainedVariance` is the centred variance of the scores on the fitted axes,
 * recomputed after the fit. It is not a Gram eigenvalue, need not be in
 * descending order, and can be affected by errors in the fitted axes. Centre
 * the data or use PCA when a large mean is the cause, standardise or rescale
 * the features when their scales differ, and use an SVD of the data matrix when
 * trailing components matter (LAPACK). PPCA's closed form takes the same
 * covariance or Gram approach.
 */
export const TruncatedSvd = Object.freeze({
  fit(x: MatrixInput, options?: TruncatedSvdOptions, hooks?: FitHooks): TruncatedSvdModel {
    const o = normalize("TruncatedSvd", options, COMPONENTS_ONLY);
    return new TruncatedSvdModel(
      INTERNAL,
      "TruncatedSvd",
      fitWith("TruncatedSvd", raw.truncated_svd_fit, x, o, hooks),
    );
  },
  fitTransform(x: MatrixInput, options?: TruncatedSvdOptions, hooks?: FitHooks): Matrix {
    const m = matrix("TruncatedSvd", x);
    return oneShot(TruncatedSvd.fit(m, options, hooks), (model) => model.transform(m));
  },
});

// --------------------------------------------------------------- Kernel PCA

/** Options for {@link KernelPca}. */
export interface KernelPcaOptions {
  /** Retained components (default 2), in `1..=nSamples`. */
  nComponents?: number;
  /** Kernel (default `"rbf"`). */
  kernel?: "rbf" | "poly" | "cosine";
  /** Scale for `rbf` (`exp(-gamma |x - y|²)`) and `poly` (default 1, as Rust). */
  gamma?: number;
  /** Degree of `poly` (default 3). */
  degree?: number;
  /** Constant term of `poly` (default 1). */
  coef0?: number;
}

/** A fitted kernel PCA. Free it with `free()`. */
export class KernelPcaModel extends Model {
  /** Training embedding, `(nSamples, nComponents)`. */
  get embedding(): Matrix {
    return this.read((r: raw.RawKernelPca) => r.embedding());
  }
  /** Retained eigenvalues of the centred Gram matrix, descending. */
  get eigenvalues(): Float64Array {
    return this.read((r: raw.RawKernelPca) => r.eigenvalues());
  }
  /** Project new rows using the training kernel means. */
  transform(x: MatrixInput): Matrix {
    this.live();
    const m = matrix("KernelPca", x);
    return this.read((r: raw.RawKernelPca) => r.transform(m.data, m.rows, m.cols));
  }
}

/** Exact kernel PCA from a centred dense Gram matrix. */
export const KernelPca = Object.freeze({
  fit(x: MatrixInput, options?: KernelPcaOptions, hooks?: FitHooks): KernelPcaModel {
    const o = normalize("KernelPca", options, {
      nComponents: "count",
      kernel: { rbf: true, poly: true, cosine: true },
      gamma: "number",
      degree: "count",
      coef0: "number",
    });
    return new KernelPcaModel(INTERNAL, "KernelPca", fitWith("KernelPca", raw.kernel_pca_fit, x, o, hooks));
  },
  fitTransform(x: MatrixInput, options?: KernelPcaOptions, hooks?: FitHooks): Matrix {
    return oneShot(KernelPca.fit(x, options, hooks), (model) => model.embedding);
  },
});

// --------------------------------------------------------------------- PPCA

/** Options for {@link Ppca}. */
export interface PpcaOptions {
  /** Latent dimensionality (default 2), less than both `nFeatures` and `nSamples`. */
  nComponents?: number;
  /** `"closed_form"` (default; the closed-form maximum-likelihood solution) or `"em"` (expectation maximisation). */
  solver?: "closed_form" | "em";
  /** EM iteration limit (default 500); validated for both solvers. */
  maxIter?: number;
  /** EM tolerance on the remaining relative parameter error (default 1e-6). */
  tol?: number;
  /** Seed for EM's initial loadings (default 0). */
  randomState?: Seed;
}

/** A fitted probabilistic PCA. Free it with `free()`. */
export class PpcaModel extends Model {
  /** Whether `onProgress` stopped the fit; the model is then the state at the last completed unit. */
  get stoppedEarly(): boolean {
    return this.read((r: raw.RawPpca) => r.stopped_early());
  }
  /** Loadings, `(nComponents, nFeatures)` rows. */
  get components(): Matrix {
    return this.read((r: raw.RawPpca) => r.components());
  }
  /** Training feature means. */
  get mean(): Float64Array {
    return this.read((r: raw.RawPpca) => r.mean());
  }
  /** Isotropic noise variance. */
  get noiseVariance(): number {
    return this.read((r: raw.RawPpca) => r.noise_variance());
  }
  /** Log likelihood: one entry for the closed form; initial then per update for EM. */
  get logLikelihoodHistory(): Float64Array {
    return this.read((r: raw.RawPpca) => r.log_likelihood_history());
  }
  /** The solver that produced the model. */
  get solverUsed(): "closed_form" | "em" {
    return this.read((r: raw.RawPpca) => r.solver_used()) as "closed_form" | "em";
  }
  /** Why the fit stopped. */
  get stopReason(): "converged" | "stalled" | "max_iter" | "stopped" {
    return this.read((r: raw.RawPpca) => r.stop_reason()) as "converged" | "stalled" | "max_iter";
  }
  /** Whether the fit reached its tolerance (always for the closed form). */
  get converged(): boolean {
    return this.read((r: raw.RawPpca) => r.converged());
  }
  /** Accepted EM updates; 0 for the closed form. */
  get nIter(): number {
    return this.read((r: raw.RawPpca) => r.n_iter());
  }
  /** Posterior latent means of the rows. */
  transform(x: MatrixInput): Matrix {
    this.live();
    const m = matrix("Ppca", x);
    return this.read((r: raw.RawPpca) => r.transform(m.data, m.rows, m.cols));
  }
  /** Optimal reconstruction of observations from latent means. */
  inverseTransform(latent: MatrixInput): Matrix {
    this.live();
    const m = matrix("Ppca", latent);
    return this.read((r: raw.RawPpca) => r.inverse_transform(m.data, m.rows, m.cols));
  }
  /** The generative mapping `W z + mean` at latent points. */
  observationMean(latent: MatrixInput): Matrix {
    this.live();
    const m = matrix("Ppca", latent);
    return this.read((r: raw.RawPpca) => r.observation_mean(m.data, m.rows, m.cols));
  }
}

/** Probabilistic PCA (Tipping & Bishop 1999). */
export const Ppca = Object.freeze({
  fit(x: MatrixInput, options?: PpcaOptions, hooks?: FitHooks): PpcaModel {
    const o = normalize("Ppca", options, {
      nComponents: "count",
      solver: { closed_form: true, em: true },
      maxIter: "count",
      tol: "number",
      randomState: "seed",
    });
    return new PpcaModel(INTERNAL, "Ppca", fitWith("Ppca", raw.ppca_fit, x, o, hooks));
  },
  /** Fit and return the posterior latent means of `x`. */
  fitTransform(x: MatrixInput, options?: PpcaOptions, hooks?: FitHooks): Matrix {
    const m = matrix("Ppca", x);
    return oneShot(Ppca.fit(m, options, hooks), (model) => model.transform(m));
  },
});

// ---------------------------------------------------------------------- MDS

/** Options for {@link Mds}. */
export interface MdsOptions {
  /** Output dimensions (default 2), in `1..=nSamples`. */
  nComponents?: number;
}

/** A fitted classical MDS. Free it with `free()`. MDS has no out-of-sample transform. */
export class MdsModel extends Model {
  /** The embedding, `(nSamples, nComponents)`. */
  get embedding(): Matrix {
    return this.read((r: raw.RawMds) => r.embedding());
  }
  /** All centred-Gram eigenvalues, descending, including negative modes. */
  get eigenvalues(): Float64Array {
    return this.read((r: raw.RawMds) => r.eigenvalues());
  }
}

/** Classical multidimensional scaling. */
export const Mds = Object.freeze({
  /** Embed feature rows using their Euclidean distances. */
  fit(x: MatrixInput, options?: MdsOptions, hooks?: FitHooks): MdsModel {
    const o = normalize("Mds", options, COMPONENTS_ONLY);
    return new MdsModel(INTERNAL, "Mds", fitWith("Mds", raw.mds_fit, x, o, hooks));
  },
  /** Embed a square, symmetric, nonnegative distance matrix with a zero diagonal. */
  fitDistances(distances: MatrixInput, options?: MdsOptions, hooks?: FitHooks): MdsModel {
    const o = normalize("Mds", options, COMPONENTS_ONLY);
    return new MdsModel(INTERNAL, "Mds", fitWith("Mds", raw.mds_fit_distances, distances, o, hooks));
  },
  fitTransform(x: MatrixInput, options?: MdsOptions, hooks?: FitHooks): Matrix {
    return oneShot(Mds.fit(x, options, hooks), (model) => model.embedding);
  },
  fitTransformDistances(distances: MatrixInput, options?: MdsOptions, hooks?: FitHooks): Matrix {
    return oneShot(Mds.fitDistances(distances, options, hooks), (model) => model.embedding);
  },
});

// ------------------------------------------------------- Spectral embedding

/** Options for {@link SpectralEmbedding} and {@link Isomap}. */
export interface GraphOptions {
  /** Output dimensions (default 2). */
  nComponents?: number;
  /**
   * Nearest neighbours of each point, excluding the point itself (default 5).
   * scikit-learn's `SpectralEmbedding` counts the point, so its value is this
   * plus one; scikit-learn's `Isomap` excludes it, so its value is the same.
   */
  nNeighbors?: number;
}

const GRAPH: SpecFor<GraphOptions> = { nComponents: "count", nNeighbors: "count" };

/** Options for {@link SpectralEmbedding.fitAffinity}: the graph is given, so no `nNeighbors`. */
export interface AffinityOptions {
  /** Output dimensions (default 2). */
  nComponents?: number;
}

/** A fitted spectral embedding. Free it with `free()`. It has no out-of-sample transform. */
export class SpectralEmbeddingModel extends Model {
  get embedding(): Matrix {
    return this.read((r: raw.RawSpectralEmbedding) => r.embedding());
  }
  /** Selected nontrivial Laplacian eigenvalues, ascending. */
  get eigenvalues(): Float64Array {
    return this.read((r: raw.RawSpectralEmbedding) => r.eigenvalues());
  }
  /** Symmetrised affinity matrix, `(nSamples, nSamples)`. */
  get affinity(): Matrix {
    return this.read((r: raw.RawSpectralEmbedding) => r.affinity());
  }
  /** Normalized Laplacian `I - D^-1/2 W D^-1/2`. */
  get normalizedLaplacian(): Matrix {
    return this.read((r: raw.RawSpectralEmbedding) => r.normalized_laplacian());
  }
}

/** Laplacian eigenmaps of a symmetrised kNN graph. Disconnected graphs are rejected. */
export const SpectralEmbedding = Object.freeze({
  fit(x: MatrixInput, options?: GraphOptions, hooks?: FitHooks): SpectralEmbeddingModel {
    const o = normalize("SpectralEmbedding", options, GRAPH);
    return new SpectralEmbeddingModel(
      INTERNAL,
      "SpectralEmbedding",
      fitWith("SpectralEmbedding", raw.spectral_embedding_fit, x, o, hooks),
    );
  },
  /**
   * Embed a precomputed affinity: square, nonnegative, zero diagonal,
   * symmetric up to rounding. `nNeighbors` does not apply and is rejected.
   */
  fitAffinity(affinity: MatrixInput, options?: AffinityOptions, hooks?: FitHooks): SpectralEmbeddingModel {
    const o = normalize("SpectralEmbedding", options, COMPONENTS_ONLY);
    return new SpectralEmbeddingModel(
      INTERNAL,
      "SpectralEmbedding",
      fitWith("SpectralEmbedding", raw.spectral_embedding_fit_affinity, affinity, o, hooks),
    );
  },
  fitTransform(x: MatrixInput, options?: GraphOptions, hooks?: FitHooks): Matrix {
    return oneShot(SpectralEmbedding.fit(x, options, hooks), (model) => model.embedding);
  },
  fitTransformAffinity(affinity: MatrixInput, options?: AffinityOptions, hooks?: FitHooks): Matrix {
    return oneShot(SpectralEmbedding.fitAffinity(affinity, options, hooks), (model) => model.embedding);
  },
});

// ------------------------------------------------------------------- Isomap

/** A fitted Isomap. Free it with `free()`. */
export class IsomapModel extends Model {
  get embedding(): Matrix {
    return this.read((r: raw.RawIsomap) => r.embedding());
  }
  /** Full classical-MDS spectrum, descending. */
  get eigenvalues(): Float64Array {
    return this.read((r: raw.RawIsomap) => r.eigenvalues());
  }
  /** Shortest-path distances between training samples. */
  get geodesicDistances(): Matrix {
    return this.read((r: raw.RawIsomap) => r.geodesic_distances());
  }
  /** Embed new rows by extending geodesics through their nearest training samples. */
  transform(x: MatrixInput): Matrix {
    this.live();
    const m = matrix("Isomap", x);
    return this.read((r: raw.RawIsomap) => r.transform(m.data, m.rows, m.cols));
  }
}

/** kNN geodesic distances followed by classical MDS. Disconnected graphs are rejected. */
export const Isomap = Object.freeze({
  fit(x: MatrixInput, options?: GraphOptions, hooks?: FitHooks): IsomapModel {
    const o = normalize("Isomap", options, GRAPH);
    return new IsomapModel(INTERNAL, "Isomap", fitWith("Isomap", raw.isomap_fit, x, o, hooks));
  },
  fitTransform(x: MatrixInput, options?: GraphOptions, hooks?: FitHooks): Matrix {
    return oneShot(Isomap.fit(x, options, hooks), (model) => model.embedding);
  },
});

// ------------------------------------------------------------------- PaCMAP

/** Options for {@link Pacmap}. */
export interface PacmapOptions {
  /** Output dimensions (default 2). */
  nComponents?: number;
  /**
   * Requested neighbour pairs per sample (default 10), excluding the sample
   * itself, as in pacmap (the same value gives the same count).
   */
  nNeighbors?: number;
  /** Mid-near pairs per requested neighbour (default 0.5). */
  mnRatio?: number;
  /** Further pairs per requested neighbour (default 2). */
  fpRatio?: number;
  /** Adam learning rate (default 1). */
  learningRate?: number;
  /** Iterations of the three weight phases (default `[100, 100, 250]`). */
  numIters?: readonly [number, number, number];
  /** Seed for pair sampling and the random start (default 0). */
  randomState?: Seed;
  /** Reduce inputs with more than 100 features by truncated SVD (default true). */
  applyPca?: boolean;
  /** Start layout: `"pca"` (default) or `"random"`. */
  init?: "pca" | "random";
}

/** A fitted PaCMAP layout. Free it with `free()`. It has no out-of-sample transform. */
export class PacmapModel extends Model {
  /** Whether `onProgress` stopped the fit; the model is then the state at the last completed unit. */
  get stoppedEarly(): boolean {
    return this.read((r: raw.RawPacmap) => r.stopped_early());
  }
  /** Iterations run: the configured count, or fewer if the fit was stopped. */
  get nIter(): number {
    return this.read((r: raw.RawPacmap) => r.n_iter());
  }
  get embedding(): Matrix {
    return this.read((r: raw.RawPacmap) => r.embedding());
  }
  /** Neighbour pairs, `(m, 2)` rows `[i, j]`. */
  get pairNeighbors(): IndexMatrix {
    return this.read((r: raw.RawPacmap) => r.pair_neighbors());
  }
  /** Mid-near pairs, `(m, 2)` rows `[i, j]`. */
  get pairMidNear(): IndexMatrix {
    return this.read((r: raw.RawPacmap) => r.pair_mid_near());
  }
  /** Further pairs, `(m, 2)` rows `[i, j]`. */
  get pairFurther(): IndexMatrix {
    return this.read((r: raw.RawPacmap) => r.pair_further());
  }
}

/** Pairwise Controlled Manifold Approximation (PaCMAP), as pacmap 0.9.1. */
export const Pacmap = Object.freeze({
  fit(x: MatrixInput, options?: PacmapOptions, hooks?: FitHooks): PacmapModel {
    const o = normalize("Pacmap", options, {
      nComponents: "count",
      nNeighbors: "count",
      mnRatio: "number",
      fpRatio: "number",
      learningRate: "number",
      numIters: "phases",
      randomState: "seed",
      applyPca: "boolean",
      init: { pca: true, random: true },
    });
    return new PacmapModel(INTERNAL, "Pacmap", fitWith("Pacmap", raw.pacmap_fit, x, o, hooks));
  },
  fitTransform(x: MatrixInput, options?: PacmapOptions, hooks?: FitHooks): Matrix {
    return oneShot(Pacmap.fit(x, options, hooks), (model) => model.embedding);
  },
});

// -------------------------------------------------------------------- t-SNE

/** Options for {@link Tsne}. */
export interface TsneOptions {
  /** Output dimensions (default 2). */
  nComponents?: number;
  /**
   * Perplexity (default 30), less than the number of samples. Each point's
   * distribution is over all other points, as in scikit-learn's exact method,
   * so the same value means the same as there.
   */
  perplexity?: number;
  /** Learning rate (default 200). */
  learningRate?: number;
  /** Total iterations, including early exaggeration (default 1000). */
  nIter?: number;
  /** Early-exaggeration factor (default 12). */
  earlyExaggeration?: number;
  /** Early-exaggeration iterations (default 250). */
  earlyExaggerationIter?: number;
  /** Distance metric (default `"euclidean"`). */
  metric?: Metric;
  /** Seed for the random start (default 0). */
  randomState?: Seed;
  /** Start layout, `(nSamples, nComponents)`, used as given (instead of a random start). */
  initialEmbedding?: MatrixInput;
}

/** A fitted t-SNE embedding. Free it with `free()`. It has no out-of-sample transform. */
export class TsneModel extends Model {
  /** Whether `onProgress` stopped the fit; the model is then the state at the last completed unit. */
  get stoppedEarly(): boolean {
    return this.read((r: raw.RawTsne) => r.stopped_early());
  }
  /** Iterations run: the configured count, or fewer if the fit was stopped. */
  get nIter(): number {
    return this.read((r: raw.RawTsne) => r.n_iter());
  }
  get embedding(): Matrix {
    return this.read((r: raw.RawTsne) => r.embedding());
  }
  /** KL(P || Q) of the final embedding. */
  get klDivergence(): number {
    return this.read((r: raw.RawTsne) => r.kl_divergence());
  }
}

/** Exact t-SNE. */
export const Tsne = Object.freeze({
  fit(x: MatrixInput, options?: TsneOptions, hooks?: FitHooks): TsneModel {
    const o = normalize("Tsne", options, {
      nComponents: "count",
      perplexity: "number",
      learningRate: "number",
      nIter: "count",
      earlyExaggeration: "number",
      earlyExaggerationIter: "count",
      metric: METRIC,
      randomState: "seed",
      initialEmbedding: "matrix",
    });
    return new TsneModel(INTERNAL, "Tsne", fitWith("Tsne", raw.tsne_fit, x, o, hooks));
  },
  fitTransform(x: MatrixInput, options?: TsneOptions, hooks?: FitHooks): Matrix {
    return oneShot(Tsne.fit(x, options, hooks), (model) => model.embedding);
  },
});

// --------------------------------------------------------------------- UMAP

/** Options for {@link Umap}. */
export interface UmapOptions {
  /**
   * Nearest neighbours of each point in the fuzzy graph, excluding the point
   * itself (default 15), less than the number of samples. umap-learn counts the
   * point as its own first neighbour, so its `n_neighbors` is this plus one for
   * the same number of other points (umap-learn's 15 is raso's 14). This
   * converts the count; it does not make the graphs identical. The membership
   * weights differ, more at small values, because raso's bandwidth search aims
   * for log2(k) and umap-learn's for log2(k + 1), and duplicate points and ties
   * in neighbour distance can make the graphs differ further. One neighbour more
   * or fewer matters mainly on small or sparse data near a connectivity
   * threshold, where it can add or remove the edges that join separate parts of
   * the data.
   */
  nNeighbors?: number;
  /** Output dimensions (default 2). */
  nComponents?: number;
  /** Minimum distance between embedded points (default 0.1), at most `spread`. */
  minDist?: number;
  /** Scale of the embedded points (default 1). */
  spread?: number;
  /** Distance metric (default `"euclidean"`). */
  metric?: Metric;
  /** Optimisation epochs (default: 500 up to 10,000 samples, 200 above). */
  nEpochs?: number;
  /** Initial SGD learning rate (default 1). */
  learningRate?: number;
  /** Negative samples per positive edge sample (default 5). */
  negativeSampleRate?: number;
  /** Seed (default 0). */
  randomState?: Seed;
  /** Start layout: `"spectral"` (default) or `"random"`. */
  init?: "spectral" | "random";
}

/** A fitted UMAP. Free it with `free()`. */
export class UmapModel extends Model {
  /** Whether `onProgress` stopped the fit; the model is then the state at the last completed unit. */
  get stoppedEarly(): boolean {
    return this.read((r: raw.RawUmap) => r.stopped_early());
  }
  /**
   * Epochs of SGD run: `nEpochs` (or its default), fewer if `onProgress`
   * stopped the fit, and 0 when the neighbour graph had no edges.
   */
  get nEpochsRun(): number {
    return this.read((r: raw.RawUmap) => r.n_epochs_run());
  }
  get embedding(): Matrix {
    return this.read((r: raw.RawUmap) => r.embedding());
  }
  /** The start actually used: `"random"` if the spectral layout fell back. */
  get initUsed(): "spectral" | "random" {
    return this.read((r: raw.RawUmap) => r.init_used()) as "spectral" | "random";
  }
  /**
   * Embed new rows with the fit's neighbour count, metric and seed. Each row
   * starts at the weighted mean of its nearest training rows' embedded positions
   * and is refined for 100 epochs against the fixed training embedding. The
   * weights (the nearest training row gets weight 1) and the refinement (every
   * neighbour of weight at least 1e-10 in every epoch, gradient scaled by
   * weight, plus `negativeSampleRate` negatives per row) differ from umap-learn's;
   * the repository's docs/methods.md compares them.
   */
  transform(x: MatrixInput): Matrix {
    this.live();
    const m = matrix("Umap", x);
    return this.read((r: raw.RawUmap) => r.transform(m.data, m.rows, m.cols));
  }
}

/** UMAP with exact k-NN and umap-learn's spectral start. */
export const Umap = Object.freeze({
  fit(x: MatrixInput, options?: UmapOptions, hooks?: FitHooks): UmapModel {
    const o = normalize("Umap", options, {
      nNeighbors: "count",
      nComponents: "count",
      minDist: "number",
      spread: "number",
      metric: METRIC,
      nEpochs: "count",
      learningRate: "number",
      negativeSampleRate: "count",
      randomState: "seed",
      init: { spectral: true, random: true },
    });
    return new UmapModel(INTERNAL, "Umap", fitWith("Umap", raw.umap_fit, x, o, hooks));
  },
  fitTransform(x: MatrixInput, options?: UmapOptions, hooks?: FitHooks): Matrix {
    return oneShot(Umap.fit(x, options, hooks), (model) => model.embedding);
  },
});
