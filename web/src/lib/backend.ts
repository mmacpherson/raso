// The demo's flat backend, built on the published package API. The demo's
// projection and clustering code (and its tests' mocks) call these functions
// with positional arguments; each one forwards to an estimator of
// `@mmacpherson/raso` and returns what the demo reads. Call `init` first.
import * as raso from "@mmacpherson/raso";

type Data = Float64Array;
const m = (data: Data, rows: number, cols: number): raso.Matrix => ({ data, rows, cols });

/** Rows of a row-major matrix as nested arrays, reading each value once. */
export function rows(x: { data: ArrayLike<number>; rows: number; cols: number }): number[][] {
  const out: number[][] = new Array(x.rows);
  for (let r = 0; r < x.rows; r++) {
    const row: number[] = new Array(x.cols);
    for (let c = 0; c < x.cols; c++) row[c] = x.data[r * x.cols + c];
    out[r] = row;
  }
  return out;
}

/** GMM covariances in the demo's nested layout: `[k][d][d]`, `[d][d]`, `[k][d]` or `[k]`. */
function nestedCovariances(c: raso.Tagged): unknown {
  const values = Array.from(c.data);
  switch (c.type) {
    case "full": {
      const [k, d] = c.shape;
      return Array.from({ length: k }, (_, i) =>
        rows({ data: values.slice(i * d * d, (i + 1) * d * d), rows: d, cols: d }),
      );
    }
    case "spherical":
      return values;
    default:
      return rows({ data: values, rows: c.shape[0], cols: c.shape[1] });
  }
}

/**
 * An estimator whose fits pass `hooks()` as their third argument, so the
 * demo's positional backend can report progress without changing shape.
 */
function hooked<T extends object>(estimator: T, hooks: () => raso.FitHooks | undefined): T {
  const out: Record<string, unknown> = {};
  for (const [name, method] of Object.entries(estimator)) {
    out[name] =
      typeof method === "function" && name.startsWith("fit")
        ? (x: unknown, options: unknown) => method.call(estimator, x, options, hooks())
        : method;
  }
  return out as T;
}

/**
 * The backend. `hooks` is read at each fit: the worker returns an
 * `onProgress` during the real run and nothing during the timing probes.
 */
export function createBackend(hooks: () => raso.FitHooks | undefined = () => undefined) {
  const est = {
    Agglomerative: hooked(raso.Agglomerative, hooks),
    Dbscan: hooked(raso.Dbscan, hooks),
    GaussianMixture: hooked(raso.GaussianMixture, hooks),
    Hdbscan: hooked(raso.Hdbscan, hooks),
    Isomap: hooked(raso.Isomap, hooks),
    KMeans: hooked(raso.KMeans, hooks),
    KernelPca: hooked(raso.KernelPca, hooks),
    Mds: hooked(raso.Mds, hooks),
    Pacmap: hooked(raso.Pacmap, hooks),
    Pca: hooked(raso.Pca, hooks),
    Ppca: hooked(raso.Ppca, hooks),
    SpectralEmbedding: hooked(raso.SpectralEmbedding, hooks),
    TruncatedSvd: hooked(raso.TruncatedSvd, hooks),
    Tsne: hooked(raso.Tsne, hooks),
    Umap: hooked(raso.Umap, hooks),
  };
  return {
    pca_fit_transform: (data: Data, n: number, d: number, k: number) =>
      est.Pca.fitTransform(m(data, n, d), { nComponents: k }).data,
    ppca_fit_transform: (
      data: Data,
      n: number,
      d: number,
      k: number,
      maxIter: number,
      tol: number,
      seed: bigint,
    ) =>
      est.Ppca.fitTransform(m(data, n, d), {
        nComponents: k,
        maxIter,
        tol,
        randomState: seed,
      }).data,
    mds_fit_transform: (data: Data, n: number, d: number, k: number) =>
      est.Mds.fitTransform(m(data, n, d), { nComponents: k }).data,
    svd_fit_transform: (data: Data, n: number, d: number, k: number) =>
      est.TruncatedSvd.fitTransform(m(data, n, d), { nComponents: k }).data,
    kernel_pca_fit_transform: (
      data: Data,
      n: number,
      d: number,
      k: number,
      kernel: string,
      gamma: number,
      degree: number,
      coef0: number,
    ) =>
      est.KernelPca.fitTransform(m(data, n, d), {
        nComponents: k,
        kernel: kernel as "rbf" | "poly" | "cosine",
        gamma,
        degree,
        coef0,
      }).data,
    spectral_fit_transform: (data: Data, n: number, d: number, k: number, neighbors: number) =>
      est.SpectralEmbedding.fitTransform(m(data, n, d), { nComponents: k, nNeighbors: neighbors })
        .data,
    isomap_fit_transform: (data: Data, n: number, d: number, k: number, neighbors: number) =>
      est.Isomap.fitTransform(m(data, n, d), { nComponents: k, nNeighbors: neighbors }).data,
    /** `iterations` is split 100:100:250 over the three phases, at least one each. */
    pacmap_fit_transform: (
      data: Data,
      n: number,
      d: number,
      k: number,
      neighbors: number,
      iterations: number,
      seed: bigint,
    ) => {
      if (!(iterations >= 3)) throw new Error("PaCMAP needs at least three iterations");
      const first = Math.max(1, Math.floor(iterations / 9) * 2 + Math.floor(((iterations % 9) * 2) / 9));
      return est.Pacmap.fitTransform(m(data, n, d), {
        nComponents: k,
        nNeighbors: neighbors,
        numIters: [first, first, iterations - 2 * first],
        randomState: seed,
      }).data;
    },
    /** `epochs` of 0 keeps the library's size-based default. */
    umap_fit_transform: (
      data: Data,
      n: number,
      d: number,
      neighbors: number,
      k: number,
      minDist: number,
      metric: string,
      epochs: number,
      seed: bigint,
    ) =>
      est.Umap.fitTransform(m(data, n, d), {
        nNeighbors: neighbors,
        nComponents: k,
        minDist,
        metric: metric as raso.Metric,
        nEpochs: epochs > 0 ? epochs : undefined,
        randomState: seed,
      }).data,
    tsne_fit_transform: (
      data: Data,
      n: number,
      d: number,
      k: number,
      perplexity: number,
      learningRate: number,
      nIter: number,
      metric: string,
      seed: bigint,
      earlyExaggeration?: number,
      earlyExaggerationIter?: number,
    ) =>
      est.Tsne.fitTransform(m(data, n, d), {
        nComponents: k,
        perplexity,
        learningRate,
        nIter,
        metric: metric as raso.Metric,
        randomState: seed,
        earlyExaggeration,
        earlyExaggerationIter,
      }).data,
    /** `minSamples` of 0 keeps the library default (`minClusterSize`). */
    hdbscan_fit: (
      data: Data,
      n: number,
      d: number,
      minClusterSize: number,
      minSamples: number,
      metric: string,
      method: string,
      epsilon: number,
      allowSingleCluster: boolean,
    ) => {
      const model = est.Hdbscan.fit(m(data, n, d), {
        minClusterSize,
        minSamples: minSamples > 0 ? minSamples : undefined,
        metric: metric as raso.Metric,
        clusterSelectionMethod: method as "eom" | "leaf",
        clusterSelectionEpsilon: epsilon,
        allowSingleCluster,
      });
      try {
        return {
          labels: Array.from(model.labels),
          probabilities: Array.from(model.probabilities),
          clusterPersistence: Array.from(model.clusterPersistence),
        };
      } finally {
        model.free();
      }
    },
    kmeans_fit: (
      data: Data,
      n: number,
      d: number,
      nClusters: number,
      nInit: number,
      maxIter: number,
      tol: number,
      seed: bigint,
    ) => {
      const model = est.KMeans.fit(m(data, n, d), {
        nClusters,
        nInit,
        maxIter,
        tol,
        randomState: seed,
      });
      try {
        return {
          labels: Array.from(model.labels),
          clusterCenters: rows(model.clusterCenters),
          inertia: model.inertia,
          nIter: model.nIter,
        };
      } finally {
        model.free();
      }
    },
    dbscan_fit: (data: Data, n: number, d: number, eps: number, minSamples: number, metric: string) => {
      const model = est.Dbscan.fit(m(data, n, d), { eps, minSamples, metric: metric as raso.Metric });
      try {
        return {
          labels: Array.from(model.labels),
          coreSampleIndices: Array.from(model.coreSampleIndices),
        };
      } finally {
        model.free();
      }
    },
    agglomerative_fit: (
      data: Data,
      n: number,
      d: number,
      nClusters: number,
      linkage: string,
      metric: string,
    ) => {
      const model = est.Agglomerative.fit(m(data, n, d), {
        nClusters,
        linkage: linkage as "ward" | "complete" | "average" | "single",
        metric: metric as raso.Metric,
      });
      try {
        return {
          labels: Array.from(model.labels),
          children: rows(model.children),
          distances: Array.from(model.distances),
        };
      } finally {
        model.free();
      }
    },
    gmm_fit: (
      data: Data,
      n: number,
      d: number,
      nComponents: number,
      covarianceType: string,
      regCovar: number,
      maxIter: number,
      tol: number,
      nInit: number,
      seed: bigint,
    ) => {
      const x = m(data, n, d);
      const model = est.GaussianMixture.fit(x, {
        nComponents,
        covarianceType: covarianceType as raso.Tagged["type"],
        regCovar,
        maxIter,
        tol,
        nInit,
        randomState: seed,
      });
      try {
        return {
          labels: Array.from(model.predict(x)),
          weights: Array.from(model.weights),
          means: rows(model.means),
          probabilities: rows(model.predictProba(x)),
          covariances: nestedCovariances(model.covariances),
          covarianceType,
          converged: model.converged,
          nIter: model.nIter,
          lowerBound: model.lowerBound,
        };
      } finally {
        model.free();
      }
    },
  };
}

/**
 * The backend the timing probes use. Its fits report progress, to nobody (or to
 * `onCall`, which tests use to see that they do): the real fit reports progress
 * to the page, and a fit that does takes longer than one that does not
 * (in Bun, Isomap on 1,000 points: 51 s against 25 s), so an estimate from plain
 * fits is too low.
 */
export function createProbeBackend(onCall: () => void = () => {}) {
  return createBackend(() => ({
    onProgress: () => {
      onCall();
    },
  }));
}

/** The demo's backend: what `createBackend` returns. */
export type DemoBackend = ReturnType<typeof createBackend>;
