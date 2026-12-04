// The published API against the built WebAssembly module (run after `bun run build:wasm`).
import { beforeAll, describe, expect, test } from "bun:test";
import {
  Agglomerative,
  Dbscan,
  GaussianMixture,
  Hdbscan,
  init,
  Isomap,
  isReady,
  KernelPca,
  KMeans,
  Mds,
  Pacmap,
  Pca,
  Ppca,
  RasoError,
  SpectralEmbedding,
  Tsne,
  TruncatedSvd,
  Umap,
  version,
  type Matrix,
} from "../src/index";

beforeAll(async () => {
  await init(await Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());
});

/** Three separated groups of `per` rows in `cols` dimensions, deterministic. */
function blobs(per = 12, cols = 4): Matrix {
  const rows = 3 * per;
  const data = new Float64Array(rows * cols);
  let s = 7;
  const next = () => ((s = (s * 1103515245 + 12345) % 2 ** 31) / 2 ** 31) - 0.5;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) data[r * cols + c] = Math.floor(r / per) * 6 + next();
  }
  return { data, rows, cols };
}

const X = blobs();

function expectRaso(run: () => unknown, code: string): RasoError {
  try {
    run();
  } catch (error) {
    expect(error).toBeInstanceOf(RasoError);
    expect((error as RasoError).code).toBe(code);
    return error as RasoError;
  }
  throw new Error(`expected RasoError ${code}`);
}

test("init is idempotent and reports readiness", async () => {
  await init();
  expect(isReady()).toBe(true);
  expect(version()).toMatch(/^\d+\.\d+\.\d+/);
});

describe("data validation happens before the ABI", () => {
  test("length must equal rows * cols, with integer counts", () => {
    expectRaso(() => Pca.fit({ data: X.data, rows: X.rows, cols: X.cols + 1 }), "InvalidShape");
    expectRaso(() => Pca.fit({ data: new Float64Array(1), rows: 0.5, cols: 2 }), "InvalidShape");
    expectRaso(() => Pca.fit({ data: new Float64Array(0), rows: 0, cols: 2 ** 40 }), "InvalidShape");
    expectRaso(() => Pca.fit([[1, 2], [3]]), "InvalidShape");
  });
  test("Float32Array and nested arrays give the float64 result", () => {
    const rows = Array.from({ length: X.rows }, (_, r) =>
      Array.from(X.data.slice(r * X.cols, (r + 1) * X.cols)),
    );
    const f32 = { data: Float32Array.from(X.data), rows: X.rows, cols: X.cols };
    const widened = { data: Float64Array.from(f32.data), rows: X.rows, cols: X.cols };
    expect(Pca.fitTransform(rows).data).toEqual(Pca.fitTransform(X).data);
    expect(Pca.fitTransform(f32).data).toEqual(Pca.fitTransform(widened).data);
  });
});

describe("option validation", () => {
  test("unknown keys, wrong types, bad counts and bad enums are InvalidOption", () => {
    expectRaso(() => Umap.fit(X, { nNeighbours: 5 } as never), "InvalidOption");
    expectRaso(() => Umap.fit(X, { nNeighbors: 2.5 }), "InvalidOption");
    expectRaso(() => Umap.fit(X, { nNeighbors: -1 }), "InvalidOption");
    expectRaso(() => Umap.fit(X, { metric: "chebyshev" as never }), "InvalidOption");
    expectRaso(() => Umap.fit(X, { init: "pca" as never }), "InvalidOption");
    expectRaso(() => Pacmap.fit(X, { numIters: [1, 2] as never }), "InvalidOption");
  });
  test("seeds: safe numbers and bigints up to 2**64 - 1", () => {
    const a = Tsne.fitTransform(X, { perplexity: 5, nIter: 50, randomState: 3 });
    const b = Tsne.fitTransform(X, { perplexity: 5, nIter: 50, randomState: 3n });
    expect(a.data).toEqual(b.data);
    Tsne.fit(X, { perplexity: 5, nIter: 1, randomState: 2n ** 64n - 1n }).free();
    expectRaso(() => Tsne.fit(X, { randomState: 2n ** 64n }), "InvalidOption");
    expectRaso(() => Tsne.fit(X, { randomState: 2 ** 60 }), "InvalidOption");
    expectRaso(() => Tsne.fit(X, { randomState: -1 }), "InvalidOption");
  });
  test("omitted options are Rust's defaults", () => {
    const implicit = Umap.fitTransform(X, { nEpochs: 20 });
    const explicit = Umap.fitTransform(X, {
      nNeighbors: 15,
      nComponents: 2,
      minDist: 0.1,
      spread: 1,
      metric: "euclidean",
      nEpochs: 20,
      learningRate: 1,
      negativeSampleRate: 5,
      randomState: 0,
      init: "spectral",
    });
    expect(implicit.data).toEqual(explicit.data);
    const k = KMeans.fitPredict(X, { nClusters: 3 });
    expect(k).toEqual(KMeans.fitPredict(X, { nClusters: 3, nInit: 10, maxIter: 300, tol: 1e-4, randomState: 42 }));
  });
});

describe("errors from Rust carry stable codes", () => {
  test("an algorithm error", () => {
    const e = expectRaso(() => Pca.fit(X, { nComponents: 0 }), "InvalidComponents");
    expect(e.estimator).toBe("Pca");
    expectRaso(() => Umap.fit(X, { nNeighbors: X.rows }), "TooManyNeighbors");
  });
  test("FeatureMismatch has details", () => {
    const model = Pca.fit(X);
    const e = expectRaso(() => model.transform({ data: new Float64Array(3), rows: 1, cols: 3 }), "FeatureMismatch");
    expect(e.details).toEqual({ expected: 4, got: 3 });
    model.free();
  });
});

describe("disposal", () => {
  test("free is idempotent; use after free throws Disposed; results outlive the model", () => {
    const model = Pca.fit(X);
    const before = model.components;
    model.free();
    model.free();
    expect(model.disposed).toBe(true);
    expectRaso(() => model.components, "Disposed");
    expectRaso(() => model.transform(X), "Disposed");
    for (let i = 0; i < 20; i++) Isomap.fit(X, { nNeighbors: 12 }).free(); // grow and reuse memory
    expect(before.data.every(Number.isFinite)).toBe(true);
    expect(before.rows).toBe(2);
  });
  test("Symbol.dispose frees, and free inside a using scope is safe", () => {
    const model = Pca.fit(X);
    model.free();
    model[Symbol.dispose]();
    const other = Pca.fit(X);
    other[Symbol.dispose]();
    expect(other.disposed).toBe(true);
  });
  test("getters return fresh copies", () => {
    const model = Pca.fit(X);
    const a = model.mean;
    a[0] = 1e9;
    expect(model.mean[0]).not.toBe(1e9);
    model.free();
  });
});

describe("every estimator", () => {
  test("PCA: transform of the training rows equals fitTransform", () => {
    const model = Pca.fit(X, { nComponents: 3 });
    expect(model.transform(X).data).toEqual(Pca.fitTransform(X, { nComponents: 3 }).data);
    expect(model.components.rows).toBe(3);
    expect(model.explainedVarianceRatio.length).toBe(3);
    const back = model.inverseTransform(model.transform(X));
    expect(back.rows).toBe(X.rows);
    model.free();
  });
  test("truncated SVD", () => {
    const model = TruncatedSvd.fit(X);
    expect(model.transform(X).data).toEqual(TruncatedSvd.fitTransform(X).data);
    expect(model.singularValues.length).toBe(2);
    model.free();
  });
  test("kernel PCA, with each kernel", () => {
    for (const kernel of ["rbf", "poly", "cosine"] as const) {
      const model = KernelPca.fit(X, { kernel, gamma: 0.2 });
      expect(model.embedding.data).toEqual(KernelPca.fitTransform(X, { kernel, gamma: 0.2 }).data);
      expect(model.transform(X).rows).toBe(X.rows);
      model.free();
    }
  });
  test("PPCA: both solvers and their diagnostics", () => {
    const exact = Ppca.fit(X);
    expect(exact.solverUsed).toBe("closed_form");
    expect(exact.stopReason).toBe("converged");
    expect(exact.nIter).toBe(0);
    const em = Ppca.fit(X, { solver: "em", maxIter: 2 });
    expect(em.solverUsed).toBe("em");
    expect(em.stopReason).toBe("max_iter");
    expect(em.converged).toBe(false);
    expect(em.logLikelihoodHistory.length).toBe(3);
    expect(exact.observationMean(exact.transform(X)).rows).toBe(X.rows);
    exact.free();
    em.free();
  });
  test("MDS from rows and from distances", () => {
    const n = X.rows;
    const d = new Float64Array(n * n);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let c = 0; c < X.cols; c++) s += (X.data[i * X.cols + c] - X.data[j * X.cols + c]) ** 2;
        d[i * n + j] = Math.sqrt(s);
      }
    const a = Mds.fit(X);
    const b = Mds.fitDistances({ data: d, rows: n, cols: n });
    expect(a.eigenvalues.length).toBe(n);
    expect(b.embedding.rows).toBe(n);
    expect(Mds.fitTransformDistances({ data: d, rows: n, cols: n }).data).toEqual(b.embedding.data);
    a.free();
    b.free();
  });
  test("spectral embedding, and the same fit from its affinity", () => {
    const model = SpectralEmbedding.fit(X, { nNeighbors: 13 });
    const affinity = model.affinity;
    const again = SpectralEmbedding.fitAffinity(affinity);
    expect(again.embedding.data).toEqual(model.embedding.data);
    expect(model.normalizedLaplacian.rows).toBe(X.rows);
    model.free();
    again.free();
  });
  test("Isomap transform and geodesics", () => {
    const model = Isomap.fit(X, { nNeighbors: 13 });
    expect(model.geodesicDistances.rows).toBe(X.rows);
    expect(model.transform(X).rows).toBe(X.rows);
    model.free();
  });
  test("PaCMAP: phases, pairs, and the n_iter split", () => {
    const model = Pacmap.fit(X, { nNeighbors: 5, numIters: [10, 10, 25] });
    const pairs = model.pairNeighbors;
    expect(pairs.cols).toBe(2);
    expect(pairs.data).toBeInstanceOf(Uint32Array);
    expect(model.pairFurther.rows).toBeGreaterThan(0);
    expect(Pacmap.fitTransform(X, { nNeighbors: 5 }).data).toEqual(
      Pacmap.fitTransform(X, { nNeighbors: 5, numIters: [100, 100, 250] }).data,
    );
    model.free();
  });
  test("t-SNE: KL divergence and a supplied start", () => {
    const start = { data: new Float64Array(X.rows * 2).map((_, i) => (i % 7) * 1e-3), rows: X.rows, cols: 2 };
    const a = Tsne.fit(X, { perplexity: 5, nIter: 60, initialEmbedding: start, randomState: 1 });
    const b = Tsne.fit(X, { perplexity: 5, nIter: 60, initialEmbedding: start, randomState: 2 });
    expect(a.embedding.data).toEqual(b.embedding.data);
    expect(a.klDivergence).toBeGreaterThanOrEqual(0);
    a.free();
    b.free();
  });
  test("UMAP: init and transform", () => {
    const model = Umap.fit(X, { nNeighbors: 5, nEpochs: 20, init: "random" });
    expect(model.initUsed).toBe("random");
    expect(model.transform(X).rows).toBe(X.rows);
    model.free();
  });
  test("clusterers: labels and fitPredict agree", () => {
    const h = Hdbscan.fit(X, { minClusterSize: 5 });
    expect(Hdbscan.fitPredict(X, { minClusterSize: 5 })).toEqual(h.labels);
    expect(h.probabilities.length).toBe(X.rows);
    h.free();
    const k = KMeans.fit(X, { nClusters: 3 });
    expect(k.predict(X)).toEqual(k.labels);
    expect(k.transform(X).cols).toBe(3);
    k.free();
    const centers = { data: new Float64Array(12).map((_, i) => Math.floor(i / 4) * 6), rows: 3, cols: 4 };
    expect(KMeans.fitPredict(X, { nClusters: 3, initCenters: centers }).length).toBe(X.rows);
    const d = Dbscan.fit(X, { eps: 2, minSamples: 3 });
    expect(Dbscan.fitPredict(X, { eps: 2, minSamples: 3 })).toEqual(d.labels);
    expect(d.coreSampleIndices).toBeInstanceOf(Uint32Array);
    d.free();
    const a = Agglomerative.fit(X, { nClusters: 3, linkage: "average" });
    expect(a.children.rows).toBe(X.rows - 1);
    expect(Agglomerative.fitPredict(X, { nClusters: 3, linkage: "average" })).toEqual(a.labels);
    a.free();
  });
  test("Gaussian mixture: every covariance type, fitPredict, criteria and supplied starts", () => {
    for (const covarianceType of ["full", "tied", "diag", "spherical"] as const) {
      const g = GaussianMixture.fit(X, { nComponents: 3, covarianceType });
      expect(g.covariances.type).toBe(covarianceType);
      expect(GaussianMixture.fitPredict(X, { nComponents: 3, covarianceType })).toEqual(g.predict(X));
      expect(Number.isFinite(g.aic(X)) && Number.isFinite(g.bic(X))).toBe(true);
      expect(g.predictProba(X).cols).toBe(3);
      g.free();
    }
    const g = GaussianMixture.fit(X, {
      nComponents: 2,
      covarianceType: "spherical",
      weightsInit: [0.5, 0.5],
      meansInit: { data: new Float64Array([0, 0, 0, 0, 6, 6, 6, 6]), rows: 2, cols: 4 },
      precisionsInit: { type: "spherical", data: [1, 1], shape: [2] },
    });
    expect(g.weights.length).toBe(2);
    g.free();
    expectRaso(
      () => GaussianMixture.fit(X, { precisionsInit: { type: "full", data: [1], shape: [1] } }),
      "InvalidOption",
    );
  });
});
