// Stage 2D: the progress rules on every estimator and every way of fitting it.
import { beforeAll, expect, test } from "bun:test";
import {
  Agglomerative,
  Dbscan,
  type FitHooks,
  GaussianMixture,
  Hdbscan,
  init,
  Isomap,
  KernelPca,
  KMeans,
  Mds,
  Pacmap,
  Pca,
  Ppca,
  type Progress,
  RasoError,
  SpectralEmbedding,
  TruncatedSvd,
  Tsne,
  Umap,
} from "../src/index";
import { fitTransaction } from "../src/lifecycle";
import * as raw from "../src/wasm/raso.js";

beforeAll(async () => {
  await init(await Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());
});

// Three blobs of 12 points, and their distances and affinities.
const X: number[][] = Array.from({ length: 36 }, (_, i) =>
  [0, 1, 2].map((j) => Math.floor(i / 12) * 4 + (((i * 31 + j * 17 + i * i * 7) % 23) - 11) / 12),
);
const D = X.map((a) => X.map((b) => Math.hypot(...a.map((v, j) => v - b[j]))));
const A = D.map((row, i) => row.map((d, j) => (i === j ? 0 : Math.exp(-((d / 4) ** 2)))));

const graph = { nNeighbors: 14 };
const em = { solver: "em", maxIter: 8, tol: 1e-300 } as const;
const tsne = { perplexity: 5, nIter: 8, randomState: 0n };
const umap = { nNeighbors: 5, nEpochs: 8, randomState: 0n };
const pacmap = { nNeighbors: 5, numIters: [3, 3, 3] as const };
const kmeans = { nClusters: 3, nInit: 2, tol: 0, randomState: 0n };
const mixture = { nComponents: 3, tol: 0, maxIter: 8, randomState: 0n };

const ROUTES: [estimator: string, method: string, run: (hooks: FitHooks) => unknown][] = [
  ["Pca", "fit", (h) => Pca.fit(X, {}, h)],
  ["Pca", "fitTransform", (h) => Pca.fitTransform(X, {}, h)],
  ["TruncatedSvd", "fit", (h) => TruncatedSvd.fit(X, {}, h)],
  ["TruncatedSvd", "fitTransform", (h) => TruncatedSvd.fitTransform(X, {}, h)],
  ["KernelPca", "fit", (h) => KernelPca.fit(X, {}, h)],
  ["KernelPca", "fitTransform", (h) => KernelPca.fitTransform(X, {}, h)],
  ["Ppca", "fit", (h) => Ppca.fit(X, {}, h)],
  ["Ppca", "fit by EM", (h) => Ppca.fit(X, em, h)],
  ["Ppca", "fitTransform", (h) => Ppca.fitTransform(X, em, h)],
  ["Mds", "fit", (h) => Mds.fit(X, {}, h)],
  ["Mds", "fitDistances", (h) => Mds.fitDistances(D, {}, h)],
  ["Mds", "fitTransform", (h) => Mds.fitTransform(X, {}, h)],
  ["Mds", "fitTransformDistances", (h) => Mds.fitTransformDistances(D, {}, h)],
  ["SpectralEmbedding", "fit", (h) => SpectralEmbedding.fit(X, graph, h)],
  ["SpectralEmbedding", "fitAffinity", (h) => SpectralEmbedding.fitAffinity(A, {}, h)],
  ["SpectralEmbedding", "fitTransform", (h) => SpectralEmbedding.fitTransform(X, graph, h)],
  ["SpectralEmbedding", "fitTransformAffinity", (h) => SpectralEmbedding.fitTransformAffinity(A, {}, h)],
  ["Isomap", "fit", (h) => Isomap.fit(X, graph, h)],
  ["Isomap", "fitTransform", (h) => Isomap.fitTransform(X, graph, h)],
  ["Pacmap", "fit", (h) => Pacmap.fit(X, pacmap, h)],
  ["Pacmap", "fitTransform", (h) => Pacmap.fitTransform(X, pacmap, h)],
  ["Tsne", "fit", (h) => Tsne.fit(X, tsne, h)],
  ["Tsne", "fitTransform", (h) => Tsne.fitTransform(X, tsne, h)],
  ["Umap", "fit", (h) => Umap.fit(X, umap, h)],
  ["Umap", "fitTransform", (h) => Umap.fitTransform(X, umap, h)],
  ["Hdbscan", "fit", (h) => Hdbscan.fit(X, {}, h)],
  ["Hdbscan", "fitPredict", (h) => Hdbscan.fitPredict(X, {}, h)],
  ["KMeans", "fit", (h) => KMeans.fit(X, kmeans, h)],
  ["KMeans", "fitPredict", (h) => KMeans.fitPredict(X, kmeans, h)],
  ["Dbscan", "fit", (h) => Dbscan.fit(X, {}, h)],
  ["Dbscan", "fitPredict", (h) => Dbscan.fitPredict(X, {}, h)],
  ["Agglomerative", "fit", (h) => Agglomerative.fit(X, {}, h)],
  ["Agglomerative", "fitPredict", (h) => Agglomerative.fitPredict(X, {}, h)],
  ["GaussianMixture", "fit", (h) => GaussianMixture.fit(X, mixture, h)],
  ["GaussianMixture", "fitPredict", (h) => GaussianMixture.fitPredict(X, mixture, h)],
];

function caught(run: () => unknown): unknown {
  try {
    run();
  } catch (error) {
    return error;
  }
  throw new Error("expected a throw");
}

test.each(ROUTES)("%s %s calls onProgress and obeys its stop", (estimator, _method, run) => {
  let calls = 0;
  const error = caught(() =>
    run({
      onProgress: () => {
        calls++;
        return "stop";
      },
    }),
  ) as RasoError;
  expect(calls).toBe(1);
  expect(error).toBeInstanceOf(RasoError);
  expect([error.code, error.estimator]).toEqual(["Interrupted", estimator]);
});

const stopAt2 = (p: Progress) => (p.phase === "optimization" && p.step === 2 ? "stop" : undefined);

test("every estimator that can return a stopped model says it was stopped", () => {
  const fits = [
    (h?: FitHooks) => Ppca.fit(X, em, h),
    (h?: FitHooks) => Pacmap.fit(X, pacmap, h),
    (h?: FitHooks) => Tsne.fit(X, tsne, h),
    (h?: FitHooks) => Umap.fit(X, umap, h),
    (h?: FitHooks) => KMeans.fit(X, { ...kmeans, nClusters: 8, nInit: 1 }, h),
    (h?: FitHooks) => GaussianMixture.fit(X, mixture, h),
  ];
  for (const fit of fits) {
    const stopped = fit({ onProgress: stopAt2 });
    const full = fit();
    expect([stopped.stoppedEarly, full.stoppedEarly]).toEqual([true, false]);
    stopped.free();
    full.free();
  }
});

test("a stopped EM fit says why it ended, and its events carry the objective", () => {
  const log: Progress[] = [];
  const model = Ppca.fit(X, em, {
    onProgress: (p) => {
      log.push(p);
      return stopAt2(p);
    },
  });
  expect([model.stopReason, model.converged, model.nIter]).toEqual(["stopped", false, 2]);
  expect(log.map((p) => p.step)).toEqual([0, 1, 2]);
  expect(log[0].objective).toBeNull();
  const [first, second] = [log[1].objective as number, log[2].objective as number];
  expect(Number.isFinite(first)).toBe(true);
  expect(second).toBeGreaterThan(first);
  const history = model.logLikelihoodHistory;
  expect(second - first).toBeCloseTo(history[2] - history[1], 9);
  model.free();
});

test("a callback failure ends the fit, however long it had left", () => {
  const boom = new Error("enough");
  const error = caught(() =>
    Umap.fit(X, { ...umap, nEpochs: 100_000_000 }, {
      onProgress: (p) => {
        if (p.phase === "optimization" && p.step === 1) throw boom;
      },
    }),
  );
  expect(error).toBe(boom);
});

test("a function with a then method is refused as a thenable", () => {
  const returned = Object.assign(() => {}, { then() {} });
  const error = caught(() =>
    Pca.fit(X, {}, { onProgress: (() => returned) as unknown as (p: Progress) => void }),
  ) as RasoError;
  expect(error.code).toBe("InvalidOption");
  expect(error.message).toContain("thenable");
});

test("a call from a callback is refused as reentrant before its arguments are read", () => {
  let error: unknown;
  Pca.fit(X, {}, {
    onProgress: (p) => {
      if (p.step === 0 && error === undefined) {
        error = caught(() => Pca.fit(X, { misspelt: 1 } as never));
      }
    },
  }).free();
  expect((error as RasoError).code).toBe("Reentrant");
});

test("a running fit refuses other calls even outside its callback", () => {
  let error: unknown;
  fitTransaction("Test", undefined, () => {
    error = caught(() => Pca.fit(X));
    return { free() {} };
  });
  expect((error as RasoError).code).toBe("Reentrant");
});

// The TypeScript adapter never throws; the binding does not rely on that.
test("an observer that throws into the binding stops the fit as Unknown", () => {
  const data = Float64Array.from(X.flat());
  let calls = 0;
  const error = caught(() =>
    raw.pca_fit(data, X.length, 3, undefined, () => {
      calls++;
      throw new Error("raw");
    }),
  ) as { code: string; estimator: string };
  expect([error.code, error.estimator, calls]).toEqual(["Unknown", "Pca", 1]);
});

test("the binding continues on 0 alone", () => {
  const data = Float64Array.from(X.flat());
  for (const answer of [1, 2, 3, undefined]) {
    let calls = 0;
    const error = caught(() =>
      raw.pca_fit(data, X.length, 3, undefined, () => {
        calls++;
        return answer as number;
      }),
    ) as { code: string };
    expect([error.code, calls]).toEqual(["Interrupted", 1]);
  }
});
