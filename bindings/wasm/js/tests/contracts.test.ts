// Lifecycle contracts that need a fresh module: run in its own process.
import { expect, test } from "bun:test";
import {
  Agglomerative, Dbscan, GaussianMixture, Hdbscan, init, isReady, Isomap, KernelPca, KMeans, Mds, Pacmap, Pca, Ppca,
  RasoError, SpectralEmbedding, Tsne, TruncatedSvd, Umap, type Model,
} from "../src/index";
import { call } from "../src/lifecycle";
import { oneShot } from "../src/model";
import rawInit, * as raw from "../src/wasm/raso.js";

const X = [[0, 1], [1, 0], [2, 2], [3, 1], [4, 5], [5, 3]];
const bytes = () => Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer();

function thrown(run: () => unknown): RasoError {
  try {
    run();
  } catch (error) {
    expect(error).toBeInstanceOf(RasoError);
    return error as RasoError;
  }
  throw new Error("expected a RasoError");
}

/** Counts calls of the binding's destructor while `run` runs. */
function frees(run: () => void): number {
  const prototype = raw.RawPca.prototype;
  const original = prototype.free;
  let count = 0;
  prototype.free = function (this: raw.RawPca) {
    count++;
    original.call(this);
  };
  try {
    run();
  } finally {
    prototype.free = original;
  }
  return count;
}

// Before init(): these can only pass if the check runs before the ABI.
test("data and options are validated before the module is touched", () => {
  const bad: (() => unknown)[] = [
    () => Pca.fit({ data: new Float64Array(5), rows: 2, cols: 3 }),
    () => Pca.fit({ data: new Float64Array(1), rows: 0.5, cols: 2 }),
    () => Pca.fit({ data: new Float64Array(0), rows: 2 ** 32, cols: 0 }),
    () => Pca.fit({ data: new Float64Array(0), rows: 2 ** 20, cols: 2 ** 20 }),
    () => Pca.fit([[1, 2], [3]]),
  ];
  for (const run of bad) expect(thrown(run).code).toBe("InvalidShape");
  const options: (() => unknown)[] = [
    () => Umap.fit(X, { nNeighbours: 5 } as never),
    () => Umap.fit(X, { nNeighbors: 2 ** 32 }),
    () => Umap.fit(X, { nNeighbors: 2.5 }),
    () => Umap.fit(X, { randomState: 2n ** 64n }),
    () => KMeans.fit(X, { initCenters: [[1], [1, 2]] }),
  ];
  for (const run of options) expect(["InvalidOption", "InvalidShape"]).toContain(thrown(run).code);
  expect(thrown(() => Pca.fit(X)).code).toBe("NotInitialized");
});

test("a failed init reports InitFailed until a retry succeeds", async () => {
  await expect(init(new Uint8Array([1, 2, 3]))).rejects.toMatchObject({ code: "InitFailed" });
  expect(isReady()).toBe(false);
  const error = thrown(() => Pca.fit(X));
  expect(error.code).toBe("InitFailed");
  expect(error.cause).toBeDefined();
  await init(await bytes());
  expect(isReady()).toBe(true);
});

test("free releases the Rust model exactly once, and conveniences free on every path", () => {
  const model = Pca.fit(X);
  expect(frees(() => {
    model.free();
    model.free();
  })).toBe(1);
  expect(frees(() => void Pca.fitTransform(X))).toBe(1);
  expect(frees(() => {
    expect(() => oneShot(Pca.fit(X), () => {
      throw new RangeError("while reading");
    })).toThrow(RangeError);
  })).toBe(1);
});

test("models cannot be constructed from outside, and errors name the estimator", () => {
  using model = Pca.fit(X);
  const Model = model.constructor as new (...args: unknown[]) => unknown;
  expect(() => new Model(Symbol("raso.internal"), "Pca", {})).toThrow(RasoError);
  const error = thrown(() => model.transform([[1, 2, 3]]));
  expect([error.code, error.estimator, error.details]).toEqual(["FeatureMismatch", "Pca", { expected: 2, got: 3 }]);
  model.free();
  expect(thrown(() => model.mean).estimator).toBe("Pca");
});

test("GMM precisions are checked per tag before the ABI", () => {
  const precisions = (p: unknown) => () => import("../src/index").then(({ GaussianMixture }) => GaussianMixture.fit(X, { precisionsInit: p as never }));
  return Promise.all([
    expect(precisions({ type: "full", data: [1, 0, 0, 1], shape: [1, 2, 1] })()).rejects.toMatchObject({ code: "InvalidOption", message: expect.stringContaining("[k, d, d]") }),
    expect(precisions({ type: "diag", data: [1], shape: [1, 2] })()).rejects.toMatchObject({ code: "InvalidOption", message: expect.stringContaining("shape needs 2") }),
  ]);
});

/** One fitted model of each class. */
const everyModel = (): Model<never>[] => [
  Pca.fit(X), TruncatedSvd.fit(X), KernelPca.fit(X), Ppca.fit(X, { nComponents: 1 }), Mds.fit(X),
  SpectralEmbedding.fit(X, { nNeighbors: 4 }), Isomap.fit(X, { nNeighbors: 4 }), Pacmap.fit(X, { nNeighbors: 2, numIters: [1, 1, 1] }),
  Tsne.fit(X, { perplexity: 2, nIter: 2 }), Umap.fit(X, { nNeighbors: 3, nEpochs: 2 }), Hdbscan.fit(X, { minClusterSize: 2 }),
  KMeans.fit(X, { nClusters: 2 }), Dbscan.fit(X), Agglomerative.fit(X), GaussianMixture.fit(X),
];

test("every getter and method of every model throws Disposed after free", () => {
  const models = everyModel();
  expect(models.length).toBe(15);
  for (const model of models) {
    model.free();
    const prototype = Object.getPrototypeOf(model);
    const names = Object.getOwnPropertyNames(prototype).filter((n) => n !== "constructor");
    expect(names.length).toBeGreaterThan(0);
    for (const name of names) {
      const getter = Object.getOwnPropertyDescriptor(prototype, name)!.get;
      const error = thrown(() => (getter ? getter.call(model) : (model as any)[name](X)));
      expect([name, error.code]).toEqual([name, "Disposed"]);
    }
  }
});

test("one code from each estimator's error table", () => {
  const nan = [[0, Number.NaN], [1, 0], [2, 2]];
  const cases: [string, string, () => unknown][] = [
    ["Pca", "InvalidComponents", () => Pca.fit(X, { nComponents: 0 })],
    ["TruncatedSvd", "NonFiniteInput", () => TruncatedSvd.fit(nan)],
    ["KernelPca", "InvalidKernel", () => KernelPca.fit(X, { gamma: -1 })],
    ["Ppca", "InvalidOptimization", () => Ppca.fit(X, { nComponents: 1, maxIter: 0 })],
    ["Mds", "NonSquareDistances", () => Mds.fitDistances(X)],
    ["SpectralEmbedding", "InvalidAffinity", () => SpectralEmbedding.fitAffinity([[0, 1], [2, 0]], { nComponents: 1 })],
    ["Isomap", "DisconnectedGraph", () => Isomap.fit([[0], [0.1], [9], [9.1]], { nNeighbors: 1, nComponents: 1 })],
    ["Pacmap", "InvalidLearningRate", () => Pacmap.fit(X, { learningRate: 0 })],
    ["Tsne", "PerplexityTooLarge", () => Tsne.fit(X, { perplexity: 100 })],
    ["Umap", "MinDistAboveSpread", () => Umap.fit(X, { nNeighbors: 3, minDist: 0.9, spread: 0.5 })],
    ["Hdbscan", "InvalidMinClusterSize", () => Hdbscan.fit(X, { minClusterSize: 1 })],
    ["KMeans", "InvalidParameter", () => KMeans.fit(X, { nClusters: 0 })],
    ["Dbscan", "InvalidParameter", () => Dbscan.fit(X, { eps: -1 })],
    ["Agglomerative", "NonFiniteInput", () => Agglomerative.fit(nan)],
    ["GaussianMixture", "InvalidParameter", () => GaussianMixture.fit(X, { regCovar: -1 })],
  ];
  const got = cases.map(([estimator, , run]) => {
    const error = thrown(run);
    return [estimator, error.estimator, error.code];
  });
  expect(got).toEqual(cases.map(([estimator, code]) => [estimator, estimator, code]));
});

test("UMAP reports a non-finite embedding as NumericalOverflow, stopped early or not", () => {
  // raso-dp9: ordinary data, a finite but enormous learning rate.
  const x = Array.from({ length: 50 }, (_, i) => [0, 1, 2].map((j) => (i * 7 + j * 3) % 31));
  const options = { nNeighbors: 5, init: "random", randomState: 0, nEpochs: 10, spread: 0.1, minDist: 0, learningRate: Number.MAX_VALUE } as const;
  const plain = thrown(() => Umap.fit(x, options));
  expect([plain.estimator, plain.code]).toEqual(["Umap", "NumericalOverflow"]);
  const stopped = thrown(() =>
    Umap.fit(x, options, { onProgress: (p) => (p.phase === "optimization" && p.step >= 2 ? "stop" : undefined) }),
  );
  expect([stopped.estimator, stopped.code]).toEqual(["Umap", "NumericalOverflow"]);
});

test("UMAP reports neighbour distances that overflow as NumericalOverflow", () => {
  const big = Array.from({ length: 10 }, (_, i) => [(i + 1) * 1e200, -(i + 1) * 1e200]);
  const error = thrown(() => Umap.fit(big, { nNeighbors: 3, nEpochs: 1 }));
  expect([error.estimator, error.code]).toEqual(["Umap", "NumericalOverflow"]);
});

test("repeated fit and free reuses WebAssembly memory", async () => {
  const { memory } = await rawInit(); // already initialised: returns the exports
  const cycle = () => {
    for (const model of everyModel()) model.free();
  };
  for (let i = 0; i < 5; i++) cycle();
  const settled = memory.buffer.byteLength;
  for (let i = 0; i < 25; i++) cycle();
  expect(memory.buffer.byteLength).toBe(settled);
}, 60_000);

// Last: poisoning is terminal for the process.
test("a poisoned module runs no destructor", () => {
  const model = Pca.fit(X);
  thrown(() => call("Test", () => {
    throw new WebAssembly.RuntimeError("unreachable");
  }));
  expect(frees(() => model.free())).toBe(0);
});
