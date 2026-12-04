// N1 (Codex): the terminal states win. After free(), every model method throws
// Disposed before checking its argument; after a trap, every estimator and
// every model method throws Poisoned before checking anything. Own process:
// it poisons the module.
import { expect, test } from "bun:test";
import * as raso from "../src/index";
import { call } from "../src/lifecycle";

await raso.init(await Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());

const rows: number[][] = [];
for (let i = 0; i < 30; i++) rows.push([i % 3, (i * 7) % 11, (i * 5) % 13 / 2]);
const BAD_DATA = [[1], [2, 3]];
const BAD_OPTIONS = { notAnOption: 1 };

function code(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    expect(error).toBeInstanceOf(raso.RasoError);
    return (error as raso.RasoError).code;
  }
  return "none";
}

const fits: [string, () => raso.Model][] = [
  ["Pca", () => raso.Pca.fit(rows)],
  ["TruncatedSvd", () => raso.TruncatedSvd.fit(rows)],
  ["KernelPca", () => raso.KernelPca.fit(rows)],
  ["Ppca", () => raso.Ppca.fit(rows)],
  ["Mds", () => raso.Mds.fit(rows)],
  ["SpectralEmbedding", () => raso.SpectralEmbedding.fit(rows, { nNeighbors: 10 })],
  ["Isomap", () => raso.Isomap.fit(rows, { nNeighbors: 10 })],
  ["Pacmap", () => raso.Pacmap.fit(rows, { nNeighbors: 5 })],
  ["Tsne", () => raso.Tsne.fit(rows, { perplexity: 5, nIter: 10 })],
  ["Umap", () => raso.Umap.fit(rows, { nNeighbors: 5, nEpochs: 5 })],
  ["Hdbscan", () => raso.Hdbscan.fit(rows)],
  ["KMeans", () => raso.KMeans.fit(rows, { nClusters: 3 })],
  ["Dbscan", () => raso.Dbscan.fit(rows, { eps: 3 })],
  ["Agglomerative", () => raso.Agglomerative.fit(rows, { nClusters: 3 })],
  ["GaussianMixture", () => raso.GaussianMixture.fit(rows, { nComponents: 2 })],
];

/** Every method (not getter) a model class defines, called with bad input. */
function methods(model: raso.Model): [string, () => unknown][] {
  const out: [string, () => unknown][] = [];
  for (let p = Object.getPrototypeOf(model); p && p !== Object.prototype; p = Object.getPrototypeOf(p)) {
    for (const [name, d] of Object.entries(Object.getOwnPropertyDescriptors(p))) {
      if (["constructor", "free", "live", "read"].includes(name) || typeof d.value !== "function") continue;
      out.push([name, () => (model as unknown as Record<string, (x: unknown) => unknown>)[name](BAD_DATA)]);
    }
  }
  return out;
}

/** Every function of every estimator namespace, with bad data and bad options. */
const estimatorCalls: [string, () => unknown][] = Object.entries(raso).flatMap(([name, value]) =>
  value !== null && typeof value === "object" && Object.isFrozen(value)
    ? Object.entries(value as Record<string, unknown>)
        .filter(([, f]) => typeof f === "function")
        .map(([f, fn]): [string, () => unknown] => [
          `${name}.${f}`,
          () => (fn as (x: unknown, o: unknown) => unknown)(BAD_DATA, BAD_OPTIONS),
        ])
    : [],
);

test("a freed model throws Disposed from every method, whatever the argument", () => {
  let checked = 0;
  for (const [name, fit] of fits) {
    const model = fit();
    const calls = methods(model);
    model.free();
    for (const [method, run] of calls) {
      expect(`${name}.${method}: ${code(run)}`).toBe(`${name}.${method}: Disposed`);
      checked++;
    }
  }
  expect(checked).toBe(17);
});

test("after a trap, every estimator and model method throws Poisoned first", () => {
  const live = fits.map(([name, fit]) => [name, fit()] as const);
  for (const [name, run] of estimatorCalls) {
    expect(`${name}: ${code(run)}`).not.toBe(`${name}: Poisoned`); // bad input is still bad
  }
  code(() =>
    call("Test", () => {
      throw new WebAssembly.RuntimeError("unreachable");
    }),
  );
  expect(estimatorCalls.length).toBe(34);
  for (const [name, run] of estimatorCalls) expect(`${name}: ${code(run)}`).toBe(`${name}: Poisoned`);
  for (const [name, model] of live) {
    for (const [method, run] of methods(model)) {
      expect(`${name}.${method}: ${code(run)}`).toBe(`${name}.${method}: Poisoned`);
    }
  }
});
