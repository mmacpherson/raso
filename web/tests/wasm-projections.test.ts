import { beforeAll, expect, test } from "bun:test";
import { loadWasm } from "./support/wasm";

let wasm: Awaited<ReturnType<typeof loadWasm>>;
beforeAll(async () => { wasm = await loadWasm(); });
const data = new Float64Array([1, 0, 0, -1, 0, 0, 0, 2, 0, 0, -2, 0, 0, 0, 0.5, 0, 0, -0.5]);
test("new WASM exports return finite correctly shaped embeddings", () => {
  const results = [
    wasm.pca_fit_transform(data, 6, 3, 2),
    wasm.ppca_fit_transform(data, 6, 3, 2, 200, 1e-6, 42n),
    wasm.mds_fit_transform(data, 6, 3, 2),
    wasm.tsne_fit_transform(data, 6, 3, 2, 2.5, 200, 50, "euclidean", 42n),
  ];
  for (const coords of results) {
    expect(coords.length).toBe(12);
    expect(coords.every(Number.isFinite)).toBe(true);
  }
});
test("invalid WASM parameters throw JS errors without trapping subsequent valid calls", () => {
  expect(() => wasm.pca_fit_transform(data, 6, 3, 0)).toThrow();
  expect(() => wasm.ppca_fit_transform(data, 6, 3, 3, 20, 1e-6, 42n)).toThrow();
  expect(() => wasm.mds_fit_transform(data, 0, 3, 2)).toThrow();
  expect(wasm.pca_fit_transform(data, 6, 3, 2).length).toBe(12);
});
