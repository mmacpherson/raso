import { beforeAll, expect, test } from "bun:test";
import init, { pca_fit_transform, ppca_fit_transform, mds_fit_transform, tsne_fit_transform } from "../src/wasm/raso_wasm";

beforeAll(async () => {
  await init({ module_or_path: await Bun.file(new URL("../src/wasm/raso_wasm_bg.wasm", import.meta.url)).arrayBuffer() });
});
const data = new Float64Array([1, 0, 0, -1, 0, 0, 0, 2, 0, 0, -2, 0, 0, 0, 0.5, 0, 0, -0.5]);
test("new WASM exports return finite correctly shaped embeddings", () => {
  const results = [
    pca_fit_transform(data, 6, 3, 2),
    ppca_fit_transform(data, 6, 3, 2, 200, 1e-6, 42n),
    mds_fit_transform(data, 6, 3, 2),
    tsne_fit_transform(data, 6, 3, 2, 2.5, 200, 50, "euclidean", 42n),
  ];
  for (const coords of results) {
    expect(coords.length).toBe(12);
    expect(coords.every(Number.isFinite)).toBe(true);
  }
});
test("invalid WASM parameters throw JS errors without trapping subsequent valid calls", () => {
  expect(() => pca_fit_transform(data, 6, 3, 0)).toThrow();
  expect(() => ppca_fit_transform(data, 6, 3, 3, 20, 1e-6, 42n)).toThrow();
  expect(() => mds_fit_transform(data, 0, 3, 2)).toThrow();
  expect(pca_fit_transform(data, 6, 3, 2).length).toBe(12);
});
