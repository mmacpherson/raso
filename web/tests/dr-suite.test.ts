import { beforeAll, expect, test } from "bun:test";
import init, * as wasm from "../src/wasm/raso_wasm";
import { project, METHODS } from "../src/lib/projection";

beforeAll(async () => { await init({ module_or_path: await Bun.file(new URL("../src/wasm/raso_wasm_bg.wasm", import.meta.url)).arrayBuffer() }); });
const input = {data: new Float64Array([0,0,0, 1,0,0, 2,1,0, 3,1,1, 4,2,1, 5,3,2]), nSamples:6, nFeatures:3};
const options = { nNeighbors:3, minDist:0.1, nEpochs:30, metric:"euclidean", seed:42, ppcaMaxIter:30, ppcaTol:1e-6, pacmapIter:30 };
for (const method of ["svd", "kernel_pca", "spectral", "isomap", "pacmap"] as const) {
  test(`${method} comparison routes to a real finite WASM embedding`, () => {
    expect(METHODS.some(m => m.id === method)).toBe(true);
    const result = project(method, input, options, wasm);
    expect(result.coords.length).toBe(12);
    expect(result.coords.every(Number.isFinite)).toBe(true);
    expect(result.elapsedMs).toBeGreaterThanOrEqual(0);
  });
}
test("new bindings report invalid parameters without trapping", () => {
  expect(() => wasm.svd_fit_transform(input.data, 6, 3, 0)).toThrow();
  expect(() => wasm.kernel_pca_fit_transform(input.data, 6, 3, 2, "unknown", 0.2, 3, 1)).toThrow();
  expect(() => wasm.spectral_fit_transform(input.data, 6, 3, 2, 0)).toThrow();
  expect(() => wasm.isomap_fit_transform(input.data, 6, 3, 2, 0)).toThrow();
  expect(() => wasm.pacmap_fit_transform(input.data, 6, 3, 2, 0, 30, 42n)).toThrow();
  expect(wasm.svd_fit_transform(input.data, 6, 3, 2).length).toBe(12);
});
