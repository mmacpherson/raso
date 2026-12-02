import { describe, expect, test } from "bun:test";
import { compareProjections, project, type ProjectionBackend } from "../src/lib/projection";

const dataset = { data: new Float64Array([1, 2, 3, 4, 5, 6, 7, 8, 9]), nSamples: 3, nFeatures: 3 };
const options = { nNeighbors: 2, minDist: 0.1, nEpochs: 50, metric: "euclidean", seed: 42, ppcaMaxIter: 200, ppcaTol: 1e-6 };
function backend(calls: { method: string; data: Float64Array; args: unknown[] }[]): ProjectionBackend {
  const fn = (method: string) => (data: Float64Array, ...args: unknown[]) => {
    calls.push({ method, data, args });
    const k = method === "umap" ? args[3] as number : args[2] as number;
    return new Float64Array((args[0] as number) * k).fill(2);
  };
  return { svd_fit_transform: fn("svd"), kernel_pca_fit_transform: fn("kernel_pca"), spectral_fit_transform: fn("spectral"), isomap_fit_transform: fn("isomap"), pacmap_fit_transform: fn("pacmap"), pca_fit_transform: fn("pca"), ppca_fit_transform: fn("ppca"), mds_fit_transform: fn("mds"), umap_fit_transform: fn("umap"), tsne_fit_transform: fn("tsne") };
}

describe("projection comparison", () => {
  test("both sides receive the same unchanged high-dimensional dataset", () => {
    const calls: { method: string; data: Float64Array; args: unknown[] }[] = [];
    const original = dataset.data.slice();
    let clock = 0;
    const result = compareProjections("pca", "umap", dataset, options, backend(calls), () => ++clock);
    expect(calls.map(c => c.method)).toEqual(["pca", "umap"]);
    expect(calls.every(c => c.data === dataset.data)).toBe(true);
    expect(dataset.data).toEqual(original);
    expect(result.a.elapsedMs).toBe(1);
    expect(result.b.elapsedMs).toBe(1);
    expect(result.a.coords.length).toBe(6);
    expect(result.b.coords.length).toBe(6);
  });
  test("PPCA keeps q < d and explicitly pads its 1D result for a 2D input", () => {
    const calls: { method: string; data: Float64Array; args: unknown[] }[] = [];
    const ds = { data: new Float64Array([1, 2, 3, 4, 5, 6]), nSamples: 3, nFeatures: 2 };
    const result = project("ppca", ds, options, backend(calls));
    expect(result.dimensions).toBe(1);
    expect(calls[0].args[2]).toBe(1);
    expect(Array.from(result.coords)).toEqual([2, 0, 2, 0, 2, 0]);
  });
  test("MDS is routed through the dedicated WASM export", () => {
    const calls: { method: string; data: Float64Array; args: unknown[] }[] = [];
    project("mds", dataset, options, backend(calls));
    expect(calls[0].method).toBe("mds");
  });
  test("backend failures are surfaced rather than replaced with another method", () => {
    const api = backend([]);
    api.pca_fit_transform = () => { throw new Error("eigensolver failed"); };
    expect(() => project("pca", dataset, options, api)).toThrow("eigensolver failed");
  });
  test("invalid or nonfinite backend output is rejected before canvas drawing", () => {
    const api = backend([]);
    api.pca_fit_transform = () => new Float64Array([NaN, 1, 2, 3, 4, 5]);
    expect(() => project("pca", dataset, options, api)).toThrow();
    api.pca_fit_transform = () => new Float64Array([1]);
    expect(() => project("pca", dataset, options, api)).toThrow();
  });
});
