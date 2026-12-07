import { beforeAll, expect, test } from "bun:test";
import { loadWasm } from "./support/wasm";
import {
  runPlayground,
  defaultClustering,
  defaultProjection,
  sizeAdvisory,
  type RunConfig,
} from "../src/lib/playground";
import { parseCsv, prepare } from "../src/lib/table";
let wasm: Awaited<ReturnType<typeof loadWasm>>;
beforeAll(async () => { wasm = await loadWasm(); });
const input = prepare(
  parseCsv("x,y,z\n0,0,1\n.1,.2,1\n.3,-.1,1\n10,9,2\n10.1,9.2,2\n9.9,8.8,2"),
  {
    features: [0, 1, 2],
    label: null,
    standardize: false,
    sample: null,
    seed: 42,
  },
);
const config: RunConfig = {
  mode: "single",
  a: { method: "pca", options: defaultProjection() },
  b: { method: "mds", options: defaultProjection() },
  coloring: "none",
  clustering: {
    ...defaultClustering(),
    nClusters: 2,
    minClusterSize: 2,
    minSamples: 2,
  },
};
test("single mode fits just A, without clustering or hidden B", () => {
  const b = {
    ...config.b,
    method: "tsne" as const,
    options: { ...defaultProjection(), tsneIter: 0 },
  };
  const r = runPlayground(input, { ...config, b }, wasm);
  expect(r.b).toBeUndefined();
  expect(r.a.coords.length).toBe(12);
  expect(r.labels).toEqual([0, 0, 0, 0, 0, 0]);
});
for (const mode of ["single", "compare"] as const)
  for (const coloring of [
    "hdbscan",
    "kmeans",
    "dbscan",
    "agglomerative",
    "gmm",
  ] as const)
    test(`${mode} routes ${coloring} on shared source rows`, () => {
      const original = input.data.slice();
      const r = runPlayground(input, { ...config, mode, coloring }, wasm);
      expect(r.labels.length).toBe(6);
      expect(r.b?.coords.length).toBe(mode === "compare" ? 12 : undefined);
      expect(input.data).toEqual(original);
      expect(r.input.sourceRows).toEqual(input.sourceRows);
    });
test("coloring by the dataset's truth fits no clustering", () => {
  const r = runPlayground(input, { ...config, coloring: "truth" }, wasm);
  expect(r.labels).toEqual([0, 0, 0, 0, 0, 0]);
  expect(r.clusterMs).toBe(0);
  expect(sizeAdvisory(50000, 20, { ...config, coloring: "truth" })).toBeNull();
});
test("large linear runs are allowed; dense methods get an advisory, not a hard cap", () => {
  expect(sizeAdvisory(50000, 20, config)).toBeNull();
  expect(sizeAdvisory(50000, 20, { ...config, coloring: "kmeans" })).toBeNull();
  expect(sizeAdvisory(50000, 20, { ...config, mode: "compare" })).toContain(
    "GiB",
  );
  expect(sizeAdvisory(50000, 20, { ...config, coloring: "dbscan" })).toContain(
    "subsample",
  );
});

for (const method of [
  "pca",
  "ppca",
  "svd",
  "mds",
  "kernel_pca",
  "spectral",
  "isomap",
  "pacmap",
  "tsne",
  "umap",
] as const)
  for (const mode of ["single", "compare"] as const)
    test(`${mode} supports ${method} with its own projection settings`, () => {
      const r = runPlayground(
        input,
        { ...config, mode, a: { method, options: defaultProjection() } },
        wasm,
      );
      expect(r.a.method).toBe(method);
      expect(r.a.coords.every(Number.isFinite)).toBe(true);
      if (mode === "compare") expect(r.b!.method).toBe("mds");
    });
