// Every projection, at the demo's own settings, on the demo's own datasets.
import { beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { DATASETS as SHOWN, makeSwissRoll } from "../src/lib/datasets";

// The floors below were measured on the 240-point roll; the demo shows 1,000 points
// (Isomap, spectral embedding and kernel PCA take half a minute on those).
const DATASETS = SHOWN.map((d) => (d.id === "swiss-roll" ? makeSwissRoll(240) : d));
import { defaultProjection } from "../src/lib/playground";
import {
  METHODS,
  project,
  tsneExaggerationIterations,
  type ProjectionMethod,
} from "../src/lib/projection";
import { loadWasm, preservation } from "./support/wasm";

// These tests run real fits in WebAssembly. Bun's 5 s default leaves too
// little room on a loaded machine or CI runner, where they run several times
// slower than on a quiet one.
setDefaultTimeout(60_000);

let wasm: Awaited<ReturnType<typeof loadWasm>>;
beforeAll(async () => {
  wasm = await loadWasm();
});

// Floors on 10-nearest-neighbor preservation, about 0.05 to 0.08 below the
// values measured when they were set. `null`: the demo's 15 neighbors leave the
// graph disconnected, which has its own test below. PCA, MDS and SVD keep
// two-feature data exactly.
const FLOORS: Record<ProjectionMethod, (number | null)[]> = {
  // 10D blobs, swiss roll, moons, varying density
  pca: [0.28, 0.54, 0.99, 0.99],
  ppca: [0.28, 0.54, 0.45, 0.35],
  mds: [0.28, 0.54, 0.99, 0.99],
  svd: [0.28, 0.63, 0.99, 0.99],
  kernel_pca: [0.17, 0.46, 0.91, 0.22],
  umap: [0.43, 0.7, 0.8, 0.69],
  tsne: [0.52, 0.73, 0.86, 0.82],
  spectral: [null, 0.56, 0.79, 0.44],
  isomap: [null, 0.56, 0.85, 0.55],
  pacmap: [0.41, 0.66, 0.8, 0.66],
};

test("there is a floor for every method and dataset", () => {
  expect(Object.keys(FLOORS).sort()).toEqual(METHODS.map((m) => m.id).sort());
  for (const floors of Object.values(FLOORS))
    expect(floors.length).toBe(DATASETS.length);
});

for (const { id } of METHODS)
  DATASETS.forEach((dataset, i) => {
    const floor = FLOORS[id][i];
    if (floor === null) return;
    test(`${id} keeps neighborhoods on ${dataset.id} at the demo's settings`, () => {
      const { coords } = project(id, dataset, defaultProjection(), wasm);
      expect(preservation(dataset, coords)).toBeGreaterThan(floor);
    });
  });

for (const method of ["spectral", "isomap"] as const)
  test(`${method} on separated blobs says what to change`, () => {
    const blobs = DATASETS[0];
    expect(() => project(method, blobs, defaultProjection(), wasm)).toThrow(
      /Neighbors at 15 .* Raise Neighbors/,
    );
    const options = { ...defaultProjection(), graphNeighbors: 48 };
    expect(project(method, blobs, options, wasm).coords.length).toBe(
      2 * blobs.nSamples,
    );
  });

// Runs of 250 iterations or fewer were once exaggerated throughout.
DATASETS.forEach((dataset, i) => {
  test(`a 250-iteration t-SNE keeps neighborhoods on ${dataset.id}`, () => {
    const options = { ...defaultProjection(), tsneIter: 250 };
    const { coords } = project("tsne", dataset, options, wasm);
    expect(preservation(dataset, coords)).toBeGreaterThan([0.52, 0.76, 0.86, 0.81][i]);
  });
});

test("t-SNE's exaggeration phase leaves 250 iterations to refine", () => {
  expect(defaultProjection().tsneIter).toBe(1000);
  for (let iterations = 1; iterations <= 2000; iterations++) {
    const phase = tsneExaggerationIterations(iterations);
    expect(phase).toBeLessThanOrEqual(250);
    expect(phase).toBeLessThan(iterations);
    if (phase > 0) expect(iterations - phase).toBeGreaterThanOrEqual(250);
  }
  expect(
    [250, 251, 400, 500, 1000, 5000].map(tsneExaggerationIterations),
  ).toEqual([0, 1, 150, 250, 250, 250]);
});
