import { beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { DATASETS } from "../src/lib/datasets";
import {
  CLUSTER_COSTS,
  describeDuration,
  describeProgress,
  estimateRun,
  needsEstimate,
  predict,
  PROBE_DEADLINE_MS,
  PROJECTION_COSTS,
  sampleRows,
  unestimated,
  type CostModel,
} from "../src/lib/estimate";
import { defaultClustering, defaultProjection, type RunConfig } from "../src/lib/playground";
import { createProbeBackend } from "../src/lib/backend";
import { loadWasm } from "./support/wasm";

// These tests run real fits in WebAssembly. Bun's 5 s default leaves too
// little room on a loaded machine or CI runner, where they run several times
// slower than on a quiet one.
setDefaultTimeout(60_000);

let wasm: Awaited<ReturnType<typeof loadWasm>>;
beforeAll(async () => {
  wasm = await loadWasm();
});

const config = (method: "tsne" | "pca" | "mds"): RunConfig => ({
  mode: "single",
  a: { method, options: defaultProjection() },
  b: { method: "pca", options: defaultProjection() },
  coloring: "none",
  clustering: defaultClustering(),
});

test("a single timing scales with the method's power of the rows", () => {
  const model: CostModel = { probeRows: 100, setupPower: 2 };
  expect(predict(model, 100, [10])).toBe(10);
  expect(predict(model, 1000, [10])).toBeCloseTo(1000);
});

test("two timings separate setup from the cost of an iteration", () => {
  // 40 ms of setup and 2 ms an iteration on 400 rows.
  const tsne = PROJECTION_COSTS.tsne!;
  const timings = tsne.iterations!.probe.map((i) => 40 + 2 * i);
  expect(predict(tsne, 400, timings, 1000)).toBeCloseTo(2040);
  expect(predict(tsne, 2000, timings, 1000)).toBeCloseTo(25 * 2040);
  expect(predict(tsne, 2000, timings, 250)).toBeCloseTo(25 * 540);
  const umap = PROJECTION_COSTS.umap!;
  const linear = umap.iterations!.probe.map((i) => 40 + 2 * i);
  expect(predict(umap, 2000, linear, 250)).toBeCloseTo(4 * 540);
});

test("timer noise never gives a negative cost", () => {
  const tsne = PROJECTION_COSTS.tsne!;
  expect(predict(tsne, 800, [10, 9], 1000)).toBeCloseTo(40);
  expect(predict(tsne, 800, [0, 50], 1000)).toBeGreaterThan(0);
});

test("every probe is small and valid", () => {
  for (const model of [...Object.values(PROJECTION_COSTS), ...Object.values(CLUSTER_COSTS)]) {
    if (!model) continue;
    expect(model.probeRows).toBeLessThanOrEqual(600);
    if (model.iterations) expect(model.iterations.probe[0]).toBeLessThan(model.iterations.probe[1]);
  }
});

test("a sample keeps whole rows spread through the table", () => {
  const input = { data: Float64Array.from({ length: 20 }, (_, i) => i), nSamples: 10, nFeatures: 2 };
  expect(Array.from(sampleRows(input, 5).data)).toEqual([0, 1, 4, 5, 8, 9, 12, 13, 16, 17]);
  expect(sampleRows(input, 20)).toBe(input);
});

test("only slow methods on enough rows are timed", () => {
  expect(needsEstimate(240, config("tsne"))).toBe(false);
  expect(needsEstimate(2000, config("tsne"))).toBe(true);
  expect(needsEstimate(100000, config("pca"))).toBe(false);
  expect(needsEstimate(2000, { ...config("pca"), coloring: "dbscan" })).toBe(true);
  expect(estimateRun(DATASETS[0], config("tsne"), wasm)).toBe(0);
});

test("k-means and mixtures are left out and said to be", () => {
  const gmm = { ...config("pca"), coloring: "gmm" as const };
  expect(needsEstimate(100000, gmm)).toBe(false);
  expect(unestimated(100000, gmm)).toBe(true);
  expect(unestimated(2000, gmm)).toBe(false);
  expect(unestimated(100000, config("tsne"))).toBe(false);
});

test("a graph method probes a sample whose graph needs more neighbors", () => {
  // Five tight groups: 15 neighbors never leave a group.
  const input = {
    data: Float64Array.from({ length: 1000 * 2 }, (_, i) => (Math.floor(i / 2) % 5) * 100 + Math.sin(i * 12.9898)),
    nSamples: 1000,
    nFeatures: 2,
  };
  const isomap = { ...config("pca"), a: { method: "isomap" as const, options: defaultProjection() } };
  expect(estimateRun(input, isomap, wasm)).toBeGreaterThan(0);
});

test("an estimate runs the real probes and scales them", () => {
  const input = {
    data: Float64Array.from({ length: 1000 * 3 }, (_, i) => Math.sin(i * 1.7)),
    nSamples: 1000,
    nFeatures: 3,
  };
  // A clock that charges each probe 100 ms: no per-iteration cost shows. That is not an
  // estimate of "free iterations" (625 ms on 1,000 rows, the setup alone, which would let
  // a long fit start by itself) but no estimate: see the noise tests below.
  let t = 0;
  expect(estimateRun(input, config("tsne"), wasm, () => (t += 100))).toBeNull();
  // Methods timed once, with no iterations to separate, scale their one timing.
  t = 0;
  expect(estimateRun(input, config("mds"), wasm, () => (t += 100))).toBeCloseTo(100 * (1000 / 400) ** 2.4, 0);
  const measured = estimateRun(input, config("mds"), wasm);
  expect(measured).toBeGreaterThan(0);
});

test("a failing probe gives no estimate", () => {
  const input = { data: new Float64Array(3000).fill(NaN), nSamples: 1000, nFeatures: 3 };
  expect(estimateRun(input, config("tsne"), wasm)).toBeNull();
});

test("durations are coarse", () => {
  expect([300, 4200, 56800, 130000, 4e6].map(describeDuration)).toEqual([
    "under a second", "about 4 s", "about 55 s", "about 2 min", "over an hour",
  ]);
});

test("the running line says what is known", () => {
  expect(describeProgress(3400, null)).toBe("3 s elapsed");
  // A step the estimate leaves out is named, and no time left is claimed.
  expect(describeProgress(12000, 55000, "k-means")).toBe("12 s elapsed · estimated about 55 s without k-means, which is not estimated");
  expect(describeProgress(70000, 55000, "k-means")).toBe("70 s elapsed · taking longer than the 55 s estimated without k-means");
  expect(describeProgress(3400, null, "the Gaussian mixture")).toBe("3 s elapsed · the time of the Gaussian mixture is not estimated");
  expect(describeProgress(12000, 55000, null)).toBe("12 s elapsed · estimated total about 55 s, about 45 s left");
  expect(describeProgress(12000, 55000)).toBe("12 s elapsed · estimated total about 55 s, about 45 s left");
  expect(describeProgress(70000, 55000)).toBe("70 s elapsed · taking longer than the 55 s estimated");
});

test("the timing probes report progress as the real fit does, so that they time what the fit costs", () => {
  const roll = DATASETS.find((d) => d.id === "swiss-roll")!;
  const input = { data: roll.data, nSamples: roll.nSamples, nFeatures: roll.nFeatures };
  const isomap: RunConfig = { ...config("mds"), a: { method: "isomap", options: defaultProjection() } };
  let reports = 0;
  const probing = createProbeBackend(() => reports++);
  expect(estimateRun(input, isomap, probing)).not.toBeNull();
  // The eigensolver alone reports thousands of times on the probe's 300 rows.
  expect(reports).toBeGreaterThan(1000);
  // A plain backend reports nothing: the estimate it gave was for a fit that is not run.
  reports = 0;
  estimateRun(input, isomap, wasm);
  expect(reports).toBe(0);
});

// A clock that gives each timed fit the next duration in the list (the untimed warm-up does not call it).
const steppedClock = (durations: number[]) => {
  let now = 0,
    calls = 0,
    next = 0;
  return () => {
    if (calls++ % 2 === 1) now += durations[next++] ?? 0;
    return now;
  };
};
const rollInput = () => {
  const roll = DATASETS.find((d) => d.id === "swiss-roll")!;
  return { data: roll.data, nSamples: roll.nSamples, nFeatures: roll.nFeatures };
};

test("timings that do not show more iterations taking longer give no estimate, not a small one", () => {
  const tsne = config("tsne");
  // The second timing (51 iterations) is not slower than the first (1): noise. Measured again, still noise.
  expect(estimateRun(rollInput(), tsne, wasm, steppedClock([300, 280, 310, 300]))).toBeNull();
  expect(estimateRun(rollInput(), tsne, wasm, steppedClock([300, 300, 300, 300]))).toBeNull();
  // Noise that clears on the second measurement gives an estimate from that one.
  const again = estimateRun(rollInput(), tsne, wasm, steppedClock([300, 280, 300, 800]));
  expect(again).not.toBeNull();
  expect(again!).toBeGreaterThan(2000);
});

test("a first measurement that is fine is used as it is", () => {
  const estimate = estimateRun(rollInput(), config("tsne"), wasm, steppedClock([300, 800]));
  expect(estimate).not.toBeNull();
  // (800 - 300) / 50 ms per iteration, at 1,000 iterations on 1,000 rows (2.5 times 400), squared.
  const each = 10,
    setup = 300 - each;
  expect(estimate!).toBeCloseTo(setup * 2.5 ** 2 + 1000 * each * 2.5 ** 2, 0);
});

test("the probe's deadline is the one the browser test simulates", () => {
  // tests/browser/verify-playground.mjs jumps its (simulated) clock by this much.
  expect(PROBE_DEADLINE_MS).toBe(15000);
});
