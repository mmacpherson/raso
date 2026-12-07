import { expect, test } from "bun:test";
import { AUTO_RUN_MS, FAST_ROWS, decide, plausibleMs } from "../src/lib/autorun";
import { defaultClustering, defaultProjection, type RunConfig } from "../src/lib/playground";
import type { ProjectionMethod } from "../src/lib/projection";

const config = (a: ProjectionMethod, over: Partial<RunConfig> = {}): RunConfig => ({
  mode: "single",
  a: { method: a, options: defaultProjection() },
  b: { method: "pca", options: defaultProjection() },
  coloring: "none",
  clustering: defaultClustering(),
  ...over,
});
const base = { estimateMs: null, estimating: false, advisory: false };

test("a fit within the method's row limit runs by itself", () => {
  expect(decide({ ...base, rows: 240, config: config("tsne") })).toEqual({ action: "run" });
  expect(decide({ ...base, rows: 100000, config: config("pca") })).toEqual({ action: "run" });
  expect(decide({ ...base, rows: FAST_ROWS.umap, config: config("umap") })).toEqual({ action: "run" });
});

test("beyond the limit the timing probe decides, and the Run button is the fallback", () => {
  const slow = config("tsne");
  const rows = FAST_ROWS.tsne + 200;
  expect(decide({ ...base, rows, config: slow, estimating: true })).toEqual({ action: "wait" });
  expect(decide({ ...base, rows, config: slow, estimateMs: AUTO_RUN_MS - 1 })).toEqual({ action: "run" });
  expect(decide({ ...base, rows, config: slow, estimateMs: AUTO_RUN_MS + 1 })).toEqual({ action: "ask" });
  expect(decide({ ...base, rows, config: slow })).toEqual({ action: "ask" });
});

test("a method with no cost model and no row limit to spare asks", () => {
  const rows = FAST_ROWS.kmeans + 1;
  const kmeans = config("pca", { coloring: "kmeans" });
  expect(decide({ ...base, rows, config: kmeans })).toEqual({ action: "ask" });
  expect(decide({ ...base, rows: 1000, config: kmeans })).toEqual({ action: "run" });
});

test("every method in view counts, the second plot and the clustering included", () => {
  const rows = FAST_ROWS.tsne + 1000;
  expect(decide({ ...base, rows, config: config("pca") })).toEqual({ action: "run" });
  const compare = config("pca", { mode: "compare", b: { method: "tsne", options: defaultProjection() } });
  expect(decide({ ...base, rows, config: compare }).action).not.toBe("run");
  // Hidden in single mode.
  expect(decide({ ...base, rows, config: { ...compare, mode: "single" } })).toEqual({ action: "run" });
  const clustered = config("pca", { coloring: "agglomerative" });
  expect(decide({ ...base, rows: FAST_ROWS.agglomerative + 1, config: clustered }).action).not.toBe("run");
  // The dataset's own colors need no fit.
  expect(decide({ ...base, rows, config: config("pca", { coloring: "truth" }) })).toEqual({ action: "run" });
});

test("a size advisory always asks", () => {
  expect(decide({ ...base, rows: 100, config: config("pca"), advisory: true })).toEqual({ action: "ask" });
});

test("on the 1,000-point roll, the fast methods run and the dense ones ask", () => {
  const rows = 1000;
  for (const m of ["pca", "umap", "pacmap"] as const)
    expect(decide({ ...base, rows, config: config(m) })).toEqual({ action: "run" });
  // Isomap, spectral, kernel PCA and t-SNE take 8 to 37 s here: they wait for the probe, then ask.
  for (const m of ["tsne", "isomap", "spectral", "kernel_pca"] as const) {
    expect(decide({ ...base, rows, config: config(m), estimating: true })).toEqual({ action: "wait" });
    expect(decide({ ...base, rows, config: config(m), estimateMs: 8000 })).toEqual({ action: "ask" });
  }
  // Classical MDS is about 1.3 s: over its row limit, so the probe decides, and runs.
  expect(decide({ ...base, rows, config: config("mds"), estimateMs: 1400 })).toEqual({ action: "run" });
});

import { mayAutoRun, needsRunButton, supersedes } from "../src/lib/autorun";

const idle = { problem: null, action: "run" as const, waiting: true, parsing: false, hasFeatures: true, attemptKey: null, wanted: "k1", compatibleRunning: false };

test("an automatic run never starts while a file is read, for invalid settings, or twice for the same settings", () => {
  expect(mayAutoRun(idle)).toBe(true);
  expect(mayAutoRun({ ...idle, parsing: true })).toBe(false);
  expect(mayAutoRun({ ...idle, problem: "Seed must be a whole number" })).toBe(false);
  expect(mayAutoRun({ ...idle, action: "ask" })).toBe(false);
  expect(mayAutoRun({ ...idle, waiting: false })).toBe(false);
  expect(mayAutoRun({ ...idle, hasFeatures: false })).toBe(false);
  expect(mayAutoRun({ ...idle, attemptKey: "k1" })).toBe(false);
  expect(mayAutoRun({ ...idle, attemptKey: "k0" })).toBe(true);
  // A fit already running for what is wanted (the coloring changed since it started) is not repeated.
  expect(mayAutoRun({ ...idle, compatibleRunning: true })).toBe(false);
});

test("a cancelled or failed attempt gets the Run button; a finished or superseded one does not", () => {
  const base = { action: "run" as const, waiting: true, wanted: "k1", attemptKey: "k1" };
  expect(needsRunButton({ ...base, attemptEnded: "cancelled" })).toBe(true);
  expect(needsRunButton({ ...base, attemptEnded: "failed" })).toBe(true);
  expect(needsRunButton({ ...base, attemptEnded: "running" })).toBe(false);
  expect(needsRunButton({ ...base, attemptEnded: "finished" })).toBe(false);
  expect(needsRunButton({ ...base, attemptKey: "k0", attemptEnded: "cancelled" })).toBe(false);
  expect(needsRunButton({ ...base, action: "ask", attemptKey: null, attemptEnded: null })).toBe(true);
});

test("a fit is stopped when the settings it was started for no longer apply, but not for a plain recoloring", () => {
  const job = { projection: "p1", grouping: "" };
  expect(supersedes(job, { projection: "p1", grouping: "", clustered: false })).toBe(false);
  expect(supersedes(job, { projection: "p2", grouping: "", clustered: false })).toBe(true);
  expect(supersedes(job, { projection: "p1", grouping: "hdbscan", clustered: false })).toBe(false);
  expect(supersedes(job, { projection: "p1", grouping: "hdbscan", clustered: true })).toBe(true);
});

test("a noisy probe does not start a slow fit by itself", () => {
  // The CI failure: 1,000 rows of t-SNE (limit 450, about 10 s) estimated at under 2 s ran
  // unasked and took 12 s. An estimate far below what the row-count rule implies asks.
  const tsne = config("tsne");
  expect(plausibleMs(1000, ["tsne"])).toBeGreaterThanOrEqual(AUTO_RUN_MS * 0.95);
  for (const estimateMs of [0, 400, 1500, 1900])
    expect(decide({ ...base, rows: 1000, config: tsne, estimateMs }), `${estimateMs} ms`).toEqual({ action: "ask" });
  // A fast machine still runs by itself where the row rule and the estimate agree.
  expect(decide({ ...base, rows: 650, config: tsne, estimateMs: 1800 })).toEqual({ action: "run" });
  // Within every method's row limit nothing is demanded of an estimate.
  expect(plausibleMs(300, ["tsne", "umap"])).toBe(0);
  // Methods without a cost model are not judged by one.
  expect(plausibleMs(100000, ["kmeans"])).toBe(0);
});
