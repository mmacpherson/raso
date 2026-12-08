// Estimated fitting time, calibrated on the viewer's machine: each slow method
// is timed on a few hundred of the selected rows and the timing is scaled to
// all of them with the method's cost model. The estimate comes from these
// timing probes, not from the running fit, whose own progress is shown beside
// it (fitprogress.ts).
import { cluster, type ClusterMethod } from "./clustering";
import { clusters, type RunConfig } from "./playground";
import {
  project,
  type ProjectionInput,
  type ProjectionMethod,
  type ProjectionOptions,
} from "./projection";
import type { DemoBackend } from "./backend";

/**
 * Fit time as `setup * (n / m)^setupPower + T * perIteration * (n / m)^power`
 * for `n` rows when measured on `m = probeRows`. Methods without an
 * `iterations` entry have only the first term. The powers were fitted to
 * timings of the demo's WebAssembly module on 250 to 4,000 rows; those of the
 * dense methods (Isomap, spectral embedding, kernel PCA) were checked against
 * Chromium on 300 to 1,000 rows, where fits with progress reporting, as real
 * runs are, ran at about n^3.1. The probes must report progress too (see
 * playground.worker.ts): a plain fit is faster (in Bun, Isomap on 1,000
 * points took 25 s plain and 51 s with progress), so an estimate from it is low.
 */
export interface CostModel {
  probeRows: number;
  setupPower: number;
  iterations?: {
    option: "tsneIter" | "nEpochs" | "pacmapIter";
    probe: [number, number];
    power: number;
  };
}

/**
 * `null`: linear in rows and over in well under a second at the demo's limit of
 * 256 columns, so not worth estimating.
 */
export const PROJECTION_COSTS: Record<ProjectionMethod, CostModel | null> = {
  pca: null,
  svd: null,
  ppca: null,
  // Dense n-by-n eigenproblems. Above n^3 where the matrix outgrows the cache.
  mds: { probeRows: 400, setupPower: 2.4 },
  kernel_pca: { probeRows: 300, setupPower: 3.4 },
  spectral: { probeRows: 300, setupPower: 3.3 },
  isomap: { probeRows: 300, setupPower: 3.2 },
  // Exact t-SNE: affinities and every iteration visit all pairs of rows.
  tsne: {
    probeRows: 400,
    setupPower: 2,
    iterations: { option: "tsneIter", probe: [1, 51], power: 2 },
  },
  umap: {
    probeRows: 500,
    setupPower: 1,
    iterations: { option: "nEpochs", probe: [1, 41], power: 1 },
  },
  // Exact neighbor search once, then a fixed number of pairs per row.
  pacmap: {
    probeRows: 500,
    setupPower: 2,
    iterations: { option: "pacmapIter", probe: [3, 123], power: 1 },
  },
};

/**
 * `null` for k-means and mixtures: their time depends on how soon they
 * converge, which a sample does not predict (estimates scaled from samples were
 * 6 to 17 times too high).
 */
export const CLUSTER_COSTS: Record<ClusterMethod, CostModel | null> = {
  hdbscan: { probeRows: 600, setupPower: 2 },
  dbscan: { probeRows: 600, setupPower: 2 },
  agglomerative: { probeRows: 600, setupPower: 2 },
  kmeans: null,
  gmm: null,
};

/** Steps whose time is left out of an estimate, worth saying at this size. */
export const unestimated = (rows: number, config: RunConfig) =>
  rows > 10000 && ["kmeans", "gmm"].includes(config.coloring);

/** Estimates below this are not shown. */
export const WORTH_SHOWING_MS = 2000;

/**
 * How long the page waits for the timing probe before it asks without a time. A probe
 * takes seconds (4 s for the dense methods here); one that has said nothing after this
 * long (a stalled worker, a very slow machine) must not leave the page waiting for good.
 * An answer that comes later still replaces the missing time.
 */
export const PROBE_DEADLINE_MS = 15000;

/**
 * Milliseconds for `rows` rows. `timings` holds one probe timing, or two taken
 * at the model's two iteration counts.
 */
export function predict(
  model: CostModel,
  rows: number,
  timings: number[],
  iterations = 0,
): number {
  const scale = rows / model.probeRows;
  const it = model.iterations;
  if (!it) return timings[0] * scale ** model.setupPower;
  const [low, high] = it.probe;
  const each = Math.max(0, (timings[1] - timings[0]) / (high - low));
  const setup = Math.max(0, timings[0] - each * low);
  return (
    setup * scale ** model.setupPower + iterations * each * scale ** it.power
  );
}

type Step =
  | { kind: "projection"; method: ProjectionMethod; options: ProjectionOptions }
  | { kind: "clustering"; method: ClusterMethod };

function steps(config: RunConfig): Step[] {
  const projections =
    config.mode === "compare" ? [config.a, config.b] : [config.a];
  return [
    ...(clusters(config.coloring)
      ? [{ kind: "clustering" as const, method: config.coloring }]
      : []),
    ...projections.map((p) => ({ kind: "projection" as const, ...p })),
  ];
}

const modelOf = (step: Step) =>
  step.kind === "projection"
    ? PROJECTION_COSTS[step.method]
    : CLUSTER_COSTS[step.method];

/** Whether any step is slow enough in kind to be worth timing at this size. */
export const needsEstimate = (rows: number, config: RunConfig) =>
  steps(config).some((step) => {
    const model = modelOf(step);
    return model !== null && rows > 1.5 * model.probeRows;
  });

/** `count` rows spread evenly through the table. */
export function sampleRows(
  input: ProjectionInput,
  count: number,
): ProjectionInput {
  const { data, nSamples: n, nFeatures: d } = input;
  if (count >= n) return input;
  const out = new Float64Array(count * d);
  for (let i = 0; i < count; i++) {
    const row = Math.floor((i * n) / count);
    out.set(data.subarray(row * d, (row + 1) * d), i * d);
  }
  return { data: out, nSamples: count, nFeatures: d };
}

/**
 * Time each slow step on a sample and scale to all rows. Each step first runs
 * once untimed: V8 compiles WebAssembly quickly at first and optimizes a
 * function only after it has done some work, so a first call is not
 * representative. A fit that follows in the same worker gets the optimized code
 * too. Steps that are quick in
 * kind, or small here, count as zero. Returns `null` if a probe fails: the real
 * run will report why.
 */
export function estimateRun(
  input: ProjectionInput,
  config: RunConfig,
  backend: DemoBackend,
  clock: () => number = () => performance.now(),
): number | null {
  let total = 0;
  for (const step of steps(config)) {
    const model = modelOf(step);
    if (model === null || input.nSamples <= 1.5 * model.probeRows) continue;
    const sample = sampleRows(input, model.probeRows);
    // Chosen by the first graph fit and then reused.
    let neighbors: number | undefined;
    const fit = (iterations?: number) => {
      if (step.kind === "clustering")
        cluster(step.method, sample, config.clustering, backend);
      else {
        const options = { ...step.options };
        if (iterations !== undefined)
          options[model.iterations!.option] = iterations;
        if (step.method !== "spectral" && step.method !== "isomap") {
          project(step.method, sample, options, backend);
          return;
        }
        // The eigensolver's time depends on how dense the neighbor graph is,
        // so keep the count in proportion to the rows, and raise it only if
        // the sample's graph is disconnected.
        const asked = options.graphNeighbors ?? options.nNeighbors;
        neighbors ??= Math.max(
          Math.min(asked, 15),
          Math.round((asked * sample.nSamples) / input.nSamples),
        );
        for (;;) {
          try {
            options.graphNeighbors = Math.min(neighbors, sample.nSamples - 1);
            project(step.method, sample, options, backend);
            return;
          } catch (e) {
            if (neighbors >= sample.nSamples - 1) throw e;
            neighbors *= 2;
          }
        }
      }
    };
    const time = (iterations?: number) => {
      const start = clock();
      fit(iterations);
      return clock() - start;
    };
    try {
      fit(model.iterations?.probe[1]);
      if (model.iterations && step.kind === "projection") {
        const wanted = step.options[model.iterations.option]!;
        const [low, high] = model.iterations.probe;
        // The per-iteration cost is the slope between two timings. A fit of more
        // iterations that was not slower cannot be a real cost, and would read as
        // free iterations (one way to get a far too low estimate): measure again, and give
        // no estimate (the visitor is asked) if it still is not slower.
        let timings = [time(low), time(high)];
        if (!(timings[1] > timings[0])) timings = [time(low), time(high)];
        if (!(timings[1] > timings[0])) return null;
        total += predict(model, input.nSamples, timings, wanted);
      } else total += predict(model, input.nSamples, [time()]);
    } catch {
      return null;
    }
  }
  return total;
}

/** A deliberately coarse duration: "about 55 s", "about 4 min". */
export function describeDuration(ms: number): string {
  const seconds = ms / 1000;
  if (seconds < 1) return "under a second";
  if (seconds < 10) return `about ${Math.round(seconds)} s`;
  if (seconds < 90) return `about ${5 * Math.round(seconds / 5)} s`;
  if (seconds < 3600) return `about ${Math.round(seconds / 60)} min`;
  return "over an hour";
}

/**
 * The line shown while a fit runs. `excluded` names a step whose time the estimate
 * leaves out (k-means or a Gaussian mixture on many rows, see `unestimated`): the
 * line then says what the number covers and gives no time left, which the part
 * of the fit that is not estimated would make false.
 */
export function describeProgress(
  elapsedMs: number,
  estimateMs: number | null,
  excluded: string | null = null,
): string {
  const elapsed = `${Math.floor(elapsedMs / 1000)} s elapsed`;
  if (estimateMs === null || estimateMs < WORTH_SHOWING_MS) {
    return excluded ? `${elapsed} · the time of ${excluded} is not estimated` : elapsed;
  }
  const left = estimateMs - elapsedMs;
  if (excluded) {
    return left > 0
      ? `${elapsed} · estimated ${describeDuration(estimateMs)} without ${excluded}, which is not estimated`
      : `${elapsed} · taking longer than the ${describeDuration(estimateMs).replace("about ", "")} estimated without ${excluded}`;
  }
  const total = `estimated total ${describeDuration(estimateMs)}`;
  return left > 0
    ? `${elapsed} · ${total}, ${describeDuration(left)} left`
    : `${elapsed} · taking longer than the ${describeDuration(estimateMs).replace("about ", "")} estimated`;
}
