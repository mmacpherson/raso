/**
 * Whether a change runs by itself, or waits for the Run button.
 *
 * A fit that takes about two seconds or less runs at once (after a short pause
 * in typing, see App.svelte). A slower one keeps the previous result, dimmed,
 * beside a Run button that says how long it will take, because a fit started by
 * every edit would waste the visitor's time and battery.
 *
 * How long a fit takes comes from the timing probe (estimate.ts) where the
 * method has a cost model and the table is big enough to probe. Below that, and
 * for methods whose time cannot be predicted from a sample (k-means, mixtures),
 * the rule is a row count per method, measured in this module's WebAssembly
 * build (see FAST_ROWS).
 */
import type { ClusterMethod } from "./clustering";
import { CLUSTER_COSTS, needsEstimate, PROJECTION_COSTS } from "./estimate";
import { clusters, type RunConfig } from "./playground";
import type { ProjectionMethod } from "./projection";

/** A fit expected to take this long or less runs by itself. */
export const AUTO_RUN_MS = 2000;

/** How long to wait after the last change before an automatic run starts. */
export const AUTO_RUN_DELAY_MS = 450;

/**
 * The most rows a method fits in about AUTO_RUN_MS with the demo's defaults,
 * measured in the WebAssembly module on one desktop machine (see the pull
 * request that added this file for the table). `Infinity`: linear in rows and
 * at most a few milliseconds up to 5,000 rows with 3 to 20 columns.
 */
export const FAST_ROWS: Record<ProjectionMethod | ClusterMethod, number> = {
  pca: Infinity,
  svd: Infinity,
  ppca: Infinity,
  mds: 700,
  umap: 1800,
  tsne: 450,
  kernel_pca: 450,
  spectral: 450,
  isomap: 450,
  pacmap: 1500,
  kmeans: 50000,
  gmm: 20000,
  hdbscan: 7000,
  dbscan: 5000,
  agglomerative: 5000,
};

/**
 * An estimate this much below what the row-count rule implies is not believed. A
 * method past its row limit (FAST_ROWS, about AUTO_RUN_MS there) takes about
 * AUTO_RUN_MS * (rows / limit) ^ power, by the cost model's power; a timing probe
 * that says far less measured noise, and a noisy measurement must not be what
 * starts a slow fit by itself. The visitor is asked, with whatever estimate there is.
 */
export const PLAUSIBLE_FRACTION = 1 / 5;

/** The least a believable estimate is, for these rows and methods; 0 within every row limit. */
export function plausibleMs(
  rows: number,
  methods: (ProjectionMethod | ClusterMethod)[],
): number {
  let expected = 0;
  for (const m of methods) {
    if (rows <= FAST_ROWS[m]) continue;
    const model =
      m in PROJECTION_COSTS
        ? PROJECTION_COSTS[m as ProjectionMethod]
        : CLUSTER_COSTS[m as ClusterMethod];
    if (model === null) continue;
    const power = Math.max(model.setupPower, model.iterations?.power ?? 0);
    expected = Math.max(expected, AUTO_RUN_MS * (rows / FAST_ROWS[m]) ** power);
  }
  return expected * PLAUSIBLE_FRACTION;
}

export type Decision =
  /** Run now. */
  | { action: "run" }
  /** The time is being estimated; decide when it is known. */
  | { action: "wait" }
  /** Show the Run button. */
  | { action: "ask" };

export function decide(args: {
  rows: number;
  config: RunConfig;
  /** The probe's estimate for these exact settings, if it has finished. */
  estimateMs: number | null;
  /** Whether a probe is still running or about to. */
  estimating: boolean;
  /** Whether the size advisory needs an explicit go-ahead. */
  advisory: boolean;
}): Decision {
  const { rows, config, estimateMs, estimating, advisory } = args;
  if (advisory) return { action: "ask" };
  const methods: (ProjectionMethod | ClusterMethod)[] = [
    config.a.method,
    ...(config.mode === "compare" ? [config.b.method] : []),
    ...(clusters(config.coloring) ? [config.coloring] : []),
  ];
  if (methods.every((m) => rows <= FAST_ROWS[m])) return { action: "run" };
  if (needsEstimate(rows, config)) {
    if (estimateMs !== null)
      return {
        action:
          estimateMs <= AUTO_RUN_MS && estimateMs >= plausibleMs(rows, methods) ? "run" : "ask",
      };
    return { action: estimating ? "wait" : "ask" };
  }
  return { action: "ask" };
}

/** What became of the last run that was started for some settings. */
export type Ended = "running" | "finished" | "cancelled" | "failed";

/**
 * Whether an automatic run should start now. Never while a file is being read
 * (the run would end the read and fit the old table), never for settings that
 * cannot run, and never twice for the same settings: a run that was cancelled or
 * failed is retried only by the Run button.
 */
export function mayAutoRun(s: {
  problem: string | null;
  action: Decision["action"];
  /** There is no result yet, or the result is for other settings. */
  waiting: boolean;
  parsing: boolean;
  hasFeatures: boolean;
  attemptKey: string | null;
  wanted: string;
  /** A fit is running that still computes what is wanted. */
  compatibleRunning: boolean;
}): boolean {
  return (
    !s.problem &&
    !s.compatibleRunning &&
    s.action === "run" &&
    s.waiting &&
    !s.parsing &&
    s.hasFeatures &&
    s.attemptKey !== s.wanted
  );
}

/** Whether the Run button shows: the fit is slow, or an attempt for these settings ended without a result. */
export function needsRunButton(s: {
  action: Decision["action"];
  waiting: boolean;
  wanted: string;
  attemptKey: string | null;
  attemptEnded: Ended | null;
}): boolean {
  return (
    s.action === "ask" ||
    (s.waiting &&
      s.attemptKey === s.wanted &&
      (s.attemptEnded === "cancelled" || s.attemptEnded === "failed"))
  );
}

/**
 * Whether a fit in progress is for settings that no longer apply, and must be
 * stopped even if nothing new will start (the new settings may be invalid, need
 * the Run button, or already be on the page). Recoloring with a plain color
 * does not change what the fit computes.
 */
export function supersedes(
  job: { projection: string; grouping: string },
  now: { projection: string; grouping: string; clustered: boolean },
): boolean {
  return job.projection !== now.projection || (now.clustered && job.grouping !== now.grouping);
}
