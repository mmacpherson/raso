/**
 * Whether a change runs by itself, or waits for the Run button.
 *
 * A fit that takes about two seconds or less runs at once (after a short pause
 * in typing, see App.svelte). A slower one keeps the previous result, dimmed,
 * beside a Run button that says how long it will take, because a fit started by
 * every edit would waste the visitor's time and battery.
 *
 * Which is which depends on the method and the row count alone (see FAST_ROWS):
 * at or under a method's count a change runs by itself; past it the page asks.
 * The timing probe (estimate.ts) only supplies the time on the button. It never
 * authorises a run: on CI an estimate once came out at least six times too low,
 * for a cause that was not established, and the fit started unasked.
 */
import type { ClusterMethod } from "./clustering";
import { needsEstimate } from "./estimate";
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
  // The button waits for the probe so that it can say how long the fit will take.
  if (needsEstimate(rows, config) && estimateMs === null && estimating) return { action: "wait" };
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
