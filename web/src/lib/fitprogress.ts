// Progress of the fit running in the worker: the throttled post, and the
// view the page draws from it (a bar for the current segment and an
// estimated finish). Pure functions of the events and a clock, for tests.
import type { Progress } from "@mmacpherson/raso";

/** The post interval; segment entries and a segment's last step always go. */
export const POST_INTERVAL_MS = 100;

/**
 * Wrap `post` so it sends at most one event per {@link POST_INTERVAL_MS},
 * except that every segment entry (`step === 0`) and every segment's last
 * step (`step === total`) is sent. Positions come from the cumulative
 * `step`, so a dropped event loses nothing.
 */
export function throttled(
  post: (progress: Progress) => void,
  clock: () => number = () => performance.now(),
): (progress: Progress) => void {
  let last = -Infinity;
  return (progress) => {
    const now = clock();
    const always = progress.step === 0 || (progress.total !== null && progress.step === progress.total);
    if (!always && now - last < POST_INTERVAL_MS) return;
    last = now;
    post(progress);
  };
}

/** What the page shows for the fit in progress. */
export interface FitView {
  /** The stage, such as "Fitting projection A…". */
  stage: string;
  /** The current segment's phase, for example "optimization". */
  phase: string;
  step: number;
  total: number | null;
  totalKind: Progress["totalKind"];
  /** step / total, or null for an indeterminate bar. */
  fraction: number | null;
  /** Restart `index + 1` of `of`, when the fit restarts. */
  restart: { index: number; of: number } | null;
  /**
   * Estimated time left, only during a main loop: never from preprocessing,
   * whose units are unequal. When `ceiling` is true it comes from an
   * `at_most` bound (such as `maxIter`), so it is an upper estimate.
   */
  remainingMs: number | null;
  ceiling: boolean;
}

interface Segment {
  progress: Progress;
  startedAt: number;
  lastAt: number;
}

/**
 * Follows the events of one stage after another. A new stage, or a segment
 * number that goes back (a new fit), starts afresh.
 */
export class FitTracker {
  #stage = "";
  #segment: Segment | null = null;
  #restartStart = new Map<number, number>();
  #restartTimes: number[] = [];
  #lastRestart: number | null = null;
  #startStep = 0;

  update(stage: string, progress: Progress, now: number): void {
    const current = this.#segment;
    if (stage !== this.#stage || (current !== null && progress.segment < current.progress.segment)) {
      this.#stage = stage;
      this.#segment = null;
      this.#restartStart.clear();
      this.#restartTimes = [];
      this.#lastRestart = null;
    }
    const restart = progress.restart?.index ?? null;
    if (restart !== null && restart !== this.#lastRestart) {
      if (this.#lastRestart !== null) {
        const began = this.#restartStart.get(this.#lastRestart);
        if (began !== undefined) this.#restartTimes.push(now - began);
      }
      this.#restartStart.set(restart, now);
      this.#lastRestart = restart;
    }
    if (this.#segment === null || progress.segment !== this.#segment.progress.segment) {
      // A throttled post may skip the entry event; the first one seen marks
      // the segment's start, with its step as the starting point.
      this.#segment = { progress, startedAt: now, lastAt: now };
      this.#startStep = progress.step;
    } else {
      this.#segment.progress = progress;
      this.#segment.lastAt = now;
    }
  }

  view(now: number): FitView | null {
    const segment = this.#segment;
    if (segment === null) return null;
    const p = segment.progress;
    const fraction = p.total === null ? null : p.total === 0 ? 1 : Math.min(1, p.step / p.total);
    let remainingMs: number | null = null;
    const done = p.step - this.#startStep;
    if (p.phase === "optimization" && p.total !== null && done > 0) {
      const perStep = (segment.lastAt - segment.startedAt) / done;
      remainingMs = Math.max(0, perStep * (p.total - p.step) - (now - segment.lastAt));
      if (p.restart !== null) {
        const left = p.restart.of - p.restart.index - 1;
        const perRun =
          this.#restartTimes.length > 0
            ? this.#restartTimes.reduce((a, b) => a + b, 0) / this.#restartTimes.length
            : perStep * p.total;
        remainingMs += left * perRun;
      }
    }
    return {
      stage: this.#stage,
      phase: p.phase,
      step: p.step,
      total: p.total,
      totalKind: p.totalKind,
      fraction,
      restart: p.restart,
      remainingMs,
      ceiling: p.totalKind === "at_most",
    };
  }
}

/** "optimization" as "Optimization", "shortest_paths" as "Shortest paths". */
export function phaseLabel(phase: string): string {
  const words = phase.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** The line under the bar: phase, count, restart and the estimated finish. */
export function describeFit(view: FitView, duration: (ms: number) => string): string {
  const parts = [phaseLabel(view.phase)];
  if (view.total !== null) {
    parts.push(`${view.totalKind === "at_most" ? "at most " : ""}${view.step} of ${view.total}`);
  }
  if (view.restart !== null && view.restart.of > 1) {
    parts.push(`run ${view.restart.index + 1} of ${view.restart.of}`);
  }
  if (view.remainingMs !== null) {
    parts.push(
      view.ceiling
        ? `at most ${duration(view.remainingMs)} left`
        : `${duration(view.remainingMs)} left`,
    );
  }
  return parts.join(" · ");
}
