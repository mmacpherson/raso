// Progress of the fit running in the worker: the throttled post, and the
// view the page draws from it (a bar for the current segment and an
// estimate of the time left in it). Pure functions of the events and a clock, for tests.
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
   * An estimate, never a bound: the time left in the current segment at its
   * observed rate, counted down since the last event. Only during a main
   * loop (preprocessing units are unequal), and null once the segment's last
   * step is reached. It covers this segment alone: not finalization, later
   * phases, other restarts or other stages. For an `at_most` total it is the
   * time to the iteration cap, which the loop may stop well before; later
   * iterations may also be slower than those seen so far.
   */
  remainingMs: number | null;
  /** Whether `total` is an iteration cap (`at_most`), not an exact count. */
  toCap: boolean;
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
  #startStep = 0;

  update(stage: string, progress: Progress, now: number): void {
    const current = this.#segment;
    if (stage !== this.#stage || (current !== null && progress.segment < current.progress.segment)) {
      this.#stage = stage;
      this.#segment = null;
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
    if (p.phase === "optimization" && p.total !== null && done > 0 && p.step < p.total) {
      const perStep = (segment.lastAt - segment.startedAt) / done;
      remainingMs = Math.max(0, perStep * (p.total - p.step) - (now - segment.lastAt));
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
      toCap: p.totalKind === "at_most",
    };
  }
}

/** "optimization" as "Optimization", "shortest_paths" as "Shortest paths". */
export function phaseLabel(phase: string): string {
  const words = phase.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/**
 * The line under the bar: phase, count, restart and the estimate for this
 * segment. The cap qualifies the total, never the count, and the time is
 * worded as an estimate scoped to this phase (or run), never as a bound.
 */
export function describeFit(view: FitView, duration: (ms: number) => string): string {
  const parts = [phaseLabel(view.phase)];
  if (view.total !== null) {
    parts.push(`${view.step} of ${view.toCap ? "at most " : ""}${view.total}`);
  }
  const restarts = view.restart !== null && view.restart.of > 1;
  if (restarts && view.restart !== null) {
    parts.push(`run ${view.restart.index + 1} of ${view.restart.of}`);
  }
  if (view.remainingMs !== null) {
    const scope = restarts ? "this run" : "this phase";
    parts.push(
      view.toCap
        ? `${duration(view.remainingMs)} left in ${scope} if it runs to the cap`
        : `${duration(view.remainingMs)} left in ${scope}`,
    );
  }
  return parts.join(" · ");
}
