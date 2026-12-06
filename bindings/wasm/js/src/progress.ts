// Progress events and the hooks argument of every fit.
import { RasoError } from "./errors.js";
import { type AdapterOutcome, enterCallback, ensureIdle } from "./lifecycle.js";
import { ownEntries } from "./input.js";

/**
 * A phase name: one of these today. {@link Progress.phase} is typed as a
 * string as well, because a minor release may add phases; treat an unknown
 * one like any other.
 */
export type PhaseName =
  | "neighbors"
  | "affinities"
  | "initialization"
  | "optimization"
  | "eigensolver"
  | "shortest_paths"
  | "tree"
  | "expansion";

/**
 * One progress event, passed to {@link FitHooks.onProgress}.
 *
 * Each entry into a phase opens a numbered segment with a `step === 0`
 * event; each completed unit then raises `step` by one, and `total` is fixed
 * for the segment. A segment with no work sends its entry event only. There
 * is no "finished" event: the fit returning is the end. Which phases an
 * estimator reports, and how fine its units are, may change in a minor
 * release, so draw a bar from a segment's own `step` and `total`.
 *
 * The object is frozen and has all seven keys; absence is `null`. It is
 * cloned unchanged by `postMessage`.
 */
export interface Progress {
  /** The segment: 0, 1, 2, ... one per phase entry. */
  readonly segment: number;
  /** What the fit is doing, as a snake_case name. */
  readonly phase: PhaseName | (string & {});
  /** Units completed in this segment; 0 on entry. */
  readonly step: number;
  /** The segment's extent; `null` exactly when `totalKind` is `"unknown"`. */
  readonly total: number | null;
  /** `"exact"`: the work budget; `"at_most"`: a ceiling such as `maxIter`. */
  readonly totalKind: "exact" | "at_most" | "unknown";
  /** Which run of a restarted fit (k-means, Gaussian mixtures); `index` from 0. */
  readonly restart: { readonly index: number; readonly of: number } | null;
  /** The loop's own objective value, where it has one. */
  readonly objective: number | null;
}

/**
 * The third argument of every `fit`, `fitTransform` and `fitPredict`.
 *
 * `onProgress` is called synchronously at each checkpoint, on the fitting
 * thread. Return `"stop"` to stop, or nothing to continue; any other value,
 * a promise included, fails the fit with `InvalidOption` (an `async`
 * function cannot ask a fit to stop, and rejecting it cannot undo what it
 * started). A stop before the fit has a usable model throws `Interrupted`;
 * after one, the fit returns it with `stoppedEarly` true (t-SNE, UMAP,
 * PaCMAP, k-means, Gaussian mixtures and PPCA). An exception thrown by
 * `onProgress` is rethrown as itself, and the fit leaves nothing behind.
 *
 * Inside `onProgress`, any raso call that enters the WebAssembly module
 * (a fit, `init`, `version`, a model's getters or methods) throws
 * `Reentrant`. `isReady()`, `isPoisoned()` and a model's `disposed` stay
 * usable. `free()` marks the model disposed at once; only its WebAssembly
 * destructor waits until the fit returns.
 *
 * A synchronous fit blocks the event loop, so it takes no `AbortSignal`: an
 * abort could not fire before the fit returned. For a time budget, return
 * `"stop"` from `onProgress` after N ms; to cancel from the page, run the fit
 * in a worker.
 */
export interface FitHooks {
  /** Called at each checkpoint. Return `"stop"` to stop, nothing to continue. */
  onProgress?: (progress: Progress) => "stop" | void;
}

/** The adapter Rust calls: 0 continue, 1 stop, 2 failed (recorded). */
export interface Adapter extends AdapterOutcome {
  readonly call: (progress: Progress) => number;
}

/**
 * Validate `hooks` and build the adapter, or `undefined` when there is no
 * `onProgress` (the fit then takes the plain, unobserved path). The hooks
 * argument follows the options rule: a plain object of own, enumerable data
 * properties; `onProgress` is the only key, so a misspelt key cannot
 * silently disable a stop.
 */
export function adapter(estimator: string, hooks: FitHooks | undefined): Adapter | undefined {
  ensureIdle(estimator);
  if (hooks === undefined || hooks === null) return undefined;
  const proto = typeof hooks === "object" ? Object.getPrototypeOf(hooks) : undefined;
  if (typeof hooks !== "object" || (proto !== Object.prototype && proto !== null)) {
    throw new RasoError("InvalidOption", "hooks must be a plain object", { estimator });
  }
  let onProgress: unknown;
  for (const [key, value] of ownEntries(estimator, "hooks", hooks)) {
    if (key !== "onProgress") {
      throw new RasoError(
        "InvalidOption",
        `unknown hook ${JSON.stringify(key)}; accepted: onProgress`,
        { estimator },
      );
    }
    onProgress = value;
  }
  if (onProgress === undefined) return undefined;
  if (typeof onProgress !== "function") {
    throw new RasoError("InvalidOption", "onProgress must be a function", { estimator });
  }
  return build(estimator, onProgress as (progress: Progress) => unknown);
}

function build(estimator: string, onProgress: (progress: Progress) => unknown): Adapter {
  const state = { failed: false, failure: undefined as unknown };
  const fail = (error: unknown): number => {
    state.failed = true;
    state.failure = error;
    return 2;
  };
  const invalid = (message: string, cause?: unknown) =>
    new RasoError("InvalidOption", message, cause === undefined ? { estimator } : { estimator, cause });
  const call = (progress: Progress): number => {
    if (state.failed) return 2;
    if (progress.restart !== null) Object.freeze(progress.restart);
    Object.freeze(progress);
    const leave = enterCallback();
    try {
      let returned: unknown;
      try {
        returned = onProgress(progress);
      } catch (error) {
        return fail(error);
      }
      if (returned === undefined) return 0;
      if (returned === "stop") return 1;
      if ((typeof returned === "object" && returned !== null) || typeof returned === "function") {
        let then: unknown;
        try {
          then = (returned as { then?: unknown }).then;
        } catch (error) {
          return fail(invalid("onProgress returned an object whose then getter threw", error));
        }
        if (typeof then === "function") {
          return fail(
            invalid(
              'onProgress returned a promise or thenable; it must be synchronous and return "stop" or nothing',
            ),
          );
        }
      }
      return fail(invalid(`onProgress must return "stop" or nothing, got ${describe(returned)}`));
    } finally {
      leave();
    }
  };
  return {
    call,
    get failed() {
      return state.failed;
    },
    get failure() {
      return state.failure;
    },
  };
}

/** A returned value, named without calling user code (no toString). */
function describe(value: unknown): string {
  switch (typeof value) {
    case "string":
      return JSON.stringify(value);
    case "object":
      return value === null ? "null" : "an object";
    case "function":
      return "a function";
    case "symbol":
      return "a symbol";
    default:
      return String(value);
  }
}
