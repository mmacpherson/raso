// Module state: initialisation, and the poisoned state after a trap.
import rawInit from "./wasm/raso.js";
import { fromRust, isThrownByRust, RasoError } from "./errors.js";

type State = "uninitialized" | "initializing" | "failed" | "ready" | "poisoned";

let state: State = "uninitialized";
let pending: Promise<void> | null = null;
let failure: unknown;
let trap: unknown;

// A fit in progress, and user code running inside it (a progress callback).
// Both are independent of `state`: a fit can trap, and the module is then
// poisoned while the fit unwinds.
let activeFit = false;
let inCallback = false;

/** A raw handle whose destructor enters WebAssembly. */
export type Handle = { free(): void };

// Handles freed while a fit was running, released once it has returned.
const deferred: Handle[] = [];

/** Where to load the WebAssembly binary from, as accepted by {@link init}. */
export type InitSource =
  | URL
  | string
  | Response
  | BufferSource
  | WebAssembly.Module;

/**
 * Load and instantiate the WebAssembly module. Call it once, and await it,
 * before any estimator. Calling it again after success does nothing; after a
 * failure it retries.
 *
 * Without `source` the binary is fetched from next to the package's JS
 * (`new URL("raso_bg.wasm", import.meta.url)`). Pass a URL or path (for
 * example a bundler's `?url` import of `@mmacpherson/raso/raso_bg.wasm`), a
 * `Response`, the bytes, or a compiled `WebAssembly.Module` to load it some
 * other way: in Node or Bun, read the file and pass the bytes.
 */
export async function init(source?: InitSource): Promise<void> {
  if (state === "poisoned") throw poisoned();
  ensureNotBusy("init");
  if (state === "ready") return;
  if (pending) return pending;
  state = "initializing";
  pending = (async () => {
    try {
      await rawInit(source === undefined ? undefined : { module_or_path: source });
      state = "ready";
    } catch (error) {
      state = "failed";
      failure = error;
      throw new RasoError("InitFailed", "loading the WebAssembly module failed", {
        cause: error,
      });
    } finally {
      pending = null;
    }
  })();
  return pending;
}

/** Whether {@link init} has completed and the module has not trapped. */
export function isReady(): boolean {
  return state === "ready";
}

/** Whether the module has trapped; every call then throws `Poisoned`. */
export function isPoisoned(): boolean {
  return state === "poisoned";
}

function poisoned(): RasoError {
  return new RasoError(
    "Poisoned",
    "the WebAssembly module trapped earlier and cannot be used again; use a fresh worker or reload the page",
    { cause: trap },
  );
}

/** Throw `Poisoned` after a trap; the terminal state wins over every other error. */
export function ensureNotPoisoned(): void {
  if (state === "poisoned") throw poisoned();
}

function reentrant(what: string): RasoError {
  return new RasoError(
    "Reentrant",
    `${what} was called from inside a fit's progress callback; return from the callback first`,
  );
}

/** Throw `Reentrant` while a fit runs (only its progress callback can call in then). */
export function ensureNotBusy(what = "the call"): void {
  if (activeFit || inCallback) throw reentrant(what);
}

/** Throw `Poisoned`, then `Reentrant`: what every entry point checks first. */
export function ensureIdle(what?: string): void {
  ensureNotPoisoned();
  ensureNotBusy(what);
}

/** Whether a fit is running; a model freed now has its handle released later. */
export function isBusy(): boolean {
  return activeFit || inCallback;
}

/** Queue a handle freed during a fit; released when the fit returns. */
export function deferFree(handle: Handle): void {
  deferred.push(handle);
}

/** Mark user code running inside a fit; returns the function that ends it. */
export function enterCallback(): () => void {
  inCallback = true;
  return () => {
    inCallback = false;
  };
}

/** Check that the module is usable, before any work crosses into it. */
export function ensureReady(): void {
  ensureNotPoisoned();
  ensureNotBusy();
  switch (state) {
    case "ready":
      return;
    case "poisoned":
      throw poisoned();
    case "failed":
      throw new RasoError("InitFailed", "init() failed; call it again to retry", {
        cause: failure,
      });
    default:
      throw new RasoError("NotInitialized", "call and await init() before using an estimator");
  }
}

/**
 * Run a call into the binding. A trap poisons the module; an error thrown by
 * Rust becomes a RasoError with its code; anything else becomes a RasoError
 * with code `Unknown` and the original error as `cause`, without poisoning.
 * A fit's own progress callback never throws through here: see
 * {@link fitTransaction}.
 */
export function call<T>(estimator: string, run: () => T): T {
  ensureReady();
  return guard(estimator, run);
}

/** Run `run` with call()'s error classification, without the entry checks. */
function guard<T>(estimator: string, run: () => T): T {
  try {
    return run();
  } catch (error) {
    if (error instanceof WebAssembly.RuntimeError) {
      state = "poisoned";
      trap = error;
      throw poisoned();
    }
    if (isThrownByRust(error)) throw fromRust(error);
    if (error instanceof RasoError) throw error;
    throw new RasoError("Unknown", `${estimator}: ${String(error)}`, {
      estimator,
      cause: error,
    });
  }
}

/** What a fit's progress adapter reports back after the fit. */
export interface AdapterOutcome {
  /** Whether user code failed (threw, or broke the return contract). */
  readonly failed: boolean;
  /** The first failure, rethrown as itself. */
  readonly failure: unknown;
}

/**
 * One fit, as a transaction:
 * 1. Poisoned, then Reentrant, then Ready; then the fit is active.
 * 2. Rust runs, calling the adapter at checkpoints; the adapter marks the
 *    callback-busy state around user code.
 * 3. If the adapter recorded a failure, that failure is the outcome, whatever
 *    Rust returned: a returned handle is freed, a Rust error is discarded, and
 *    the failure is rethrown as itself, outside the trap classification, so a
 *    user's own `WebAssembly.RuntimeError` never poisons the module.
 * 4. A real trap during the fit poisons the module, and wins.
 * 5. Handles freed during the fit are released once it has returned, on every
 *    path; after a trap they are dropped without calling Rust.
 */
export function fitTransaction<R extends Handle>(
  estimator: string,
  outcome: AdapterOutcome | undefined,
  run: () => R,
): R {
  ensureReady();
  activeFit = true;
  try {
    let result: R | undefined;
    let thrown: unknown;
    let threw = false;
    try {
      result = guard(estimator, run);
    } catch (error) {
      threw = true;
      thrown = error;
    }
    if (state === "poisoned") throw threw ? thrown : poisoned();
    if (outcome?.failed) {
      if (!threw && result !== undefined) release(result);
      throw outcome.failure;
    }
    if (threw) throw thrown;
    return result as R;
  } finally {
    activeFit = false;
    drain();
  }
}

/** Free a handle now, through the trap guard; a trap poisons. */
function release(handle: Handle): void {
  try {
    guard("free", () => handle.free());
  } catch {
    // A trap has poisoned the module; there is nothing left to free into.
  }
}

/** Release the handles freed during a fit, once; drop them after a trap. */
function drain(): void {
  while (deferred.length > 0) {
    const handle = deferred.shift() as Handle;
    if (state !== "poisoned") release(handle);
  }
}
