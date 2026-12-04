// Module state: initialisation, and the poisoned state after a trap.
import rawInit from "./wasm/raso.js";
import { fromRust, isThrownByRust, RasoError } from "./errors.js";

type State = "uninitialized" | "initializing" | "failed" | "ready" | "poisoned";

let state: State = "uninitialized";
let pending: Promise<void> | null = null;
let failure: unknown;
let trap: unknown;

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
  if (state === "ready") return;
  if (state === "poisoned") throw poisoned();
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

/** Check that the module is usable, before any work crosses into it. */
export function ensureReady(): void {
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
 * (Stage 2D's progress callbacks will rethrow a callback's own exception as
 * itself; no callback reaches this layer yet.)
 */
export function call<T>(estimator: string, run: () => T): T {
  ensureReady();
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
