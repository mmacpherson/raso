// The disposal contract shared by every fitted model.
import { RasoError } from "./errors.js";
import {
  type Handle,
  call,
  deferFree,
  ensureIdle,
  isBusy,
  isPoisoned,
} from "./lifecycle.js";

/** Only this module can construct models. */
export const INTERNAL: unique symbol = Symbol("raso.internal");

// The one route by which an abandoned model's memory is released. The
// generated glue's own finalizers are removed at build time
// (scripts/strip-finalizers.mjs), so nothing but this callback, `free()` and
// guarded calls can enter WebAssembly; the callback checks the poison state
// when it runs, so a model collected after a trap never reaches the
// destructor of the trapped instance.
const finalizers =
  typeof FinalizationRegistry === "undefined"
    ? undefined
    : new FinalizationRegistry<Handle>((handle) => {
        if (isPoisoned()) return;
        // Finalizers run as separate jobs, never inside a synchronous fit;
        // the check keeps that true if a runtime ever differs.
        if (isBusy()) {
          deferFree(handle);
          return;
        }
        try {
          call("finalizer", () => handle.free());
        } catch {
          // A trap here has poisoned the module; nothing is left to report to.
        }
      });

/**
 * A fitted model. It owns WebAssembly memory (for UMAP, Isomap and kernel PCA,
 * the training data and dense matrices), so release it with {@link free}, or
 * `using model = ...` where explicit resource management is available. A model
 * that is never freed is released when it is garbage collected.
 *
 * - `free()` is idempotent; `[Symbol.dispose]()` calls it.
 * - After `free()`, every getter and method throws `RasoError` code `Disposed`,
 *   before any argument is checked. After a trap, everything throws `Poisoned`.
 * - Getters return a fresh copy on each read; cache the value if you read it
 *   in a loop. Copies stay valid after `free()`.
 * - Memory is not returned to the system: WebAssembly memory does not shrink,
 *   but freed space is reused by later fits.
 *
 * `Model` is the type of any fitted model, for example `const models: Model[]`.
 */
export abstract class Model {
  #raw: Handle | null;
  readonly #estimator: string;

  /**
   * Same as {@link free}; present where the runtime defines `Symbol.dispose`.
   * Typing `using` needs TypeScript's `esnext.disposable` lib.
   */
  declare readonly [Symbol.dispose]: () => void;

  /** @internal Models are created by an estimator's `fit`. */
  constructor(token: typeof INTERNAL, estimator: string, raw: Handle) {
    if (token !== INTERNAL) {
      throw new RasoError("Unknown", "models are created by an estimator's fit()", { estimator });
    }
    this.#estimator = estimator;
    this.#raw = raw;
    finalizers?.register(this, raw, this);
  }

  /**
   * Release the model's WebAssembly memory. Safe to call more than once.
   * Called from a fit's progress callback, it marks the model freed at once
   * and releases the memory when that fit returns.
   */
  free(): void {
    const raw = this.#raw;
    if (raw === null) return;
    this.#raw = null;
    finalizers?.unregister(this);
    // After a trap the instance is discarded; running its destructors there
    // could not be trusted to work.
    if (isPoisoned()) return;
    if (isBusy()) {
      deferFree(raw);
      return;
    }
    raw.free();
  }

  /** Whether {@link free} has been called. */
  get disposed(): boolean {
    return this.#raw === null;
  }

  /**
   * @internal Throw `Disposed`, `Poisoned` or `Reentrant` if the model
   * cannot be used now; methods call it before checking their arguments.
   */
  protected live(): void {
    if (this.#raw === null) {
      throw new RasoError("Disposed", "the model was freed", { estimator: this.#estimator });
    }
    ensureIdle(this.#estimator);
  }

  /** @internal Run `run` on the handle, through the trap guard. */
  protected read<R, T>(run: (raw: R) => T): T {
    this.live();
    const raw = this.#raw as unknown as R;
    return call(this.#estimator, () => run(raw));
  }
}

// Installed only where the symbol exists, so the package loads on runtimes
// without explicit resource management.
const dispose = (Symbol as { dispose?: symbol }).dispose;
if (typeof dispose === "symbol") {
  Object.defineProperty(Model.prototype, dispose, {
    value(this: Model) {
      this.free();
    },
    configurable: true,
    writable: true,
  });
}

/** Fit, read a result and free the model, on every path. */
export function oneShot<M extends Model, T>(model: M, read: (model: M) => T): T {
  try {
    return read(model);
  } finally {
    model.free();
  }
}
