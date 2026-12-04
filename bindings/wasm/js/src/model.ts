// The disposal contract shared by every fitted model.
import { RasoError } from "./errors.js";
import { call, isPoisoned } from "./lifecycle.js";

/** Only this module can construct models. */
export const INTERNAL: unique symbol = Symbol("raso.internal");

interface RawHandle {
  free(): void;
}

/**
 * A fitted model. It owns WebAssembly memory (for UMAP, Isomap and kernel PCA,
 * the training data and dense matrices), so release it with {@link free}, or
 * `using model = ...` where explicit resource management is available.
 *
 * - `free()` is idempotent; `[Symbol.dispose]()` calls it.
 * - After `free()`, every getter and method throws `RasoError` code `Disposed`.
 * - Getters return a fresh copy on each read; cache the value if you read it
 *   in a loop. Copies stay valid after `free()`.
 * - Memory is not returned to the system: WebAssembly memory does not shrink,
 *   but freed space is reused by later fits.
 */
export abstract class Model<R extends RawHandle> {
  #raw: R | null;
  readonly #estimator: string;

  /**
   * Same as {@link free}; present where the runtime defines `Symbol.dispose`.
   * Typing `using` needs TypeScript's `esnext.disposable` lib.
   */
  declare readonly [Symbol.dispose]: () => void;

  /** @internal Models are created by an estimator's `fit`. */
  constructor(token: typeof INTERNAL, estimator: string, raw: R) {
    if (token !== INTERNAL) {
      throw new RasoError("Unknown", "models are created by an estimator's fit()", { estimator });
    }
    this.#estimator = estimator;
    this.#raw = raw;
  }

  /** Release the model's WebAssembly memory. Safe to call more than once. */
  free(): void {
    const raw = this.#raw;
    if (raw === null) return;
    this.#raw = null;
    // After a trap the instance is discarded; running its destructors there
    // could not be trusted to work.
    if (!isPoisoned()) raw.free();
  }

  /** Whether {@link free} has been called. */
  get disposed(): boolean {
    return this.#raw === null;
  }

  /** @internal */
  protected read<T>(run: (raw: R) => T): T {
    const raw = this.#raw;
    if (raw === null) {
      throw new RasoError("Disposed", "the model was freed", { estimator: this.#estimator });
    }
    return call(this.#estimator, () => run(raw));
  }
}

// Installed only where the symbol exists, so the package loads on runtimes
// without explicit resource management.
const dispose = (Symbol as { dispose?: symbol }).dispose;
if (typeof dispose === "symbol") {
  Object.defineProperty(Model.prototype, dispose, {
    value(this: Model<RawHandle>) {
      this.free();
    },
    configurable: true,
    writable: true,
  });
}

/** Fit, read a result and free the model, on every path. */
export function oneShot<M extends Model<RawHandle>, T>(model: M, read: (model: M) => T): T {
  try {
    return read(model);
  } finally {
    model.free();
  }
}
