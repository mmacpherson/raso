/**
 * Every error the package throws is a {@link RasoError}. Its `code` is stable
 * across releases: codes may be added, never renamed.
 *
 * Lifecycle and input codes:
 * - `NotInitialized`: a call before {@link init} resolved.
 * - `InitFailed`: {@link init} failed; `cause` holds the reason. `init()` may be retried.
 * - `Disposed`: a call on a model after `free()`.
 * - `Poisoned`: the WebAssembly instance trapped (a Rust panic). Every later call
 *   throws this; recover with a fresh worker or page. `cause` holds the trap.
 * - `InvalidShape`: data whose length is not `rows * cols`, ragged rows, or bad counts.
 * - `InvalidOption`: an unknown option or hook key, an option of the wrong type
 *   or value, or an `onProgress` that returned something other than `"stop"`
 *   or nothing (a promise included).
 * - `Reentrant`: a raso call from inside a fit's `onProgress` (only `free()`
 *   is allowed there).
 * - `Interrupted`: `onProgress` returned `"stop"` before the fit had a usable
 *   model.
 * - `Unknown`: an error the binding does not classify.
 *
 * Algorithm codes come from the Rust error enums, for example
 * `InvalidComponents`, `NonFiniteInput`, `FeatureMismatch` (with
 * `details: { expected, got }`), `NumericalOverflow`, `NoConvergence`,
 * `DisconnectedGraph`, `TooManyNeighbors`, `PerplexityTooLarge`.
 */
export type RasoErrorCode =
  | "NotInitialized"
  | "InitFailed"
  | "Disposed"
  | "Poisoned"
  | "InvalidShape"
  | "InvalidOption"
  | "Reentrant"
  | "Interrupted"
  | "Unknown"
  | (string & {});

export class RasoError extends Error {
  /** Stable error code; see {@link RasoErrorCode}. */
  readonly code: RasoErrorCode;
  /** The estimator that raised it, such as `"Umap"`, when there is one. */
  readonly estimator?: string;
  /** Structured details, such as `{ expected, got }` for `FeatureMismatch`. */
  readonly details?: Record<string, unknown>;

  constructor(
    code: RasoErrorCode,
    message: string,
    extra: {
      estimator?: string;
      details?: Record<string, unknown>;
      cause?: unknown;
    } = {},
  ) {
    super(
      message,
      extra.cause === undefined ? undefined : { cause: extra.cause },
    );
    this.name = "RasoError";
    this.code = code;
    if (extra.estimator !== undefined) this.estimator = extra.estimator;
    if (extra.details !== undefined) this.details = extra.details;
  }
}

/** The plain object the Rust binding throws. */
interface ThrownByRust {
  code: string;
  estimator: string;
  message: string;
  details?: Record<string, unknown>;
}

export function isThrownByRust(value: unknown): value is ThrownByRust {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as ThrownByRust).code === "string" &&
    typeof (value as ThrownByRust).message === "string"
  );
}

export function fromRust(value: ThrownByRust): RasoError {
  return new RasoError(value.code, value.message, {
    estimator: value.estimator,
    details: value.details,
  });
}
