// Validation and normalisation of data and options, before anything crosses
// into WebAssembly.
import { RasoError } from "./errors.js";

/** A row-major matrix: `data[r * cols + c]` is row `r`, column `c`. */
export interface Matrix {
  data: Float64Array;
  rows: number;
  cols: number;
}

/** An index matrix, such as PaCMAP pairs or agglomerative merges. */
export interface IndexMatrix {
  data: Uint32Array;
  rows: number;
  cols: number;
}

/**
 * Accepted data: a {@link Matrix}, the same shape over a `Float32Array`
 * (widened to float64, a copy), or rectangular nested arrays (a copy).
 * Every input is copied again into WebAssembly memory for the fit.
 */
export type MatrixInput =
  | Matrix
  | { data: Float32Array | Float64Array; rows: number; cols: number }
  | readonly (readonly number[])[];

/** A seed: an integer in `[0, 2**64 - 1]`; numbers must be safe integers. */
export type Seed = number | bigint;

const MAX_U32 = 0xffff_ffff;
const MAX_U64 = (1n << 64n) - 1n;

/** A count option: a safe integer in the wasm32 `usize` range. */
export function count(estimator: string, name: string, value: unknown): number {
  if (
    typeof value !== "number" ||
    !Number.isSafeInteger(value) ||
    value < 0 ||
    value > MAX_U32
  ) {
    throw new RasoError(
      name === "rows" || name === "cols" ? "InvalidShape" : "InvalidOption",
      `${name} must be an integer in [0, ${MAX_U32}], got ${String(value)}`,
      { estimator },
    );
  }
  return value;
}

export function seed(estimator: string, value: unknown): bigint {
  if (typeof value === "number" && Number.isSafeInteger(value) && value >= 0) {
    return BigInt(value);
  }
  if (typeof value === "bigint" && value >= 0n && value <= MAX_U64) return value;
  throw new RasoError(
    "InvalidOption",
    `randomState must be a safe nonnegative integer or a bigint in [0, 2**64 - 1], got ${String(value)}`,
    { estimator },
  );
}

/** Data as a Float64Array matrix with its shape checked. */
export function matrix(estimator: string, input: MatrixInput): Matrix {
  if (Array.isArray(input)) {
    const rows = count(estimator, "rows", input.length);
    const cols = count(estimator, "cols", rows === 0 ? 0 : (input[0]?.length ?? 0));
    const data = new Float64Array(checkedProduct(estimator, rows, cols));
    input.forEach((row: readonly number[], r: number) => {
      if (!Array.isArray(row) || row.length !== cols) {
        throw new RasoError("InvalidShape", `row ${r} has ${row?.length} values, expected ${cols}`, {
          estimator,
        });
      }
      for (let c = 0; c < cols; c++) {
        const value = row[c];
        if (typeof value !== "number") {
          throw new RasoError("InvalidShape", `row ${r}, column ${c} is not a number`, { estimator });
        }
        data[r * cols + c] = value;
      }
    });
    return { data, rows, cols };
  }
  const m = input as { data: unknown; rows: unknown; cols: unknown };
  if (m === null || typeof m !== "object") {
    throw new RasoError("InvalidShape", "data must be a matrix or nested arrays", { estimator });
  }
  const rows = count(estimator, "rows", m.rows);
  const cols = count(estimator, "cols", m.cols);
  const length = checkedProduct(estimator, rows, cols);
  let data: Float64Array;
  if (m.data instanceof Float64Array) data = m.data;
  else if (m.data instanceof Float32Array) data = Float64Array.from(m.data);
  else {
    throw new RasoError("InvalidShape", "matrix data must be a Float64Array or Float32Array", {
      estimator,
    });
  }
  if (data.length !== length) {
    throw new RasoError(
      "InvalidShape",
      `data has ${data.length} values, expected rows * cols = ${rows} * ${cols}`,
      { estimator },
    );
  }
  return { data, rows, cols };
}

function checkedProduct(estimator: string, rows: number, cols: number): number {
  const product = rows * cols;
  if (!Number.isSafeInteger(product) || product > MAX_U32) {
    throw new RasoError("InvalidShape", `rows * cols = ${rows} * ${cols} is too large`, {
      estimator,
    });
  }
  return product;
}

/** How each option is checked and sent to Rust. */
export type OptionKind =
  | "count"
  | "number"
  | "boolean"
  | "seed"
  | "matrix"
  | "vector"
  | "phases"
  | "precisions"
  | readonly string[];

/**
 * Check `options` against `spec`: unknown keys, types, counts and enums are
 * rejected here with `InvalidOption`; ranges are checked in Rust. Returns the
 * object sent to Rust (seeds as bigint, matrices as plain arrays).
 */
export function normalize(
  estimator: string,
  options: object | undefined,
  spec: Record<string, OptionKind>,
): Record<string, unknown> | undefined {
  if (options === undefined || options === null) return undefined;
  const proto = typeof options === "object" ? Object.getPrototypeOf(options) : undefined;
  if (typeof options !== "object" || (proto !== Object.prototype && proto !== null)) {
    // A Map, an array or a class instance would have its entries ignored.
    throw new RasoError("InvalidOption", "options must be a plain object", { estimator });
  }
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(options)) {
    const kind = spec[key];
    if (kind === undefined) {
      throw new RasoError(
        "InvalidOption",
        `unknown option ${JSON.stringify(key)}; accepted: ${Object.keys(spec).join(", ")}`,
        { estimator },
      );
    }
    if (value === undefined) continue;
    out[key] = convert(estimator, key, kind, value);
  }
  return out;
}

function convert(estimator: string, key: string, kind: OptionKind, value: unknown): unknown {
  const bad = (expected: string) =>
    new RasoError("InvalidOption", `${key} must be ${expected}, got ${String(value)}`, {
      estimator,
    });
  if (Array.isArray(kind)) {
    if (typeof value !== "string" || !kind.includes(value)) {
      throw bad(`one of ${kind.map((k) => JSON.stringify(k)).join(", ")}`);
    }
    return value;
  }
  switch (kind) {
    case "count":
      return count(estimator, key, value);
    case "number":
      if (typeof value !== "number") throw bad("a number");
      return value;
    case "boolean":
      if (typeof value !== "boolean") throw bad("a boolean");
      return value;
    case "seed":
      return seed(estimator, value);
    case "matrix": {
      const m = matrix(estimator, value as MatrixInput);
      return { data: Array.from(m.data), rows: m.rows, cols: m.cols };
    }
    case "vector": {
      if (!(value instanceof Float64Array || value instanceof Float32Array || Array.isArray(value))) {
        throw bad("an array of numbers");
      }
      const data = Array.from(value as ArrayLike<number>);
      if (data.some((v) => typeof v !== "number")) throw bad("an array of numbers");
      return data;
    }
    case "phases": {
      if (!Array.isArray(value) || value.length !== 3) throw bad("three iteration counts");
      return value.map((v, i) => count(estimator, `${key}[${i}]`, v));
    }
    case "precisions":
      return precisions(estimator, value);
  }
  throw bad("a valid value");
}

const PRECISION_DIMS: Record<string, number> = { full: 3, tied: 2, diag: 2, spherical: 1 };

/** GMM precisions `{ type, data, shape }`, with each tag's dimensionality checked. */
function precisions(estimator: string, value: unknown): unknown {
  const p = value as { type?: unknown; data?: unknown; shape?: unknown };
  const dims = typeof p?.type === "string" ? PRECISION_DIMS[p.type] : undefined;
  const bad = (why: string) =>
    new RasoError("InvalidOption", `precisionsInit: ${why}`, { estimator });
  if (dims === undefined) throw bad('type must be "full", "tied", "diag" or "spherical"');
  if (!Array.isArray(p.shape) || p.shape.length !== dims) {
    throw bad(`a ${String(p.type)} precision needs a shape of ${dims} dimensions`);
  }
  const shape = p.shape.map((d, i) => count(estimator, `precisionsInit.shape[${i}]`, d));
  if (p.type === "full" && shape[1] !== shape[2]) throw bad("full precisions are [k, d, d]");
  if (p.type === "tied" && shape[0] !== shape[1]) throw bad("tied precision is [d, d]");
  if (!(p.data instanceof Float64Array || p.data instanceof Float32Array || Array.isArray(p.data))) {
    throw bad("data must be an array of numbers");
  }
  const data = Array.from(p.data as ArrayLike<number>);
  const length = shape.reduce((a, b) => a * b, 1);
  if (data.length !== length) throw bad(`data has ${data.length} values, shape needs ${length}`);
  return { type: p.type, data, shape };
}
