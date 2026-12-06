// Validation and normalisation of data and options, before anything crosses
// into WebAssembly.
import { RasoError } from "./errors.js";
import { ensureIdle } from "./lifecycle.js";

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

/** A vector option, such as initial GMM weights. */
export type VectorInput = Float64Array | Float32Array | readonly number[];

/** GMM initial precisions: a tag, the values row-major, and the shape for the tag. */
export interface PrecisionsInput {
  type: "full" | "tied" | "diag" | "spherical";
  data: VectorInput;
  shape: readonly number[];
}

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
  // Poisoned, then Reentrant, before the input is read.
  ensureIdle(estimator);
  if (Array.isArray(input)) {
    const rows = count(estimator, "rows", input.length);
    const cols = count(estimator, "cols", rows === 0 ? 0 : (input[0]?.length ?? 0));
    const data = new Float64Array(checkedProduct(estimator, rows, cols));
    // An indexed loop, so a hole in a sparse array is an error, not a zero row.
    for (let r = 0; r < rows; r++) {
      const row: unknown = input[r];
      if (!Array.isArray(row) || row.length !== cols) {
        throw new RasoError("InvalidShape", `row ${r} has ${Array.isArray(row) ? row.length : "no"} values, expected ${cols}`, {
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
    }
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
  | { readonly [value: string]: true };

type Same<A, B> = [A] extends [B] ? ([B] extends [A] ? true : false) : false;

/**
 * The kind that checks a declared option type: a compile-time tie between each
 * options interface and its table, so a key or type that one has and the other
 * lacks fails to build. Enums are tables of their values, checked both ways.
 */
export type KindFor<T> =
  Same<T, Seed> extends true
    ? "seed"
    : [T] extends [boolean]
      ? "boolean"
      : [T] extends [number]
        ? "count" | "number"
        : [T] extends [string]
          ? { readonly [K in T]: true }
          : [T] extends [readonly [number, number, number]]
            ? "phases"
            : Same<T, PrecisionsInput> extends true
              ? "precisions"
              : Same<T, VectorInput> extends true
                ? "vector"
                : Same<T, MatrixInput> extends true
                  ? "matrix"
                  : never;

/** The option table for an options interface: exactly its keys, each with its kind. */
export type SpecFor<O> = { readonly [K in keyof O]-?: KindFor<Exclude<O[K], undefined>> };

/**
 * The options that count: own, enumerable, string-keyed data properties. A
 * symbol key, a non-enumerable property or an accessor is rejected, so no
 * option is ever silently ignored and no user code runs while reading them.
 */
export function ownEntries(estimator: string, where: string, object: object): [string, unknown][] {
  const entries: [string, unknown][] = [];
  for (const key of Reflect.ownKeys(object)) {
    const bad = (why: string) =>
      new RasoError("InvalidOption", `${where}: ${String(key)} ${why}`, { estimator });
    if (typeof key === "symbol") throw bad("is a symbol key; options are named by strings");
    const descriptor = Object.getOwnPropertyDescriptor(object, key)!;
    if (!("value" in descriptor)) throw bad("is an accessor; options must be plain values");
    if (!descriptor.enumerable) throw bad("is not enumerable; options must be plain values");
    entries.push([key, descriptor.value]);
  }
  return entries;
}

/**
 * Check `options` against `spec`: unknown keys, types, counts and enums are
 * rejected here with `InvalidOption`; ranges are checked in Rust. Returns the
 * object sent to Rust (seeds as bigint, matrices as plain arrays).
 */
export function normalize<O extends object>(
  estimator: string,
  options: O | undefined,
  table: NoInfer<SpecFor<O>>,
): Record<string, unknown> | undefined {
  const spec = table as unknown as Record<string, OptionKind>;
  ensureIdle(estimator);
  if (options === undefined || options === null) return undefined;
  const proto = typeof options === "object" ? Object.getPrototypeOf(options) : undefined;
  if (typeof options !== "object" || (proto !== Object.prototype && proto !== null)) {
    // A Map, an array or a class instance would have its entries ignored.
    throw new RasoError("InvalidOption", "options must be a plain object", { estimator });
  }
  const out: Record<string, unknown> = {};
  for (const [key, value] of ownEntries(estimator, "options", options)) {
    // An own-property lookup: "toString" or "constructor" is not an option.
    const kind = Object.hasOwn(spec, key) ? spec[key] : undefined;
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
  if (typeof kind === "object") {
    if (typeof value !== "string" || !Object.hasOwn(kind, value)) {
      throw bad(`one of ${Object.keys(kind).map((k) => JSON.stringify(k)).join(", ")}`);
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
  const bad = (why: string) =>
    new RasoError("InvalidOption", `precisionsInit: ${why}`, { estimator });
  const proto = value !== null && typeof value === "object" ? Object.getPrototypeOf(value) : undefined;
  if (proto !== Object.prototype && proto !== null) throw bad("must be a plain object");
  const p: { type?: unknown; data?: unknown; shape?: unknown } = {};
  for (const [key, field] of ownEntries(estimator, "precisionsInit", value as object)) {
    if (key !== "type" && key !== "data" && key !== "shape") {
      throw bad(`unknown field ${JSON.stringify(key)}; accepted: type, data, shape`);
    }
    p[key] = field;
  }
  const dims =
    typeof p.type === "string" && Object.hasOwn(PRECISION_DIMS, p.type)
      ? PRECISION_DIMS[p.type]
      : undefined;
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
  if (data.some((v) => typeof v !== "number")) throw bad("data must be an array of numbers");
  const length = shape.reduce((a, b) => a * b, 1);
  if (data.length !== length) throw bad(`data has ${data.length} values, shape needs ${length}`);
  return { type: p.type, data, shape };
}
