import Papa from "papaparse";
import { parquetMetadataAsync, parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";

export const LIMITS = {
  bytes: 64 * 1024 * 1024,
  rows: 100_000,
  columns: 256,
  cells: 5_000_000,
  decodedBytes: 256 * 1024 * 1024,
};
export interface Table {
  name: string;
  columns: string[];
  rows: unknown[][];
  numeric: boolean[];
}
export interface Selection {
  features: number[];
  label: number | null;
  standardize: boolean;
  sample: number | null;
  seed: number;
}
export interface Prepared {
  data: Float64Array;
  nSamples: number;
  nFeatures: number;
  labels: string[];
  sourceRows: number[];
  dropped: number;
  complete: number;
  total: number;
  featureNames: string[];
  standardized: boolean;
}
export function checkSize(rows: number, columns: number) {
  if (
    !Number.isSafeInteger(rows) ||
    rows < 0 ||
    rows > LIMITS.rows ||
    columns < 1 ||
    columns > LIMITS.columns ||
    rows * columns > LIMITS.cells
  )
    throw new Error(
      "Table limit: 100,000 rows, 256 columns and 5 million cells. Reduce the file before opening it.",
    );
}
export function numericValue(value: unknown): number | null {
  if (typeof value === "bigint")
    return value <= BigInt(Number.MAX_SAFE_INTEGER) &&
      value >= BigInt(Number.MIN_SAFE_INTEGER)
      ? Number(value)
      : null;
  if (typeof value !== "number" && typeof value !== "string") return null;
  if (
    typeof value === "string" &&
    (!value.trim() ||
      !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value.trim()))
  )
    return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}
export function makeTable(
  name: string,
  columns: string[],
  rows: unknown[][],
): Table {
  checkSize(rows.length, columns.length);
  if (
    columns.some((c) => !c.trim()) ||
    new Set(columns).size !== columns.length
  )
    throw new Error("Use unique, nonempty column headers.");
  if (!rows.length) throw new Error("The table has no data rows.");
  if (rows.some((r) => r.length !== columns.length))
    throw new Error(
      "Every row must have the same number of cells as the header.",
    );
  // A column may contain missing values; text labels are not selected automatically.
  const numeric = columns.map((_, j) => {
    let valid = 0,
      other = 0;
    for (const row of rows) {
      const v = row[j];
      if (numericValue(v) !== null) valid++;
      else if (
        v != null &&
        String(v).trim() &&
        !/^(nan|[+-]?inf(?:inity)?|na|null)$/i.test(String(v).trim())
      )
        other++;
    }
    return valid > 0 && other === 0;
  });
  return { name, columns, rows, numeric };
}
export function parseCsv(text: string, name = "table.csv"): Table {
  let columns: string[] = [],
    rows: string[][] = [];
  let failure: Error | undefined;
  Papa.parse<string[]>(text.replace(/^\uFEFF/, ""), {
    delimiter: ",",
    skipEmptyLines: true,
    step(result, parser) {
      try {
        if (result.errors.length)
          throw new Error(`CSV: ${result.errors[0].message}`);
        if (!columns.length) {
          columns = result.data.map((c) => c.trim());
          checkSize(0, columns.length);
        } else {
          checkSize(rows.length + 1, columns.length);
          if (result.data.length !== columns.length)
            throw new Error(
              `CSV row ${rows.length + 2} has ${result.data.length} cells; expected ${columns.length}.`,
            );
          rows.push(result.data);
        }
      } catch (error) {
        failure = error as Error;
        parser.abort();
      }
    },
  });
  if (failure) throw failure;
  return makeTable(name, columns, rows);
}
export async function parseParquet(
  buffer: ArrayBuffer,
  name = "table.parquet",
): Promise<Table> {
  if (buffer.byteLength > LIMITS.bytes)
    throw new Error("Files must be 64 MiB or smaller.");
  const file = {
    byteLength: buffer.byteLength,
    slice: (start: number, end?: number) => buffer.slice(start, end),
  };
  const metadata = await parquetMetadataAsync(file);
  if (
    metadata.schema.some(
      (s, i) => i > 0 && (s.num_children || s.repetition_type === "REPEATED"),
    )
  )
    throw new Error(
      "Use a flat Parquet table; nested and repeated fields are not supported.",
    );
  const columns = metadata.schema.slice(1).map((s) => s.name);
  checkSize(Number(metadata.num_rows), columns.length);
  const decoded = metadata.row_groups.reduce(
    (sum, g) =>
      sum +
      g.columns.reduce(
        (n, c) => n + Number(c.meta_data?.total_uncompressed_size ?? 0),
        0,
      ),
    0,
  );
  if (decoded > LIMITS.decodedBytes)
    throw new Error("Parquet decoded data exceeds the 256 MiB limit.");
  const records = await parquetReadObjects({ file, metadata, compressors });
  return makeTable(
    name,
    columns,
    records.map((r) => columns.map((c) => r[c])),
  );
}
export async function parseFile(file: File): Promise<Table> {
  if (file.size > LIMITS.bytes)
    throw new Error("Files must be 64 MiB or smaller.");
  if (/\.parquet$/i.test(file.name))
    return parseParquet(await file.arrayBuffer(), file.name);
  if (/\.csv$/i.test(file.name)) return parseCsv(await file.text(), file.name);
  throw new Error("Choose a .csv or .parquet file.");
}
export function sampleIndices(
  n: number,
  count: number | null,
  seed: number,
): number[] {
  if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffffffff)
    throw new Error("Sample seed must be an integer from 0 to 4,294,967,295.");
  if (count !== null && (!Number.isSafeInteger(count) || count < 2))
    throw new Error("Sample size must be an integer of at least 2.");
  const indices = Array.from({ length: n }, (_, i) => i);
  const k = Math.min(count ?? n, n);
  let state = seed >>> 0;
  for (let i = 0; i < k && k < n; i++) {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    const j = i + Math.floor((((t ^ (t >>> 14)) >>> 0) / 4294967296) * (n - i));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }
  return indices.slice(0, k).sort((a, b) => a - b);
}
export function prepare(table: Table, s: Selection): Prepared {
  if (
    !s.features.length ||
    new Set(s.features).size !== s.features.length ||
    s.features.some(
      (j) => !Number.isInteger(j) || j < 0 || j >= table.columns.length,
    )
  )
    throw new Error("Select at least one valid numeric feature column.");
  if (
    s.label !== null &&
    (!Number.isInteger(s.label) ||
      s.label < 0 ||
      s.label >= table.columns.length ||
      s.features.includes(s.label))
  )
    throw new Error(
      "The label / ID column must be separate from the features.",
    );
  const complete: number[] = [];
  for (let i = 0; i < table.rows.length; i++)
    if (s.features.every((j) => numericValue(table.rows[i][j]) !== null))
      complete.push(i);
  const sourceRows = sampleIndices(complete.length, s.sample, s.seed).map(
    (i) => complete[i],
  );
  if (sourceRows.length < 2)
    throw new Error(
      `Only ${sourceRows.length} complete rows remain. Select different features or supply at least two complete rows.`,
    );
  const n = sourceRows.length,
    d = s.features.length,
    data = new Float64Array(n * d);
  sourceRows.forEach((r, i) =>
    s.features.forEach((j, k) => {
      data[i * d + k] = numericValue(table.rows[r][j])!;
    }),
  );
  if (s.standardize)
    for (let j = 0; j < d; j++) {
      let scale = 0,
        min = Infinity,
        max = -Infinity;
      for (let i = 0; i < n; i++) {
        const v = data[i * d + j];
        scale = Math.max(scale, Math.abs(v));
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
      if (min === max) {
        for (let i = 0; i < n; i++) data[i * d + j] = 0;
        continue;
      }
      if (scale === 0) continue;
      let mean = 0;
      for (let i = 0; i < n; i++) mean += data[i * d + j] / scale / n;
      let variance = 0;
      for (let i = 0; i < n; i++)
        variance += (data[i * d + j] / scale - mean) ** 2 / n;
      const sd = Math.sqrt(variance);
      for (let i = 0; i < n; i++)
        data[i * d + j] = sd > 0 ? (data[i * d + j] / scale - mean) / sd : 0;
    }
  return {
    data,
    nSamples: n,
    nFeatures: d,
    sourceRows,
    labels: sourceRows.map((i) =>
      s.label === null
        ? `Row ${i + 1}`
        : String(table.rows[i][s.label] ?? `Row ${i + 1}`).slice(0, 256),
    ),
    dropped: table.rows.length - complete.length,
    complete: complete.length,
    total: table.rows.length,
    featureNames: s.features.map((j) => table.columns[j]),
    standardized: s.standardize,
  };
}
