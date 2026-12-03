import { expect, test } from "bun:test";
import { parquetWriteBuffer } from "hyparquet-writer";
import {
  parseCsv,
  parseParquet,
  prepare,
  sampleIndices,
  checkSize,
  numericValue,
} from "../src/lib/table";
const config = {
  features: [1, 2],
  label: 0,
  standardize: false,
  sample: null,
  seed: 42,
};
test("CSV quoting, BOM, labels, missing and nonfinite rows", () => {
  const t = parseCsv(
    '\uFEFFid,x,y\r\n"a, b",1,2\r\nc,2,4\r\nd,,6\r\ne,3,Infinity\r\n',
  );
  expect(t.numeric).toEqual([false, true, true]);
  const p = prepare(t, config);
  expect([...p.data]).toEqual([1, 2, 2, 4]);
  expect(p.labels).toEqual(["a, b", "c"]);
  expect(p.dropped).toBe(2);
  expect(prepare(t, { ...config, features: [1] }).dropped).toBe(1);
});
test("malformed CSV, duplicate/blank headers and empty tables fail", () => {
  for (const csv of [
    "x,x\n1,2",
    "x,\n1,2",
    "x,y\n1,2,3",
    'x,y\n"broken,2',
    "x,y",
  ])
    expect(() => parseCsv(csv)).toThrow();
});
test("finite numeric recognition rejects booleans, unsafe integers, and implicit numeric syntax", () => {
  for (const v of ["", "0xff", true, null, {}, Infinity, 9007199254740993n])
    expect(numericValue(v)).toBeNull();
  expect(numericValue("-2.5e2")).toBe(-250);
  expect(numericValue(12n)).toBe(12);
});
test("standardization uses selected complete sample, preserves constants and input", () => {
  const t = parseCsv("x,y,z\n1,10,7\n2,20,7\n3,30,7");
  const original = structuredClone(t);
  const p = prepare(t, {
    ...config,
    features: [0, 1, 2],
    label: null,
    standardize: true,
  });
  for (const j of [0, 1]) {
    expect([0, 1, 2].reduce((s, i) => s + p.data[i * 3 + j], 0)).toBeCloseTo(0);
    expect(
      [0, 1, 2].reduce((s, i) => s + p.data[i * 3 + j] ** 2 / 3, 0),
    ).toBeCloseTo(1);
  }
  expect([p.data[2], p.data[5], p.data[8]]).toEqual([0, 0, 0]);
  expect(t).toEqual(original);
  expect(
    prepare(parseCsv("x\n1e308\n-1e308"), {
      ...config,
      features: [0],
      label: null,
      standardize: true,
    }).data.every(Number.isFinite),
  ).toBe(true);
});
test("seeded subsample is reproducible, unique, aligned and independent of prefixes", () => {
  const a = sampleIndices(10000, 100, 42);
  expect(a).toEqual(sampleIndices(10000, 100, 42));
  expect(a).not.toEqual(sampleIndices(10000, 100, 43));
  expect(new Set(a).size).toBe(100);
  expect(a.at(-1)!).toBeGreaterThan(9000);
  const t = parseCsv("id,x\nA,1\nB,2\nC,3\nD,4");
  const p = prepare(t, { ...config, features: [1], sample: 2 });
  expect(p.labels).toEqual(p.sourceRows.map((i) => t.rows[i][0] as string));
});
test("selection validation and generous table ceilings", () => {
  checkSize(50000, 20);
  expect(() => checkSize(100001, 2)).toThrow();
  expect(() => checkSize(100000, 51)).toThrow();
  const t = parseCsv("x,y\n1,2\n2,3");
  for (const features of [[], [0, 0], [9]])
    expect(() => prepare(t, { ...config, features, label: null })).toThrow();
  expect(() => prepare(t, { ...config, features: [0], label: 0 })).toThrow();
  expect(() => sampleIndices(10, 1.5, 42)).toThrow();
});
test("real Parquet file parses numeric and string columns", async () => {
  const b = parquetWriteBuffer({
    columnData: [
      { name: "id", data: ["A", "B", "C"] },
      { name: "x", data: [1, 2, 3], type: "DOUBLE" },
      { name: "y", data: [3, 5, 7], type: "DOUBLE" },
    ],
  });
  const t = await parseParquet(b);
  expect(t.columns).toEqual(["id", "x", "y"]);
  expect(t.numeric).toEqual([false, true, true]);
  expect([...prepare(t, config).data]).toEqual([1, 3, 2, 5, 3, 7]);
  await expect(parseParquet(new ArrayBuffer(12))).rejects.toThrow();
});

test("many constant values standardize to exact zero", () => {
  const t = parseCsv(
    "x,y\n" + Array.from({ length: 10000 }, (_, i) => `${i},7`).join("\n"),
  );
  const p = prepare(t, {
    ...config,
    features: [0, 1],
    label: null,
    standardize: true,
  });
  expect(p.data.filter((_, i) => i % 2 === 1).every((v) => v === 0)).toBe(true);
});

test("all-empty CSV records are counted as incomplete rows", () => {
  const t = parseCsv("id,x,y\nA,1,2\n,,\nB,2,3");
  const p = prepare(t, config);
  expect(p.total).toBe(3);
  expect(p.dropped).toBe(1);
});
test("Parquet missing and nonfinite numeric values are removed only for selected features", async () => {
  const b = parquetWriteBuffer({
    codec: "SNAPPY",
    columnData: [
      { name: "id", data: ["a", "b", "c", "d"] },
      { name: "x", data: [1, 2, null, NaN], type: "DOUBLE" },
      { name: "y", data: [2, 3, 4, 5], type: "DOUBLE" },
    ],
  });
  const t = await parseParquet(b);
  expect(t.numeric).toEqual([false, true, true]);
  expect(prepare(t, config).dropped).toBe(2);
  expect(prepare(t, { ...config, features: [2] }).dropped).toBe(0);
});
