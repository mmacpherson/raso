import { expect, test } from "bun:test";
import {
  columnReport,
  constantColumns,
  dominatingColumn,
  incompleteRows,
  round2,
  suggestRadius,
} from "../src/lib/guidance";
import { DATASETS } from "../src/lib/datasets";
import { makeTable } from "../src/lib/table";

const table = makeTable(
  "sample",
  ["id", "age", "salary", "flag", "note"],
  [
    ["a", 30, 52000, 1, "x"],
    ["b", 41, 61000, 1, "y"],
    ["c", 25, "", 1, "z"],
    ["d", "NaN", 90000, 1, "w"],
    ["e", 55, 120000, 1, "v"],
  ],
);

test("each column is used, or left out with a reason", () => {
  const selected = [1, 2, 3];
  expect(columnReport(table, selected, 0)).toEqual({
    used: ["age", "salary", "flag"],
    left: [
      { name: "id", reason: "used to name the points" },
      { name: "note", reason: "text, not numbers" },
    ],
  });
  expect(columnReport(table, [1, 2], null).left.map((l) => [l.name, l.reason])).toContainEqual(["flag", "unchecked"]);
});

test("rows with a missing or non-finite value are counted, with the columns responsible", () => {
  const r = incompleteRows(table, [1, 2, 3]);
  expect(r.dropped).toBe(2);
  expect(r.total).toBe(5);
  expect(r.columns).toEqual([
    { name: "age", count: 1 },
    { name: "salary", count: 1 },
  ]);
  expect(incompleteRows(table, [3]).dropped).toBe(0);
});

test("a column with a far larger spread is named; equal columns are not", () => {
  const d = dominatingColumn(table, [1, 2, 3]);
  expect(d?.name).toBe("salary");
  expect(d!.times).toBeGreaterThan(100);
  expect(dominatingColumn(table, [1])).toBeNull();
  const blobs = DATASETS[0];
  const t = makeTable(
    "blobs",
    Array.from({ length: blobs.nFeatures }, (_, j) => `f${j}`),
    Array.from({ length: blobs.nSamples }, (_, i) => Array.from(blobs.data.slice(i * blobs.nFeatures, (i + 1) * blobs.nFeatures))),
  );
  expect(dominatingColumn(t, [...Array(blobs.nFeatures).keys()])).toBeNull();
  expect(constantColumns(table, [1, 3])).toEqual(["flag"]);
});

test("the suggested radius lands inside the range that recovers each dataset's groups", () => {
  const radius = (id: string, minSamples: number) => {
    const d = DATASETS.find((x) => x.id === id)!;
    return suggestRadius(d.data, d.nSamples, d.nFeatures, minSamples)!;
  };
  expect(radius("blobs-10d", 5)).toBeGreaterThan(3);
  expect(radius("blobs-10d", 5)).toBeLessThan(6);
  expect(radius("moons", 5)).toBeGreaterThanOrEqual(0.15);
  expect(radius("moons", 5)).toBeLessThan(0.3);
  expect(radius("varying-density", 5)).toBeGreaterThanOrEqual(1);
  expect(radius("varying-density", 5)).toBeLessThan(2.5);
  expect(suggestRadius(new Float64Array([1, 1]), 2, 1, 5)).toBeNull();
  expect(round2(0.15872)).toBe(0.16);
});
