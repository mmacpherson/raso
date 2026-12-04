// F4 (Codex): converting a result matrix to nested rows reads each value once,
// not the whole buffer per row.
import { expect, test } from "bun:test";
import { rows } from "../src/lib/backend";

test("rows() reads each element once", () => {
  const n = 500;
  const cols = 4;
  const values = Array.from({ length: n * cols }, (_, i) => i);
  let reads = 0;
  const data = new Proxy(values, {
    get(target, key, receiver) {
      if (typeof key === "string" && /^\d+$/.test(key)) reads++;
      return Reflect.get(target, key, receiver);
    },
  });
  const out = rows({ data, rows: n, cols });
  expect(out.length).toBe(n);
  expect(out[n - 1]).toEqual([1996, 1997, 1998, 1999]);
  expect(reads).toBe(n * cols);
});

test("rows() of an empty matrix", () => {
  expect(rows({ data: new Float64Array(0), rows: 0, cols: 3 })).toEqual([]);
  expect(rows({ data: new Float64Array(0), rows: 2, cols: 0 })).toEqual([[], []]);
});
