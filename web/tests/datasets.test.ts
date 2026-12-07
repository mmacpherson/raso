// The built-in datasets' truth: one value per row, and aligned with the rows it describes.
import { expect, test } from "bun:test";
import { DATASETS, makeSwissRoll } from "../src/lib/datasets";

const get = (id: string) => DATASETS.find((d) => d.id === id)!;
const row = (d: (typeof DATASETS)[number], i: number) =>
  Array.from(d.data.slice(i * d.nFeatures, (i + 1) * d.nFeatures));

test("every dataset has one truth value per row and says what the values mean", () => {
  for (const d of DATASETS) {
    expect(d.truth).toHaveLength(d.nSamples);
    expect(d.data).toHaveLength(d.nSamples * d.nFeatures);
    if (d.truthKind === "groups") {
      const groups = new Set(d.truth.filter((t) => t >= 0));
      expect([...groups].sort()).toEqual(d.groupNames.map((_, i) => i));
    } else {
      expect(Math.min(...d.truth)).toBeGreaterThanOrEqual(0);
      expect(Math.max(...d.truth)).toBeLessThanOrEqual(1);
      expect(d.positionEnds[0] && d.positionEnds[1]).toBeTruthy();
    }
  }
});

test("blobs: each row is nearest to the mean of its own group", () => {
  const d = get("blobs-10d");
  const mean = d.groupNames.map((_, g) => {
    const rows = d.truth.flatMap((t, i) => (t === g ? [row(d, i)] : []));
    return rows[0].map((_, c) => rows.reduce((s, r) => s + r[c], 0) / rows.length);
  });
  const dist = (a: number[], b: number[]) => a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0);
  d.truth.forEach((t, i) => {
    const near = mean.map((m) => dist(row(d, i), m));
    expect(near.indexOf(Math.min(...near))).toBe(t);
  });
});

test("moons: group 0 lies on the upper arc and group 1 on the lower one", () => {
  const d = get("moons");
  // Rows come in two blocks; a truth that alternated 0, 1, 0, 1 would fail here.
  expect(d.truth.slice(0, 110).every((t) => t === 0)).toBe(true);
  expect(d.truth.slice(110).every((t) => t === 1)).toBe(true);
  d.truth.forEach((t, i) => {
    const [x, y] = row(d, i);
    const [cx, cy] = t === 0 ? [0, 0] : [1, 0.5];
    expect(Math.abs(Math.hypot(x - cx, y - cy) - 1)).toBeLessThan(0.35);
  });
});

test("varying density: groups sit at their centres and the noise is spread out", () => {
  const d = get("varying-density");
  const centres = [[0, 0], [7, 6], [13, 0]];
  centres.forEach(([cx, cy], g) => {
    const rows = d.truth.flatMap((t, i) => (t === g ? [row(d, i)] : []));
    const mx = rows.reduce((s, r) => s + r[0], 0) / rows.length;
    const my = rows.reduce((s, r) => s + r[1], 0) / rows.length;
    expect(Math.hypot(mx - cx, my - cy)).toBeLessThan(0.6);
  });
  expect(d.truth.filter((t) => t === -1)).toHaveLength(18);
});

test("swiss roll: the position grows with the distance from the roll's axis", () => {
  const d = get("swiss-roll");
  d.truth.forEach((position, i) => {
    const [x, , z] = row(d, i);
    const t = 1.5 * Math.PI * (1 + 2 * position);
    expect(Math.abs(Math.hypot(x, z) - t)).toBeLessThan(2);
  });
});

test("the roll has 1,000 points in the demo and any other count on request", () => {
  expect(get("swiss-roll").nSamples).toBe(1000);
  expect(get("swiss-roll").summary).toContain("1,000 points");
  expect(makeSwissRoll(240).nSamples).toBe(240);
  expect(makeSwissRoll(240).truth).toHaveLength(240);
});
