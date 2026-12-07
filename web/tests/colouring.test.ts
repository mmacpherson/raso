import { expect, test } from "bun:test";
import {
  GRADIENT_CSS,
  NOISE,
  PALETTE,
  gradientColour,
  groupColour,
  truthColours,
  truthLegend,
  truthName,
  truthOptionLabel,
} from "../src/lib/colouring";
import { DATASETS } from "../src/lib/datasets";

const get = (id: string) => DATASETS.find((d) => d.id === id)!;

test("group colours cycle through the palette and noise is its own colour", () => {
  expect(groupColour(0)).toBe(PALETTE[0]);
  expect(groupColour(PALETTE.length + 2)).toBe(PALETTE[2]);
  expect(groupColour(-1)).toBe(NOISE);
  expect(PALETTE).not.toContain(NOISE);
});

test("the gradient runs from dark to light and clamps outside 0 to 1", () => {
  // Relative luminance, so that the order of positions reads as lightness too.
  const lightness = (css: string) => {
    const [r, g, b] = css.match(/\d+/g)!.map((v) => Number(v) / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  expect(gradientColour(-3)).toBe(gradientColour(0));
  expect(gradientColour(7)).toBe(gradientColour(1));
  let last = -1;
  for (let u = 0; u <= 1.0001; u += 0.1) {
    const l = lightness(gradientColour(u));
    expect(l).toBeGreaterThan(last);
    last = l;
  }
  expect(GRADIENT_CSS).toContain("0%");
  expect(GRADIENT_CSS).toContain("100%");
});

test("truth colours follow the plotted rows, including a subsample", () => {
  const moons = get("moons");
  // Plot rows 3, 150 and 219: the first is the upper moon, the other two the lower one.
  expect(truthColours(moons, [3, 150, 219])).toEqual([
    groupColour(0),
    groupColour(1),
    groupColour(1),
  ]);
  const roll = get("swiss-roll");
  const [first, last] = truthColours(roll, [0, roll.nSamples - 1]);
  expect(first).toBe(gradientColour(roll.truth[0]));
  expect(last).toBe(gradientColour(roll.truth[roll.nSamples - 1]));
  expect(first).not.toBe(last);
});

test("each dataset's legend names its groups, with noise last, or the ends of its position", () => {
  expect(truthLegend(get("blobs-10d"))).toEqual({
    kind: "groups",
    items: [1, 2, 3, 4, 5].map((n, i) => ({ label: `Group ${n}`, colour: `var(--cat-${i})` })),
  });
  const density = truthLegend(get("varying-density"));
  expect(density.kind === "groups" && density.items.map((i) => i.label)).toEqual([
    "Tight group",
    "Wide group",
    "Medium group",
    "Noise",
  ]);
  expect(truthLegend(get("swiss-roll"))).toEqual({
    kind: "position",
    low: "inside end of the roll",
    high: "outside end of the roll",
  });
});

test("point captions and option names say what the truth is", () => {
  expect(truthName(get("moons"), 5)).toBe("Upper moon");
  expect(truthName(get("moons"), 200)).toBe("Lower moon");
  const density = get("varying-density");
  expect(truthName(density, density.truth.indexOf(-1))).toBe("Noise");
  expect(truthName(get("swiss-roll"), 0)).toBe("Position 0.00 along the roll");
  expect(truthOptionLabel(get("swiss-roll"))).toBe("Position along the roll");
  expect(truthOptionLabel(get("moons"))).toBe("The dataset's own groups");
});
