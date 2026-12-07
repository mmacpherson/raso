/** Colours for points: categories (clusters, groups), noise, and a gradient for a position. */
import type { Dataset } from "./datasets";

export const PALETTE = [
  "#58a6ff",
  "#f78166",
  "#3fb950",
  "#d2a8ff",
  "#ffa657",
  "#39c5cf",
  "#ff7b72",
  "#79c0ff",
  "#e3b341",
  "#a5d6ff",
];
export const NOISE = "#697583";

/** The colour of a cluster or group number; -1 is noise. */
export const groupColour = (label: number) =>
  label >= 0 ? PALETTE[label % PALETTE.length] : NOISE;

// A sequential scale from dark to light (viridis' stops), so that order reads as brightness too.
const STOPS: [number, [number, number, number]][] = [
  [0, [68, 1, 84]],
  [0.25, [59, 82, 139]],
  [0.5, [33, 145, 140]],
  [0.75, [94, 201, 98]],
  [1, [253, 231, 37]],
];

/** The colour of a position from 0 to 1 (values outside are clamped). */
export function gradientColour(u: number): string {
  const x = Math.min(1, Math.max(0, u));
  for (let i = 1; i < STOPS.length; i++) {
    const [b, cb] = STOPS[i];
    if (x <= b) {
      const [a, ca] = STOPS[i - 1];
      const f = (x - a) / (b - a);
      const [r, g, bl] = ca.map((c, k) => Math.round(c + f * (cb[k] - c)));
      return `rgb(${r}, ${g}, ${bl})`;
    }
  }
  return gradientColour(1);
}

/** CSS for a bar showing the whole gradient, left (0) to right (1). */
export const GRADIENT_CSS = `linear-gradient(to right, ${STOPS.map(
  ([at, [r, g, b]]) => `rgb(${r}, ${g}, ${b}) ${at * 100}%`,
).join(", ")})`;

/** What a legend shows for a dataset's truth. */
export type Legend =
  | { kind: "groups"; items: { label: string; colour: string }[] }
  | { kind: "position"; low: string; high: string };

export function truthLegend(d: Dataset): Legend {
  if (d.truthKind === "position")
    return { kind: "position", low: d.positionEnds[0], high: d.positionEnds[1] };
  const items = d.groupNames.map((label, i) => ({ label, colour: groupColour(i) }));
  if (d.truth.some((t) => t < 0)) items.push({ label: "Noise", colour: NOISE });
  return { kind: "groups", items };
}

/** The colour of each plotted row; `sourceRows[i]` is the dataset row that plotted row i came from. */
export function truthColours(d: Dataset, sourceRows: number[]): string[] {
  return sourceRows.map((row) =>
    d.truthKind === "position" ? gradientColour(d.truth[row]) : groupColour(d.truth[row]),
  );
}

/** The name of the colouring option for a dataset's truth. */
export const truthOptionLabel = (d: Dataset) =>
  d.truthKind === "position" ? "Position along the roll" : "The dataset's own groups";

/** What a hovered point's truth is called, for the point caption. */
export function truthName(d: Dataset, row: number): string {
  const t = d.truth[row];
  if (d.truthKind === "position") return `Position ${t.toFixed(2)} along the roll`;
  return t < 0 ? "Noise" : d.groupNames[t];
}
