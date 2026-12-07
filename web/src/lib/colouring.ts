/** Colours for points: categories (clusters, groups), noise, and a gradient for a position. */
import type { Dataset } from "./datasets";

/** The colours the plot draws with, read from the page's theme (the `--cat-*`, `--noise` and `--grad-*` variables). */
/**
 * The opacity of a plotted point: the plot's own rule, and the one the contrast
 * tests composite colours with. While a point is hovered the others are drawn at
 * `DIMMED_ALPHA`, and the previous result under a running fit at the plot's CSS
 * opacity (`.plots.stale`): those are deliberately fainter, to recede, and are
 * not held to the 3:1 bound; tests give them a floor so they stay visible.
 */
export const MARK_ALPHA = 0.9;
export const DIMMED_ALPHA = 0.4;
export const STALE_OPACITY = 0.6;

export interface Colours {
  categories: string[];
  noise: string;
  /** Five colours, at 0, 0.25, 0.5, 0.75 and 1 along the gradient. */
  gradient: string[];
  background: string;
  highlight: string;
}

/** The dark theme's colours, for code that runs without a page (tests). */
export const DARK_COLOURS: Colours = {
  categories: ["#58a6ff", "#f78166", "#3fb950", "#d2a8ff", "#ffa657", "#39c5cf", "#ff7b72", "#79c0ff", "#e3b341", "#a5d6ff"],
  noise: "#8b98a6",
  gradient: ["#9a86f5", "#5aa9f0", "#38c8c0", "#7ddf82", "#fde95c"],
  background: "#11191b",
  highlight: "#ffffff",
};
export const PALETTE = DARK_COLOURS.categories;
export const NOISE = DARK_COLOURS.noise;

/** The colours of the page's current theme. */
export function readColours(root: Element = document.documentElement): Colours {
  const style = getComputedStyle(root);
  const get = (name: string) => style.getPropertyValue(name).trim();
  return {
    categories: Array.from({ length: 10 }, (_, i) => get(`--cat-${i}`)),
    noise: get("--noise"),
    gradient: Array.from({ length: 5 }, (_, i) => get(`--grad-${i}`)),
    background: get("--plot-bg"),
    highlight: get("--plot-highlight"),
  };
}

/** The colour of a cluster or group number; -1 is noise. */
export const groupColour = (label: number, colours: Colours = DARK_COLOURS) =>
  label >= 0 ? colours.categories[label % colours.categories.length] : colours.noise;

function rgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  const full = h.length === 3 ? [...h].map((c) => c + c).join("") : h;
  return [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16)) as [number, number, number];
}

/** The colour of a position from 0 to 1 (values outside are clamped): the five gradient colours, blended in RGB. */
export function gradientColour(u: number, colours: Colours = DARK_COLOURS): string {
  const stops = colours.gradient.map(rgb);
  const x = Math.min(1, Math.max(0, u)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const [r, g, b] = stops[i].map((c, k) => Math.round(c + f * (stops[i + 1][k] - c)));
  return `rgb(${r}, ${g}, ${b})`;
}

/** CSS for a bar showing the whole gradient, left (0) to right (1), in the theme's colours. */
export const GRADIENT_CSS = `linear-gradient(to right, ${[0, 1, 2, 3, 4]
  .map((i) => `var(--grad-${i}) ${i * 25}%`)
  .join(", ")})`;

/** What a legend shows for a dataset's truth. */
export type Legend =
  | { kind: "groups"; items: { label: string; colour: string }[] }
  | { kind: "position"; low: string; high: string };

export function truthLegend(d: Dataset): Legend {
  if (d.truthKind === "position")
    return { kind: "position", low: d.positionEnds[0], high: d.positionEnds[1] };
  const items = d.groupNames.map((label, i) => ({ label, colour: `var(--cat-${i % 10})` }));
  if (d.truth.some((t) => t < 0)) items.push({ label: "Noise", colour: "var(--noise)" });
  return { kind: "groups", items };
}

/** The colour of each plotted row; `sourceRows[i]` is the dataset row that plotted row i came from. */
export function truthColours(d: Dataset, sourceRows: number[], colours: Colours = DARK_COLOURS): string[] {
  return sourceRows.map((row) =>
    d.truthKind === "position" ? gradientColour(d.truth[row], colours) : groupColour(d.truth[row], colours),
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
