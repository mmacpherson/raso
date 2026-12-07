/**
 * What each built-in dataset opens with: a method that shows its structure, the
 * coloring that makes it visible, and a line saying what to look for. The
 * choices come from scoring every method on every dataset (raso-demo-diagnosis.md).
 */
import type { ClusterOptions } from "./clustering";
import {
  defaultClustering,
  defaultProjection,
  clusters,
  type Coloring,
  type ProjectionConfig,
} from "./playground";
import type { ProjectionMethod, ProjectionOptions } from "./projection";
import type { Mode } from "./playground";
import { effectiveClustering, effectiveProjection } from "./effective";

export interface Preset {
  /** Projection A. */
  a: { method: ProjectionMethod; options?: Partial<ProjectionOptions> };
  /** Projection B in comparison mode: a contrast to A. */
  b: { method: ProjectionMethod; options?: Partial<ProjectionOptions> };
  coloring: Coloring;
  clustering?: Partial<ClusterOptions>;
  /** What the view should show when it is set up this way. */
  expect: string;
}

export const PRESETS: Record<string, Preset> = {
  "blobs-10d": {
    a: { method: "umap" },
    b: { method: "pca" },
    coloring: "truth",
    expect:
      "Five separate islands, one for each group. The groups are far apart in ten dimensions, so UMAP keeps them apart; PCA shows them too, but some touch.",
  },
  "swiss-roll": {
    a: { method: "pacmap" },
    b: { method: "pca" },
    coloring: "truth",
    expect:
      "PaCMAP unrolls the roll into a band whose color changes from dark to light along its length, in order. PCA only looks at the roll end-on, as a spiral. Gaps in the band are sampling: there are only 240 points.",
  },
  moons: {
    a: { method: "pca" },
    b: { method: "umap" },
    coloring: "hdbscan",
    expect:
      "Two interleaved arcs, each in its own color: HDBSCAN follows the shape where k-means cannot. These points already have two coordinates, so PCA just shows the data itself; UMAP is worth comparing only to see it break the arcs into pieces.",
  },
  "varying-density": {
    a: { method: "pca" },
    b: { method: "umap" },
    coloring: "hdbscan",
    clustering: { minSamples: 10 },
    expect:
      "Three groups, one tight and two wider, each in its own color, and the scattered points between them in gray as noise. These points already have two coordinates, so PCA shows the data itself.",
  },
};

/** The settings every other table (an uploaded file) opens with. */
export const GENERIC: Preset = {
  a: { method: "pca" },
  b: { method: "mds" },
  coloring: "none",
  expect: "",
};

export const presetFor = (datasetId: string | null): Preset =>
  (datasetId && PRESETS[datasetId]) || GENERIC;

export function projectionOf(p: Preset["a"]): ProjectionConfig {
  return { method: p.method, options: { ...defaultProjection(), ...p.options } };
}

export const clusteringOf = (p: Preset): ClusterOptions => ({
  ...defaultClustering(),
  ...p.clustering,
});

/** Everything the line about what to look for depends on. */
export interface View {
  mode: Mode;
  a: ProjectionConfig;
  b: ProjectionConfig;
  coloring: Coloring;
  clustering: ClusterOptions;
  /** The rows and columns the fit uses, as the built-in dataset opens. */
  preparation: { standardize: boolean; subsample: boolean; allFeatures: boolean };
}

// A seed redraws a layout without changing what it shows, so it does not count.
const stable = (o: object) =>
  JSON.stringify(Object.entries(o).filter(([k]) => k !== "seed").sort(([x], [y]) => x.localeCompare(y)));
const same = (x: object, y: object) => stable(x) === stable(y);

/**
 * Whether the view is the preset's: the same methods and coloring with the same
 * settings, on the same rows and columns. The line about what to look for is a
 * statement about that view only, so any other settings take it away.
 */
export function matchesPreset(preset: Preset, view: View): boolean {
  if (view.coloring !== preset.coloring) return false;
  const p = view.preparation;
  if (p.standardize || p.subsample || !p.allFeatures) return false;
  // Only the settings in use count: a dormant method's options say nothing about the view.
  const projection = (shown: ProjectionConfig, wanted: Preset["a"]) =>
    shown.method === wanted.method &&
    same(effectiveProjection(shown).options, effectiveProjection(projectionOf(wanted)).options);
  if (!projection(view.a, preset.a)) return false;
  if (view.mode === "compare" && !projection(view.b, preset.b)) return false;
  return (
    !clusters(preset.coloring) ||
    same(
      effectiveClustering(view.coloring, view.clustering),
      effectiveClustering(preset.coloring, clusteringOf(preset)),
    )
  );
}
