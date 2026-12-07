/**
 * The settings a run actually uses. The page keeps every control's value, hidden
 * ones included (switch from UMAP to PCA and back, and UMAP's settings are still
 * there), but only the controls in view mean anything. Whatever is sent to a fit,
 * validated, or compared with a preset is therefore the effective settings: the
 * active controls' values, with everything else at its default. A value the
 * visitor cannot see can then neither fail a fit nor change what is shown.
 */
import type { ClusterMethod, ClusterOptions } from "./clustering";
import {
  defaultClustering,
  defaultProjection,
  type Coloring,
  type ProjectionConfig,
} from "./playground";
import type { ProjectionMethod, ProjectionOptions } from "./projection";
import type { Selection } from "./table";

/** The projection options each method reads from its controls (kernel PCA's depend on the kernel). */
export function activeProjectionKeys(method: ProjectionMethod, o: ProjectionOptions): (keyof ProjectionOptions)[] {
  switch (method) {
    case "umap":
      return ["nNeighbors", "minDist", "nEpochs", "metric", "seed"];
    case "tsne":
      return ["tsnePerplexity", "tsneIter", "metric", "seed"];
    case "pacmap":
      return ["graphNeighbors", "pacmapIter", "seed"];
    case "isomap":
    case "spectral":
      return ["graphNeighbors"];
    case "kernel_pca":
      return o.kernel === "poly"
        ? ["kernel", "kernelGamma", "kernelDegree"]
        : o.kernel === "cosine"
          ? ["kernel"]
          : ["kernel", "kernelGamma"];
    default:
      return [];
  }
}

export const CLUSTER_KEYS: Record<ClusterMethod, (keyof ClusterOptions)[]> = {
  kmeans: ["nClusters", "nInit", "maxIter", "tol", "seed"],
  gmm: ["nClusters", "covarianceType", "regCovar", "maxIter", "tol", "nInit", "seed"],
  agglomerative: ["nClusters", "linkage", "metric"],
  dbscan: ["eps", "minSamples", "metric"],
  hdbscan: ["minClusterSize", "minSamples", "metric", "selection", "clusterEpsilon", "allowSingle"],
};

export function effectiveProjection(p: ProjectionConfig): ProjectionConfig {
  const options: Record<string, unknown> = { ...defaultProjection() };
  for (const key of activeProjectionKeys(p.method, p.options)) options[key] = p.options[key];
  return { method: p.method, options: options as unknown as ProjectionOptions };
}

/** The clustering options in use: those of the method coloring the points, if any. */
export function effectiveClustering(coloring: Coloring, o: ClusterOptions): ClusterOptions {
  const options: Record<string, unknown> = { ...defaultClustering() };
  if (coloring !== "none" && coloring !== "truth")
    for (const key of CLUSTER_KEYS[coloring]) options[key] = o[key];
  return options as unknown as ClusterOptions;
}

/**
 * The row selection a run uses. The sample size and seed matter only while
 * sampling is on; with it off, the seed is a fixed default, so an emptied Sample
 * seed field cannot fail a fit that does not sample.
 */
export function effectiveSelection(s: {
  features: number[];
  label: number | null;
  standardize: boolean;
  subsample: boolean;
  sampleSize: number;
  sampleSeed: number;
}): Selection {
  return {
    features: s.features,
    label: s.label,
    standardize: s.standardize,
    sample: s.subsample ? s.sampleSize : null,
    seed: s.subsample ? s.sampleSeed : 42,
  };
}
