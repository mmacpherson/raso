/** One line saying what a method's settings are, for the collapsed settings section. */
import type { ClusterMethod, ClusterOptions } from "./clustering";
import type { ProjectionMethod, ProjectionOptions } from "./projection";

const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const distance = (metric: string) => (metric && metric !== "euclidean" ? `, ${metric} distance` : "");

/** "" for a method with no settings. */
export function projectionSummary(method: ProjectionMethod, o: ProjectionOptions): string {
  switch (method) {
    case "umap":
      return `${count(o.nNeighbors, "neighbor")}, spacing ${o.minDist}, ${count(o.nEpochs, "iteration")}, seed ${o.seed}${distance(o.metric)}`;
    case "tsne":
      return `perplexity ${o.tsnePerplexity}, ${count(o.tsneIter ?? 0, "iteration")}, seed ${o.seed}${distance(o.metric)}`;
    case "pacmap":
      return `${count(o.graphNeighbors ?? 0, "neighbor")}, ${count(o.pacmapIter ?? 0, "iteration")}, seed ${o.seed}`;
    case "isomap":
    case "spectral":
      return count(o.graphNeighbors ?? 0, "neighbor");
    case "kernel_pca":
      return o.kernel === "poly"
        ? `polynomial kernel of degree ${o.kernelDegree}, gamma ${o.kernelGamma}`
        : o.kernel === "cosine"
          ? "cosine kernel"
          : `RBF kernel, gamma ${o.kernelGamma}`;
    default:
      return "";
  }
}

export function clusteringSummary(method: ClusterMethod, o: ClusterOptions): string {
  switch (method) {
    case "kmeans":
      return count(o.nClusters, "cluster");
    case "agglomerative":
      return `${count(o.nClusters, "cluster")}, ${o.linkage} linkage${distance(o.metric)}`;
    case "gmm":
      return `${count(o.nClusters, "component")}, ${o.covarianceType} covariance`;
    case "dbscan":
      return `radius ${o.eps}, minimum samples ${o.minSamples}${distance(o.metric)}`;
    case "hdbscan":
      return `minimum cluster size ${o.minClusterSize}, minimum samples ${o.minSamples}${distance(o.metric)}`;
  }
}
