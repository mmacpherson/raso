import type * as Wasm from "../wasm/raso_wasm";
export const CLUSTER_METHODS = [
  { id: "hdbscan", label: "HDBSCAN" },
  { id: "kmeans", label: "k-Means" },
  { id: "dbscan", label: "DBSCAN" },
  { id: "agglomerative", label: "Agglomerative" },
  { id: "gmm", label: "Gaussian mixture" },
] as const;
export type ClusterMethod = (typeof CLUSTER_METHODS)[number]["id"];
export interface ClusterOptions {
  nClusters: number;
  eps: number;
  minSamples: number;
  minClusterSize: number;
  metric: string;
  linkage: string;
  covarianceType: string;
  seed: number;
  nInit?: number;
  maxIter?: number;
  tol?: number;
  regCovar?: number;
  selection?: string;
  clusterEpsilon?: number;
  allowSingle?: boolean;
}
export function cluster(
  method: ClusterMethod,
  input: { data: Float64Array; nSamples: number; nFeatures: number },
  o: ClusterOptions,
  wasm: typeof Wasm,
): { labels: number[]; elapsedMs: number; converged?: boolean } {
  const positiveInteger = (value: number, name: string) => {
    if (!Number.isSafeInteger(value) || value < 1 || value > 0xffffffff)
      throw new Error(`${name} must be a positive 32-bit integer`);
  };
  positiveInteger(input.nSamples, "Sample count");
  positiveInteger(input.nFeatures, "Feature count");
  if (["kmeans", "agglomerative", "gmm"].includes(method))
    positiveInteger(o.nClusters, "Cluster count");
  if (method === "dbscan") positiveInteger(o.minSamples, "Min samples");
  if (method === "hdbscan")
    positiveInteger(o.minClusterSize, "Min cluster size");
  if (!Number.isSafeInteger(o.seed) || o.seed < 0)
    throw new Error("Seed must be a nonnegative safe integer");
  if (method === "kmeans" || method === "gmm") {
    positiveInteger(o.nInit ?? (method === "kmeans" ? 10 : 3), "Restarts");
    positiveInteger(
      o.maxIter ?? (method === "kmeans" ? 300 : 100),
      "Iterations",
    );
  }
  if (
    method === "hdbscan" &&
    (!Number.isInteger(o.minSamples) || o.minSamples < 0)
  )
    throw new Error("Min samples must be a nonnegative integer");
  const start = performance.now();
  const { data, nSamples: n, nFeatures: d } = input;
  let result: { labels: number[]; converged?: boolean };
  switch (method) {
    case "hdbscan":
      result = wasm.hdbscan_fit(
        data,
        n,
        d,
        o.minClusterSize,
        // The library rejects an explicit min_samples of n or more. Like
        // neighbor counts, the control is limited to the available rows.
        Math.min(o.minSamples, n - 1),
        o.metric,
        o.selection ?? "eom",
        o.clusterEpsilon ?? 0,
        o.allowSingle ?? false,
      );
      break;
    case "kmeans":
      result = wasm.kmeans_fit(
        data,
        n,
        d,
        o.nClusters,
        o.nInit ?? 10,
        o.maxIter ?? 300,
        o.tol ?? 1e-4,
        BigInt(o.seed),
      );
      break;
    case "dbscan":
      result = wasm.dbscan_fit(data, n, d, o.eps, o.minSamples, o.metric);
      break;
    case "agglomerative":
      result = wasm.agglomerative_fit(
        data,
        n,
        d,
        o.nClusters,
        o.linkage,
        o.metric,
      );
      break;
    case "gmm":
      result = wasm.gmm_fit(
        data,
        n,
        d,
        o.nClusters,
        o.covarianceType,
        o.regCovar ?? 1e-6,
        o.maxIter ?? 100,
        o.tol ?? 1e-3,
        o.nInit ?? 3,
        BigInt(o.seed),
      );
      break;
    default:
      throw new Error(`Unknown clustering method: ${method}`);
  }
  if (result.labels.length !== n)
    throw new Error("Clustering returned an unexpected number of labels");
  return { ...result, elapsedMs: performance.now() - start };
}
