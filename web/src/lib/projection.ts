/** One high-dimensional input shared by both comparison panels. */
export interface ProjectionInput {
  data: Float64Array;
  nSamples: number;
  nFeatures: number;
}
export type ProjectionMethod = "pca" | "ppca" | "mds" | "umap" | "tsne";
export const METHODS: { id: ProjectionMethod; label: string }[] = [
  { id: "pca", label: "PCA" }, { id: "ppca", label: "PPCA (EM)" },
  { id: "mds", label: "Classical MDS" }, { id: "umap", label: "UMAP" },
  { id: "tsne", label: "t-SNE" },
];
export interface ProjectionOptions {
  nNeighbors: number;
  minDist: number;
  nEpochs: number;
  metric: string;
  seed: number;
  ppcaMaxIter: number;
  ppcaTol: number;
  tsnePerplexity?: number;
  tsneIter?: number;
}
export interface ProjectionBackend {
  pca_fit_transform(data: Float64Array, n: number, d: number, k: number): Float64Array;
  ppca_fit_transform(data: Float64Array, n: number, d: number, k: number, iterations: number, tol: number, seed: bigint): Float64Array;
  mds_fit_transform(data: Float64Array, n: number, d: number, k: number): Float64Array;
  umap_fit_transform(data: Float64Array, n: number, d: number, neighbors: number, k: number, minDist: number, metric: string, epochs: number, seed: bigint): Float64Array;
  tsne_fit_transform(data: Float64Array, n: number, d: number, k: number, perplexity: number, lr: number, nIter: number, metric: string, seed: bigint): Float64Array;
}
export interface ProjectionResult {
  coords: Float64Array;
  elapsedMs: number;
  dimensions: number;
  method: ProjectionMethod;
}

export function project(method: ProjectionMethod, input: ProjectionInput, options: ProjectionOptions, backend: ProjectionBackend, clock = () => performance.now()): ProjectionResult {
  const { data, nSamples: n, nFeatures: d } = input;
  if (n < 2 || d < 1 || data.length !== n * d || !data.every(Number.isFinite)) {
    throw new Error("Projection requires a finite rectangular dataset with at least two rows.");
  }
  const k = method === "ppca" ? Math.min(2, d - 1, n - 1) : Math.min(2, d, n);
  if (k < 1) throw new Error("PPCA needs at least two input features.");
  const start = clock();
  let raw: Float64Array;
  switch (method) {
    case "pca": raw = backend.pca_fit_transform(data, n, d, k); break;
    case "ppca": raw = backend.ppca_fit_transform(data, n, d, k, options.ppcaMaxIter, options.ppcaTol, BigInt(options.seed)); break;
    case "mds": raw = backend.mds_fit_transform(data, n, d, k); break;
    case "umap": raw = backend.umap_fit_transform(data, n, d, Math.min(options.nNeighbors, n - 1), k, options.minDist, options.metric, options.nEpochs, BigInt(options.seed)); break;
    case "tsne": {
      const perp = Math.min(options.tsnePerplexity ?? Math.max(5, Math.min(30, options.nNeighbors)), n - 1);
      raw = backend.tsne_fit_transform(data, n, d, k, perp, 200, options.tsneIter ?? 250, options.metric, BigInt(options.seed));
      break;
    }
  }
  const elapsedMs = clock() - start;
  if (raw.length !== n * k || !raw.every(Number.isFinite)) throw new Error(`${method.toUpperCase()} returned invalid coordinates.`);
  const coords = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    coords[2 * i] = raw[i * k];
    coords[2 * i + 1] = k === 1 ? 0 : raw[i * k + 1];
  }
  return { coords, elapsedMs, dimensions: k, method };
}

export function compareProjections(a: ProjectionMethod, b: ProjectionMethod, input: ProjectionInput, options: ProjectionOptions, backend: ProjectionBackend, clock = () => performance.now()) {
  return { a: project(a, input, options, backend, clock), b: project(b, input, options, backend, clock) };
}
