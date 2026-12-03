/** One high-dimensional input shared by both comparison panels. */
export interface ProjectionInput {
  data: Float64Array;
  nSamples: number;
  nFeatures: number;
}
export type ProjectionMethod =
  | "pca"
  | "ppca"
  | "mds"
  | "umap"
  | "tsne"
  | "svd"
  | "kernel_pca"
  | "spectral"
  | "isomap"
  | "pacmap";
export const METHODS: { id: ProjectionMethod; label: string }[] = [
  { id: "pca", label: "PCA" },
  { id: "ppca", label: "PPCA (EM)" },
  { id: "mds", label: "Classical MDS" },
  { id: "umap", label: "UMAP" },
  { id: "tsne", label: "t-SNE" },
  { id: "svd", label: "Truncated SVD" },
  { id: "kernel_pca", label: "Kernel PCA" },
  { id: "spectral", label: "Spectral embedding" },
  { id: "isomap", label: "Isomap" },
  { id: "pacmap", label: "PaCMAP" },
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
  kernel?: "rbf" | "poly" | "cosine";
  kernelGamma?: number;
  kernelDegree?: number;
  pacmapIter?: number;
  graphNeighbors?: number;
}
export interface ProjectionBackend {
  svd_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    k: number,
  ): Float64Array;
  kernel_pca_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    k: number,
    kernel: string,
    gamma: number,
    degree: number,
    coef0: number,
  ): Float64Array;
  spectral_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    k: number,
    neighbors: number,
  ): Float64Array;
  isomap_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    k: number,
    neighbors: number,
  ): Float64Array;
  pacmap_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    k: number,
    neighbors: number,
    iterations: number,
    seed: bigint,
  ): Float64Array;
  pca_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    k: number,
  ): Float64Array;
  ppca_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    k: number,
    iterations: number,
    tol: number,
    seed: bigint,
  ): Float64Array;
  mds_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    k: number,
  ): Float64Array;
  umap_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    neighbors: number,
    k: number,
    minDist: number,
    metric: string,
    epochs: number,
    seed: bigint,
  ): Float64Array;
  tsne_fit_transform(
    data: Float64Array,
    n: number,
    d: number,
    k: number,
    perplexity: number,
    lr: number,
    nIter: number,
    metric: string,
    seed: bigint,
  ): Float64Array;
}
export interface ProjectionResult {
  coords: Float64Array;
  elapsedMs: number;
  dimensions: number;
  method: ProjectionMethod;
}

export function project(
  method: ProjectionMethod,
  input: ProjectionInput,
  options: ProjectionOptions,
  backend: ProjectionBackend,
  clock = () => performance.now(),
): ProjectionResult {
  const { data, nSamples: n, nFeatures: d } = input;
  if (n < 2 || d < 1 || data.length !== n * d || !data.every(Number.isFinite)) {
    throw new Error(
      "Projection requires a finite rectangular dataset with at least two rows.",
    );
  }
  const k =
    method === "ppca"
      ? Math.min(2, d - 1, n - 1)
      : method === "spectral"
        ? Math.min(2, n - 1)
        : method === "pca" || method === "svd"
          ? Math.min(2, d, n)
          : Math.min(2, n);
  if (k < 1) throw new Error("PPCA needs at least two input features.");
  const integer = (v: number, name: string) => {
    if (!Number.isSafeInteger(v) || v < 1 || v > 0xffffffff)
      throw new Error(`${name} must be a positive integer`);
  };
  if (
    !Number.isSafeInteger(options.seed) ||
    options.seed < 0 ||
    options.seed > 0xffffffff
  )
    throw new Error("Seed must be an integer from 0 to 4,294,967,295.");
  if (method === "ppca") integer(options.ppcaMaxIter, "PPCA iterations");
  if (method === "umap") {
    integer(options.nNeighbors, "Neighbors");
    integer(options.nEpochs, "Iterations");
  }
  if (["isomap", "spectral", "pacmap"].includes(method))
    integer(options.graphNeighbors ?? options.nNeighbors, "Neighbors");
  if (method === "pacmap") integer(options.pacmapIter ?? 450, "Iterations");
  if (method === "tsne") integer(options.tsneIter ?? 250, "Iterations");
  if (method === "kernel_pca" && options.kernel === "poly")
    integer(options.kernelDegree ?? 3, "Degree");
  const start = clock();
  let raw: Float64Array;
  switch (method) {
    case "svd":
      raw = backend.svd_fit_transform(data, n, d, k);
      break;
    case "kernel_pca":
      raw = backend.kernel_pca_fit_transform(
        data,
        n,
        d,
        k,
        options.kernel ?? "rbf",
        options.kernelGamma ?? 1 / d,
        options.kernelDegree ?? 3,
        1,
      );
      break;
    case "spectral":
      raw = backend.spectral_fit_transform(
        data,
        n,
        d,
        k,
        Math.min(options.graphNeighbors ?? options.nNeighbors, n - 1),
      );
      break;
    case "isomap":
      raw = backend.isomap_fit_transform(
        data,
        n,
        d,
        k,
        Math.min(options.graphNeighbors ?? options.nNeighbors, n - 1),
      );
      break;
    case "pacmap":
      raw = backend.pacmap_fit_transform(
        data,
        n,
        d,
        k,
        Math.min(options.graphNeighbors ?? options.nNeighbors, n - 1),
        options.pacmapIter ?? 450,
        BigInt(options.seed),
      );
      break;
    case "pca":
      raw = backend.pca_fit_transform(data, n, d, k);
      break;
    case "ppca":
      raw = backend.ppca_fit_transform(
        data,
        n,
        d,
        k,
        options.ppcaMaxIter,
        options.ppcaTol,
        BigInt(options.seed),
      );
      break;
    case "mds":
      raw = backend.mds_fit_transform(data, n, d, k);
      break;
    case "umap":
      raw = backend.umap_fit_transform(
        data,
        n,
        d,
        Math.min(options.nNeighbors, n - 1),
        k,
        options.minDist,
        options.metric,
        options.nEpochs,
        BigInt(options.seed),
      );
      break;
    case "tsne": {
      const perp = Math.min(
        options.tsnePerplexity ?? Math.max(5, Math.min(30, options.nNeighbors)),
        n - 1,
      );
      raw = backend.tsne_fit_transform(
        data,
        n,
        d,
        k,
        perp,
        200,
        options.tsneIter ?? 250,
        options.metric,
        BigInt(options.seed),
      );
      break;
    }
  }
  const elapsedMs = clock() - start;
  if (raw.length !== n * k || !raw.every(Number.isFinite))
    throw new Error(`${method.toUpperCase()} returned invalid coordinates.`);
  const coords = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    coords[2 * i] = raw[i * k];
    coords[2 * i + 1] = k === 1 ? 0 : raw[i * k + 1];
  }
  return { coords, elapsedMs, dimensions: k, method };
}

export function compareProjections(
  a: ProjectionMethod,
  b: ProjectionMethod,
  input: ProjectionInput,
  options: ProjectionOptions,
  backend: ProjectionBackend,
  clock = () => performance.now(),
) {
  return {
    a: project(a, input, options, backend, clock),
    b: project(b, input, options, backend, clock),
  };
}
