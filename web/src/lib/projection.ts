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
  { id: "ppca", label: "PPCA" },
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
    earlyExaggeration?: number,
    earlyExaggerationIter?: number,
  ): Float64Array;
}
export interface ProjectionResult {
  coords: Float64Array;
  elapsedMs: number;
  dimensions: number;
  method: ProjectionMethod;
}

/**
 * Length of t-SNE's early-exaggeration phase for a run of `iterations`: the
 * library's 250, shortened so that at least 250 iterations remain to refine the
 * layout, and skipped in runs of 250 or fewer.
 */
export const tsneExaggerationIterations = (iterations: number) =>
  Math.max(0, Math.min(250, iterations - 250));

export const TSNE_ITERATIONS = 1000;

// The WASM export still takes the settings of the EM solver. It selects the
// closed form, which only validates the first two and ignores the seed.
const PPCA_UNUSED = { maxIter: 500, tol: 1e-6, seed: 0n };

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
  if (method === "umap") {
    integer(options.nNeighbors, "Neighbors");
    integer(options.nEpochs, "Iterations");
    if (!(options.minDist >= 0 && options.minDist <= 1))
      throw new Error("Minimum spacing must be between 0 and 1.");
  }
  if (["isomap", "spectral", "pacmap"].includes(method))
    integer(options.graphNeighbors ?? options.nNeighbors, "Neighbors");
  if (method === "pacmap") integer(options.pacmapIter ?? 450, "Iterations");
  if (method === "tsne") integer(options.tsneIter ?? TSNE_ITERATIONS, "Iterations");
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
    case "isomap": {
      const neighbors = Math.min(
        options.graphNeighbors ?? options.nNeighbors,
        n - 1,
      );
      try {
        raw =
          method === "spectral"
            ? backend.spectral_fit_transform(data, n, d, k, neighbors)
            : backend.isomap_fit_transform(data, n, d, k, neighbors);
      } catch (e) {
        if (!String(e).includes("disconnected")) throw e;
        const name = method === "spectral" ? "Spectral embedding" : "Isomap";
        throw new Error(
          `${name} needs one connected neighbor graph, but with Neighbors at ${neighbors} these rows split into groups with no links between them. Raise Neighbors (well-separated groups connect only once it reaches the size of a group; the most available here is ${n - 1}), or choose another method.`,
        );
      }
      break;
    }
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
        PPCA_UNUSED.maxIter,
        PPCA_UNUSED.tol,
        PPCA_UNUSED.seed,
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
        options.tsneIter ?? TSNE_ITERATIONS,
        options.metric,
        BigInt(options.seed),
        undefined,
        tsneExaggerationIterations(options.tsneIter ?? TSNE_ITERATIONS),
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
