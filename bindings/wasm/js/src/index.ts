/**
 * raso: pure-Rust dimensionality reduction and clustering, compiled to
 * WebAssembly.
 *
 * ```ts
 * import { init, Umap, Hdbscan } from "@mmacpherson/raso";
 * await init();
 * const x = { data: new Float64Array(rows * cols), rows, cols };
 * const umap = Umap.fit(x, { nNeighbors: 15, randomState: 42 });
 * const coords = umap.embedding;            // { data, rows, cols }
 * const labels = Hdbscan.fitPredict(coords, { minClusterSize: 5 });
 * umap.free();
 * ```
 *
 * Imports do nothing; call and await {@link init} before any estimator. Fits
 * are synchronous and block the calling thread, so run large ones in a Web
 * Worker. Every fit takes an optional third argument, {@link FitHooks}, whose
 * `onProgress` reports {@link Progress} and can return `"stop"`. Every error
 * the binding raises is a {@link RasoError} with a stable `code`; whatever
 * `onProgress` throws is rethrown unchanged.
 *
 * @packageDocumentation
 */
import { version as rawVersion } from "./wasm/raso.js";
import { call } from "./lifecycle.js";

export { init, isReady, isPoisoned, type InitSource } from "./lifecycle.js";
export { RasoError, type RasoErrorCode } from "./errors.js";
export type { FitHooks, PhaseName, Progress } from "./progress.js";
export type { Matrix, IndexMatrix, MatrixInput, PrecisionsInput, Seed, VectorInput } from "./input.js";
export type { Model } from "./model.js";
export {
  Pca,
  PcaModel,
  type PcaOptions,
  TruncatedSvd,
  TruncatedSvdModel,
  type TruncatedSvdOptions,
  KernelPca,
  KernelPcaModel,
  type KernelPcaOptions,
  Ppca,
  PpcaModel,
  type PpcaOptions,
  Mds,
  MdsModel,
  type MdsOptions,
  SpectralEmbedding,
  SpectralEmbeddingModel,
  type AffinityOptions,
  Isomap,
  IsomapModel,
  type GraphOptions,
  Pacmap,
  PacmapModel,
  type PacmapOptions,
  Tsne,
  TsneModel,
  type TsneOptions,
  Umap,
  UmapModel,
  type UmapOptions,
  type Metric,
} from "./projection.js";
export {
  Hdbscan,
  HdbscanModel,
  type HdbscanOptions,
  KMeans,
  KMeansModel,
  type KMeansOptions,
  Dbscan,
  DbscanModel,
  type DbscanOptions,
  Agglomerative,
  AgglomerativeModel,
  type AgglomerativeOptions,
  GaussianMixture,
  GaussianMixtureModel,
  type GaussianMixtureOptions,
  type Tagged,
} from "./cluster.js";

/** The raso version this package was built from. Needs {@link init}. */
export function version(): string {
  return call("raso", () => rawVersion());
}
