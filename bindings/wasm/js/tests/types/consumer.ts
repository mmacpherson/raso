// Type-level tests, compiled by `bun run check` (tsc). Each line marked with
// an expect-error directive fails the check if it ever compiles.
import {
  type FitHooks,
  GaussianMixture,
  type Model,
  Pacmap,
  Pca,
  type PcaModel,
  type PhaseName,
  type Progress,
  type UmapModel,
} from "../../src/index";
import type { SpecFor } from "../../src/input";

// AGY 1: "any fitted model" is nameable, without a type argument.
declare const pca: PcaModel;
declare const umap: UmapModel;
const models: Model[] = [pca, umap];
for (const m of models) m.free();
// UMAP counts epochs, not iterations.
const _epochs: number = umap.nEpochsRun;
// @ts-expect-error UmapModel has nEpochsRun, not nIter.
umap.nIter;
// @ts-expect-error Model takes no type argument.
type _Generic = Model<unknown>;

// AGY 2: option types are what the runtime accepts, no wider.
const X = [[0, 1], [1, 0]];
GaussianMixture.fit(X, { weightsInit: new Float64Array([0.5, 0.5]) });
GaussianMixture.fit(X, { weightsInit: [0.5, 0.5] as const });
// @ts-expect-error the runtime rejects Int32Array weights.
GaussianMixture.fit(X, { weightsInit: new Int32Array([1, 1]) });
GaussianMixture.fit(X, {
  // @ts-expect-error the runtime rejects Uint8Array precisions.
  precisionsInit: { type: "spherical", data: new Uint8Array([1, 1]), shape: [2] },
});
GaussianMixture.fit(X, { precisionsInit: { type: "spherical", data: [1, 1], shape: [2] as const } });
// AGY nit 3: readonly tuples are accepted.
Pacmap.fit(X, { numIters: [1, 1, 1] as const });
// @ts-expect-error two phases is not three.
Pacmap.fit(X, { numIters: [1, 1] });
Pca.fit(X, { nComponents: 1 });

// The tie between an options interface and its table, both directions.
interface Opts {
  n?: number;
  flag?: boolean;
  mode?: "a" | "b";
}
const ok: SpecFor<Opts> = { n: "count", flag: "boolean", mode: { a: true, b: true } };
// @ts-expect-error a key the interface lacks.
const extra: SpecFor<Opts> = { n: "count", flag: "boolean", mode: { a: true, b: true }, other: "count" };
// @ts-expect-error a key the table lacks.
const missing: SpecFor<Opts> = { n: "count", flag: "boolean" };
// @ts-expect-error an enum value the runtime would reject.
const narrow: SpecFor<Opts> = { n: "count", flag: "boolean", mode: { a: true } };
// @ts-expect-error a kind that does not check the declared type.
const wrong: SpecFor<Opts> = { n: "boolean", flag: "boolean", mode: { a: true, b: true } };
void [ok, extra, missing, narrow, wrong];

// Stage 2D: the hooks argument. Returning "stop" or nothing type-checks.
Pca.fit(X, {}, { onProgress: (p) => (p.step > 3 ? "stop" : undefined) });
Pca.fit(X, undefined, { onProgress: (p: Progress) => void p.totalKind });
// @ts-expect-error an async callback returns a promise, which cannot stop a fit.
Pca.fit(X, {}, { onProgress: async () => {} });
// @ts-expect-error only "stop" stops.
Pca.fit(X, {}, { onProgress: () => "Stop" });
// @ts-expect-error hooks are the third argument, not an option.
Pca.fit(X, { nComponents: 1, onProgress: () => {} });
// @ts-expect-error a misspelt hook.
Pca.fit(X, {}, { onprogress: () => {} });
const hooks: FitHooks = { onProgress: (p) => (p.phase === "tree" ? "stop" : undefined) };
Pca.fitTransform(X, {}, hooks);
const phase: PhaseName | (string & {}) = "optimization";
void phase;
