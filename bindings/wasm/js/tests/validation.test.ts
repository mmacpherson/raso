// Unknown and malformed options are rejected by the TypeScript layer, the one
// place responsible for it (the raw binding reads declared fields only).
import { beforeAll, expect, test } from "bun:test";
import { GaussianMixture, init, KernelPca, KMeans, Pca, RasoError, SpectralEmbedding, Umap } from "../src/index";

beforeAll(async () => {
  await init(await Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());
});

const X = { data: new Float64Array([0, 1, 1, 0, 2, 2, 3, 1, 4, 5, 5, 3]), rows: 6, cols: 2 };

function code(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    expect(error).toBeInstanceOf(RasoError);
    return (error as RasoError).code;
  }
  return "none";
}

test("options must be a plain object, so no option is silently ignored", () => {
  expect(code(() => Pca.fit(X, new Map([["nComponents", 1]]) as never))).toBe("InvalidOption");
  expect(code(() => Pca.fit(X, [1] as never))).toBe("InvalidOption");
  class Opts {
    nComponents = 1;
  }
  expect(code(() => Pca.fit(X, new Opts()))).toBe("InvalidOption");
  expect(code(() => Pca.fit(X, Object.assign(Object.create(null), { nComponents: 1 })))).toBe("none");
  expect(code(() => Umap.fit(X, { nNeighbors: 2, notAnOption: 1 } as never))).toBe("InvalidOption");
});

test("nested-array entries must be numbers", () => {
  expect(code(() => Pca.fit([[0, 1], [1, "0" as never], [2, 2]]))).toBe("InvalidShape");
});

test("fitAffinity rejects nNeighbors, which does not apply to a given graph", () => {
  const a = { data: new Float64Array([0, 1, 0, 1, 0, 1, 0, 1, 0]), rows: 3, cols: 3 };
  expect(code(() => SpectralEmbedding.fitAffinity(a, { nComponents: 1, nNeighbors: 2 } as never))).toBe(
    "InvalidOption",
  );
  expect(code(() => SpectralEmbedding.fitAffinity(a, { nComponents: 1 }).free())).toBe("none");
});

test("F2: a hole in the outer array is an error, not a zero row", () => {
  // biome-ignore lint: a sparse array on purpose
  const sparse = [[0, 1], , [2, 2], [3, 1]] as number[][];
  expect(code(() => Pca.fit(sparse))).toBe("InvalidShape");
  const hole = [[0, 1], [1, 0], [2, 2]] as number[][];
  delete (hole as unknown as Record<number, unknown>)[1];
  expect(code(() => Pca.fit(hole))).toBe("InvalidShape");
  // the same route for a nested-array option
  expect(code(() => KMeans.fit(X, { nClusters: 2, initCenters: [, [1, 1]] as number[][] }))).toBe("InvalidShape");
});

test("F3: options other than own enumerable string-keyed data properties are rejected", () => {
  const hidden = Object.defineProperty({}, "nComponents", { value: 1 });
  expect(code(() => Pca.fit(X, hidden))).toBe("InvalidOption");
  const accessor = Object.defineProperty({}, "nComponents", { get: () => 1, enumerable: true });
  expect(code(() => Pca.fit(X, accessor))).toBe("InvalidOption");
  expect(code(() => Pca.fit(X, { [Symbol("nComponents")]: 1 } as never))).toBe("InvalidOption");
  for (const key of ["toString", "constructor", "hasOwnProperty", "__proto__"]) {
    const o = Object.create(null);
    o[key] = undefined;
    expect(`${key}: ${code(() => Pca.fit(X, o))}`).toBe(`${key}: InvalidOption`);
  }
  // enum values are own-property lookups too
  expect(code(() => KernelPca.fit(X, { kernel: "toString" as never }))).toBe("InvalidOption");
  // nested option objects follow the same rule
  const p = { type: "spherical", data: [1, 1], shape: [2] };
  expect(code(() => GaussianMixture.fit(X, { nComponents: 2, precisionsInit: { ...p, extra: 1 } as never }))).toBe(
    "InvalidOption",
  );
  expect(
    code(() =>
      GaussianMixture.fit(X, {
        nComponents: 2,
        precisionsInit: Object.defineProperty({ type: "spherical", data: [1, 1] }, "shape", { value: [2] }) as never,
      }),
    ),
  ).toBe("InvalidOption");
  expect(code(() => GaussianMixture.fit(X, { nComponents: 2, precisionsInit: { ...p, data: [1, "1"] } as never }))).toBe(
    "InvalidOption",
  );
  expect(code(() => GaussianMixture.fit(X, { nComponents: 2, covarianceType: "spherical", precisionsInit: p as never }).free())).toBe("none");
});
