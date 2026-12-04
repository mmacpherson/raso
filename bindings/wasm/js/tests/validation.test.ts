// Unknown and malformed options are rejected by the TypeScript layer, the one
// place responsible for it (the raw binding reads declared fields only).
import { beforeAll, expect, test } from "bun:test";
import { init, Pca, RasoError, SpectralEmbedding, Umap } from "../src/index";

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
