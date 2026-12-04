// The package's WebAssembly module behind the demo's backend, and the
// embedding-quality measure shared by tests.
import { init } from "@mmacpherson/raso";
import { createBackend } from "../../src/lib/backend";

export async function loadWasm() {
  const binary = Bun.resolveSync("@mmacpherson/raso/raso_bg.wasm", import.meta.dir);
  await init(await Bun.file(binary).arrayBuffer());
  return createBackend();
}

function nearest(x: ArrayLike<number>, n: number, d: number, k: number) {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => {
      let s = 0;
      for (let c = 0; c < d; c++) s += (x[i * d + c] - x[j * d + c]) ** 2;
      return [s, j] as const;
    })
      .filter(([, j]) => j !== i)
      .sort((a, b) => a[0] - b[0])
      .slice(0, k)
      .map(([, j]) => j),
  );
}

/** Mean share of each row's `k` nearest neighbors that stay neighbors in 2D. */
export function preservation(
  input: { data: Float64Array; nSamples: number; nFeatures: number },
  coords: Float64Array,
  k = 10,
) {
  const before = nearest(input.data, input.nSamples, input.nFeatures, k);
  const after = nearest(coords, input.nSamples, 2, k);
  return (
    before.reduce(
      (total, row, i) => total + row.filter((j) => after[i].includes(j)).length,
      0,
    ) /
    (k * input.nSamples)
  );
}
