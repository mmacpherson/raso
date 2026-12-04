// The lifecycle state machine: before init, and poisoning after a trap. A real
// Rust panic needs a test-only export (stage 2E); here the trap is simulated
// at the same boundary the wrapper guards.
import { expect, test } from "bun:test";
import { init, isPoisoned, isReady, Pca, RasoError } from "../src/index";
import { call } from "../src/lifecycle";

const X = { data: new Float64Array([0, 1, 1, 0, 2, 2, 3, 1]), rows: 4, cols: 2 };

function code(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    expect(error).toBeInstanceOf(RasoError);
    return (error as RasoError).code;
  }
  return "none";
}

test("calls before init throw NotInitialized; after a trap everything throws Poisoned", async () => {
  if (!isReady()) expect(code(() => Pca.fit(X))).toBe("NotInitialized");
  await init(await Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());
  const survivor = Pca.fit(X);

  // A callback's own error is not a trap and does not poison the module.
  expect(() =>
    call("Test", () => {
      throw new TypeError("from user code");
    }),
  ).toThrow(RasoError);
  expect(isPoisoned()).toBe(false);

  expect(
    code(() =>
      call("Test", () => {
        throw new WebAssembly.RuntimeError("unreachable");
      }),
    ),
  ).toBe("Poisoned");
  expect(isPoisoned()).toBe(true);
  expect(code(() => Pca.fit(X))).toBe("Poisoned");
  expect(code(() => survivor.components)).toBe("Poisoned");
  await expect(init()).rejects.toBeInstanceOf(RasoError);
  survivor.free(); // no Rust destructor runs on a poisoned instance
  expect(survivor.disposed).toBe(true);
});
