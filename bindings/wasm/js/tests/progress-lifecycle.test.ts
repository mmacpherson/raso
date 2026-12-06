// Stage 2D: frees and finalizers during a fit are deferred and drained once,
// on every exit path; a trap drops them without entering WebAssembly. Runs in
// its own process: it records the package's FinalizationRegistry, and the
// last test poisons the module.
import { expect, test } from "bun:test";

type Registration = { held: { free(): void }; token: object | undefined; live: boolean };
const registries: Recorder[] = [];
class Recorder {
  readonly entries: Registration[] = [];
  constructor(readonly callback: (held: unknown) => void) {
    registries.push(this);
  }
  register(_target: object, held: { free(): void }, token?: object) {
    this.entries.push({ held, token, live: true });
  }
  unregister(token: object): boolean {
    let found = false;
    for (const e of this.entries) if (e.live && e.token === token) (e.live = false), (found = true);
    return found;
  }
  collect(entry: Registration) {
    if (entry.live) (entry.live = false), this.callback(entry.held);
  }
}
(globalThis as { FinalizationRegistry: unknown }).FinalizationRegistry = Recorder;

const { init, isPoisoned, Pca, RasoError } = await import("../src/index");
const { deferFree, fitTransaction } = await import("../src/lifecycle");
await init(await Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());
const X = [[0, 1], [1, 0], [2, 2], [3, 1], [4, 5], [5, 3], [1, 4], [2, 5]];

/** Count the destructor calls of the newest registration (the given model's handle). */
function spyLast(): { entry: Registration; count: () => number } {
  const registry = registries[0];
  const entry = registry.entries.at(-1) as Registration;
  let calls = 0;
  const original = entry.held.free.bind(entry.held);
  entry.held.free = () => {
    calls++;
    original();
  };
  return { entry, count: () => calls };
}

test("repeated frees during a callback release the handle once, after the fit", () => {
  const a = Pca.fit(X);
  const spyA = spyLast();
  const b = Pca.fit(X);
  const spyB = spyLast();
  const during: number[] = [];
  const model = Pca.fit(X, {}, {
    onProgress: (p) => {
      if (p.step !== 0) return;
      a.free();
      a.free();
      b.free();
      during.push(spyA.count() + spyB.count());
      expect(a.disposed).toBe(true);
      expect(() => a.components).toThrow(RasoError);
    },
  });
  expect(during.every((n) => n === 0)).toBe(true);
  expect(spyA.count()).toBe(1);
  expect(spyB.count()).toBe(1);
  model.free();
});

test("a callback failure still drains the deferred frees", () => {
  const a = Pca.fit(X);
  const spyA = spyLast();
  const boom = new Error("after freeing");
  let error: unknown;
  try {
    Pca.fit(X, {}, {
      onProgress: () => {
        a.free();
        throw boom;
      },
    });
  } catch (e) {
    error = e;
  }
  expect(error).toBe(boom);
  expect(spyA.count()).toBe(1);
});

test("a finalizer that runs during a fit is deferred like free()", () => {
  Pca.fit(X); // abandoned
  const { entry, count } = spyLast();
  const counts: number[] = [];
  Pca.fit(X, {}, {
    onProgress: (p) => {
      if (p.step !== 0) return;
      registries[0].collect(entry);
      counts.push(count());
    },
  }).free();
  expect(counts[0]).toBe(0);
  expect(count()).toBe(1);
});

test("a failed callback with a returned handle frees that handle and rethrows", () => {
  let freed = 0;
  const handle = { free: () => void freed++ };
  const failure = new Error("recorded by the adapter");
  let error: unknown;
  try {
    fitTransaction("Test", { failed: true, failure }, () => handle);
  } catch (e) {
    error = e;
  }
  expect(error).toBe(failure);
  expect(freed).toBe(1);
  // A Rust error under a recorded failure is discarded for the failure.
  try {
    fitTransaction("Test", { failed: true, failure }, () => {
      throw { code: "Interrupted", estimator: "Test", message: "stopped" };
    });
  } catch (e) {
    error = e;
  }
  expect(error).toBe(failure);
});

// Last: a trap poisons the module for the rest of the process.
test("a trap during a fit drops the queued handles without calling Rust", () => {
  let freed = 0;
  const queued = { free: () => void freed++ };
  let error: unknown;
  try {
    fitTransaction("Test", { failed: true, failure: new Error("user") }, () => {
      deferFree(queued);
      throw new WebAssembly.RuntimeError("unreachable");
    });
  } catch (e) {
    error = e;
  }
  expect(isPoisoned()).toBe(true);
  expect((error as InstanceType<typeof RasoError>).code).toBe("Poisoned");
  expect(freed).toBe(0);
});
