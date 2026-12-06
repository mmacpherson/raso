// F1 (Codex): after a trap nothing may enter WebAssembly, including garbage
// collection. Runs in its own process: it replaces FinalizationRegistry before
// the package loads, to see every registration and deliver callbacks itself.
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
  /** Deliver every pending callback, as the collector would. */
  collectAll() {
    for (const e of this.entries) if (e.live) (e.live = false), this.callback(e.held);
  }
}
(globalThis as { FinalizationRegistry: unknown }).FinalizationRegistry = Recorder;

// RASO_PACKAGE_DIST runs the same checks against a packed and installed
// package's dist/ (scripts/tarball-test.mjs); by default, the sources.
const base = process.env.RASO_PACKAGE_DIST
  ? new URL(`file://${process.env.RASO_PACKAGE_DIST.replace(/\/?$/, "/")}`)
  : new URL("../src/", import.meta.url);
const { init, isPoisoned, Pca, Umap } = (await import(new URL("index.js", base).href)) as typeof import("../src/index");
const { call } = (await import(new URL("lifecycle.js", base).href)) as typeof import("../src/lifecycle");
await init(await Bun.file(new URL("wasm/raso_bg.wasm", base)).arrayBuffer());
test("the package under test is the one asked for", () => {
  expect(new URL("index.js", base).pathname.startsWith(process.env.RASO_PACKAGE_DIST ?? "")).toBe(true);
});
const X = [[0, 1], [1, 0], [2, 2], [3, 1], [4, 5], [5, 3], [1, 4], [2, 5]];

/** Spy on each held handle's destructor; returns how many ran. */
function spy(registry: Recorder): () => number {
  let calls = 0;
  for (const e of registry.entries) {
    const original = e.held.free.bind(e.held);
    e.held.free = () => {
      calls++;
      original();
    };
  }
  return () => calls;
}

test("only the package's own registry exists; the generated glue's were removed", () => {
  Pca.fit(X); // force any lazily created registry
  expect(registries.length).toBe(1);
});

test("an abandoned model is released by its finalizer before a trap, and nothing enters after", () => {
  const registry = registries[0];
  registry.entries.length = 0;
  Pca.fit(X); // abandoned
  const freed = Umap.fit(X, { nNeighbors: 3, nEpochs: 5 });
  freed.free(); // unregisters
  expect(registry.entries.filter((e) => e.live).length).toBe(1);
  const before = spy(registry);
  registry.collectAll();
  expect(before()).toBe(1); // control: the abandoned PCA was released

  registry.entries.length = 0;
  Pca.fit(X); // abandoned, collected only after the trap
  const kept = Umap.fit(X, { nNeighbors: 3, nEpochs: 5 }); // still referenced
  const explicit = Pca.fit(X);
  const after = spy(registry);
  expect(() =>
    call("Test", () => {
      throw new WebAssembly.RuntimeError("unreachable");
    }),
  ).toThrow();
  expect(isPoisoned()).toBe(true);
  explicit.free(); // after the trap: unregisters, runs no destructor
  registry.collectAll(); // the abandoned PCA and the kept UMAP
  expect(after()).toBe(0);
  expect(kept.disposed).toBe(false);
});
