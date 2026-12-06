// Stage 2D: progress hooks, the strict return contract, stops, reentrancy
// and the fit transaction's provenance rule. Values and orderings, not shapes.
import { beforeAll, expect, test } from "bun:test";
import {
  init,
  isPoisoned,
  KMeans,
  Pacmap,
  Pca,
  type Progress,
  RasoError,
  Tsne,
  Umap,
  version,
} from "../src/index";
import * as raso from "../src/index";

beforeAll(async () => {
  await init(await Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());
});

// Three blobs, 20 points each, in 3-D (a deterministic LCG, no Math.random).
function blobs(): number[][] {
  let state = 7n;
  const next = () => {
    state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
    return Number(state >> 11n) / 2 ** 53;
  };
  const rows: number[][] = [];
  for (let i = 0; i < 60; i++) {
    const c = (i % 3) * 4;
    rows.push([c + next() - 0.5, c + next() - 0.5, c + next() - 0.5]);
  }
  return rows;
}
const X = blobs();
// Uniform points: k-means with k = 8 needs many Lloyd iterations at tol = 0.
const U: number[][] = (() => {
  let state = 11n;
  const next = () => {
    state = (state * 6364136223846793005n + 1442695040888963407n) & ((1n << 64n) - 1n);
    return Number(state >> 11n) / 2 ** 53;
  };
  return Array.from({ length: 300 }, () => [next(), next()]);
})();

function record(): { log: Progress[]; onProgress: (p: Progress) => void } {
  const log: Progress[] = [];
  return { log, onProgress: (p) => void log.push(p) };
}

function caught(run: () => unknown): unknown {
  try {
    run();
  } catch (error) {
    return error;
  }
  throw new Error("expected a throw");
}

function code(run: () => unknown): string {
  const error = caught(run);
  expect(error).toBeInstanceOf(RasoError);
  return (error as RasoError).code;
}

// --------------------------------------------------------------------- events

test("events have all seven keys, are frozen and follow the segment contract", () => {
  const { log, onProgress } = record();
  const model = KMeans.fit(X, { nClusters: 3, nInit: 2, randomState: 0n }, { onProgress });
  expect(Object.keys(log[0]).sort()).toEqual(
    ["objective", "phase", "restart", "segment", "step", "total", "totalKind"].sort(),
  );
  expect(log[0]).toEqual({
    segment: 0,
    phase: "initialization",
    step: 0,
    total: 1,
    totalKind: "exact",
    restart: { index: 0, of: 2 },
    objective: null,
  });
  expect(log[2]).toEqual({
    segment: 1,
    phase: "optimization",
    step: 0,
    total: 300,
    totalKind: "at_most",
    restart: { index: 0, of: 2 },
    objective: null,
  });
  expect(Object.isFrozen(log[0])).toBe(true);
  expect(Object.isFrozen(log[0].restart)).toBe(true);
  expect(log.filter((p) => p.step === 0).map((p) => p.segment)).toEqual([0, 1, 2, 3]);
  expect(new Set(log.map((p) => p.restart?.index))).toEqual(new Set([0, 1]));
  for (let i = 1; i < log.length; i++) {
    if (log[i].step !== 0) {
      expect(log[i].segment).toBe(log[i - 1].segment);
      expect(log[i].step).toBe(log[i - 1].step + 1);
      expect(log[i].total).toBe(log[i - 1].total);
    }
  }
  // Absence is null, so a structured clone or JSON keeps every key.
  expect(structuredClone(log)).toEqual(log);
  expect(JSON.parse(JSON.stringify(log))).toEqual(log);
  expect(model.stoppedEarly).toBe(false);
  model.free();
});

test("an observed fit is bit-identical to a plain one, and logs repeat", () => {
  const options = { nNeighbors: 5, nEpochs: 30, randomState: 0n };
  const plain = Umap.fit(X, options);
  const first = record();
  const watched = Umap.fit(X, options, { onProgress: first.onProgress });
  const second = record();
  Umap.fit(X, options, { onProgress: second.onProgress }).free();
  expect(Array.from(watched.embedding.data)).toEqual(Array.from(plain.embedding.data));
  expect(second.log).toEqual(first.log);
  expect(first.log.at(-1)).toMatchObject({ phase: "optimization", step: 30, total: 30 });
  plain.free();
  watched.free();
});

// ---------------------------------------------------------------------- stops

test("a stop at step 3 gives three iterations, equal to maxIter 3", () => {
  const log: Progress[] = [];
  const options = { nClusters: 8, nInit: 1, tol: 0, randomState: 0n };
  const stopped = KMeans.fit(U, { ...options, maxIter: 50 }, {
    onProgress: (p) => {
      log.push(p);
      return p.phase === "optimization" && p.step === 3 ? "stop" : undefined;
    },
  });
  expect(stopped.nIter).toBe(3);
  expect(stopped.stoppedEarly).toBe(true);
  expect(log.at(-1)).toMatchObject({ phase: "optimization", step: 3 });
  const short = KMeans.fit(U, { ...options, maxIter: 3 });
  expect(Array.from(stopped.clusterCenters.data)).toEqual(Array.from(short.clusterCenters.data));
  expect(short.stoppedEarly).toBe(false);
  stopped.free();
  short.free();
});

test("t-SNE stopped at iteration 7 reports nIter 7", () => {
  const model = Tsne.fit(X, { perplexity: 5, nIter: 40, randomState: 0n }, {
    onProgress: (p) => (p.phase === "optimization" && p.step === 7 ? "stop" : undefined),
  });
  expect(model.nIter).toBe(7);
  expect(model.stoppedEarly).toBe(true);
  model.free();
});

test("UMAP reports the epochs it ran in nEpochsRun", () => {
  const options = { nNeighbors: 5, nEpochs: 12, randomState: 0n };
  const full = Umap.fit(X, options);
  expect([full.nEpochsRun, full.stoppedEarly]).toEqual([12, false]);
  const stopped = Umap.fit(X, options, {
    onProgress: (p) => (p.phase === "optimization" && p.step === 4 ? "stop" : undefined),
  });
  expect([stopped.nEpochsRun, stopped.stoppedEarly]).toEqual([4, true]);
  const none = Umap.fit(X, { ...options, nEpochs: 0 });
  expect(none.nEpochsRun).toBe(0);
  const defaulted = Umap.fit(X, { nNeighbors: 5, randomState: 0n });
  expect(defaulted.nEpochsRun).toBe(500); // the default up to 10,000 samples
  for (const m of [full, stopped, none, defaulted]) m.free();
});

test("PaCMAP's three weight phases are one optimization segment", () => {
  // The demo's time estimate for this segment therefore spans all three.
  const log: Progress[] = [];
  Pacmap.fit(X, { nNeighbors: 5, numIters: [2, 3, 4], randomState: 0n }, {
    onProgress: (p) => void log.push(p),
  }).free();
  const optimization = log.filter((p) => p.phase === "optimization");
  expect(new Set(optimization.map((p) => p.segment)).size).toBe(1);
  expect(optimization.map((p) => p.step)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  expect(optimization.every((p) => p.total === 9 && p.totalKind === "exact")).toBe(true);
});

test("a stop before any model throws Interrupted with the estimator", () => {
  for (const fit of [
    () => Pca.fit(X, {}, { onProgress: () => "stop" }),
    () => Umap.fit(X, { nNeighbors: 5 }, { onProgress: () => "stop" }),
    () => Tsne.fitTransform(X, { perplexity: 5 }, { onProgress: () => "stop" }),
  ]) {
    const error = caught(fit) as RasoError;
    expect(error).toBeInstanceOf(RasoError);
    expect(error.code).toBe("Interrupted");
  }
  expect((caught(() => Pca.fit(X, {}, { onProgress: () => "stop" })) as RasoError).estimator).toBe("Pca");
});

// ----------------------------------------------------- the strict return rule

test("anything but undefined or \"stop\" fails with InvalidOption after one call", () => {
  for (const returned of [true, false, 0, 1, null, "Stop", " stop", "", {}, [], new String("stop")]) {
    let calls = 0;
    const error = caught(() =>
      KMeans.fit(X, { nClusters: 3 }, {
        onProgress: (() => {
          calls++;
          return returned;
        }) as unknown as (p: Progress) => void,
      }),
    ) as RasoError;
    expect(error.code).toBe("InvalidOption");
    expect(error.message).toContain('must return "stop" or nothing');
    expect(calls).toBe(1);
  }
});

test("a promise or thenable fails, and so does an async function", () => {
  for (const onProgress of [
    () => Promise.resolve(),
    () => ({ then() {} }),
    async () => {},
  ]) {
    const error = caught(() =>
      Pca.fit(X, {}, { onProgress: onProgress as unknown as (p: Progress) => void }),
    ) as RasoError;
    expect(error.code).toBe("InvalidOption");
    expect(error.message).toContain("thenable");
  }
});

test("a throwing then getter is a failure, not an escape", () => {
  const boom = new Error("getter");
  const returned = Object.defineProperty({}, "then", {
    get() {
      throw boom;
    },
  });
  const error = caught(() =>
    Pca.fit(X, {}, { onProgress: (() => returned) as unknown as (p: Progress) => void }),
  ) as RasoError;
  expect(error.code).toBe("InvalidOption");
  expect(error.cause).toBe(boom);
  expect(isPoisoned()).toBe(false);
});

// --------------------------------------------------- provenance of failures

test("a callback's exception is rethrown as the same object", () => {
  const boom = new TypeError("from the callback");
  const log: Progress[] = [];
  const error = caught(() =>
    Tsne.fit(X, { perplexity: 5, nIter: 20 }, {
      onProgress: (p) => {
        log.push(p);
        if (p.phase === "optimization" && p.step === 2) throw boom;
      },
    }),
  );
  expect(error).toBe(boom);
  // After the failure the callback is never called again.
  expect(log.at(-1)).toMatchObject({ phase: "optimization", step: 2 });
  expect(isPoisoned()).toBe(false);
});

test("a user-thrown WebAssembly.RuntimeError does not poison, and is the same object", () => {
  const own = new WebAssembly.RuntimeError("thrown by the user, not a trap");
  const error = caught(() =>
    Pca.fit(X, {}, {
      onProgress: () => {
        throw own;
      },
    }),
  );
  expect(error).toBe(own);
  expect(isPoisoned()).toBe(false);
  const model = Pca.fit(X);
  expect(model.components.rows).toBe(2);
  model.free();
});

test("an object shaped like a Rust error is rethrown as itself, not converted", () => {
  const shaped = { code: "NoConvergence", estimator: "Pca", message: "imitation" };
  const error = caught(() =>
    Umap.fit(X, { nNeighbors: 5, nEpochs: 10 }, {
      onProgress: (p) => {
        if (p.phase === "optimization" && p.step === 1) throw shaped;
      },
    }),
  );
  expect(error).toBe(shaped);
  expect(error).not.toBeInstanceOf(RasoError);
});

// ---------------------------------------------------------------- reentrancy

test("every kind of raso call from a callback throws Reentrant; free() is allowed", async () => {
  const other = Pca.fit(X);
  const codes: Record<string, string> = {};
  let pendingInit: Promise<void> | undefined;
  const attempt = (name: string, run: () => unknown) => {
    try {
      run();
      codes[name] = "none";
    } catch (error) {
      codes[name] = (error as RasoError).code;
    }
  };
  KMeans.fit(X, { nClusters: 3, nInit: 1 }, {
    onProgress: (p) => {
      if (p.segment !== 0 || p.step !== 0) return;
      attempt("fit", () => Pca.fit(X));
      attempt("fitTransform", () => Pca.fitTransform(X));
      attempt("fitPredict", () => KMeans.fitPredict(X, { nClusters: 2 }));
      attempt("getter", () => other.components);
      attempt("method", () => other.transform(X));
      attempt("version", () => version());
      pendingInit = init();
    },
  });
  expect(codes).toEqual({
    fit: "Reentrant",
    fitTransform: "Reentrant",
    fitPredict: "Reentrant",
    getter: "Reentrant",
    method: "Reentrant",
    version: "Reentrant",
  });
  await expect(pendingInit).rejects.toMatchObject({ code: "Reentrant" });
  // Outside the callback the same calls work.
  expect(other.components.rows).toBe(2);
  other.free();
});

test("with bad input, every entry point reports Reentrant first (AGY nit 1)", () => {
  // Every function of every estimator namespace with bad data and options,
  // and every model method with bad data: Reentrant before the input is read.
  const rows: number[][] = [];
  for (let i = 0; i < 30; i++) rows.push([i % 3, (i * 7) % 11, ((i * 5) % 13) / 2]);
  const bad = [[1], [2, 3]];
  const models: raso.Model[] = [
    raso.Pca.fit(rows),
    raso.TruncatedSvd.fit(rows),
    raso.KernelPca.fit(rows),
    raso.Ppca.fit(rows),
    raso.Mds.fit(rows),
    raso.SpectralEmbedding.fit(rows, { nNeighbors: 10 }),
    raso.Isomap.fit(rows, { nNeighbors: 10 }),
    raso.Pacmap.fit(rows, { nNeighbors: 5 }),
    raso.Tsne.fit(rows, { perplexity: 5, nIter: 10 }),
    raso.Umap.fit(rows, { nNeighbors: 5, nEpochs: 5 }),
    raso.Hdbscan.fit(rows),
    raso.KMeans.fit(rows, { nClusters: 3 }),
    raso.Dbscan.fit(rows, { eps: 3 }),
    raso.Agglomerative.fit(rows, { nClusters: 3 }),
    raso.GaussianMixture.fit(rows, { nComponents: 2 }),
  ];
  const calls: [string, () => unknown][] = [];
  for (const [name, value] of Object.entries(raso)) {
    if (value === null || typeof value !== "object" || !Object.isFrozen(value)) continue;
    for (const [f, fn] of Object.entries(value as Record<string, unknown>)) {
      if (typeof fn !== "function") continue;
      calls.push([`${name}.${f}`, () => (fn as (x: unknown, o: unknown) => unknown)(bad, { notAnOption: 1 })]);
    }
  }
  for (const model of models) {
    for (let p = Object.getPrototypeOf(model); p && p !== Object.prototype; p = Object.getPrototypeOf(p)) {
      for (const [m, d] of Object.entries(Object.getOwnPropertyDescriptors(p))) {
        if (["constructor", "free", "live", "read"].includes(m) || typeof d.value !== "function") continue;
        calls.push([
          `${model.constructor.name}.${m}`,
          () => (model as unknown as Record<string, (x: unknown) => unknown>)[m](bad),
        ]);
      }
    }
  }
  expect(calls.length).toBe(34 + 17);
  const codes: string[] = [];
  let once = false;
  Pca.fit(X, {}, {
    onProgress: () => {
      if (once) return;
      once = true;
      for (const [name, run] of calls) {
        try {
          run();
          codes.push(`${name}: none`);
        } catch (error) {
          codes.push(`${name}: ${(error as RasoError).code}`);
        }
      }
    },
  }).free();
  expect(codes).toEqual(calls.map(([name]) => `${name}: Reentrant`));
  // Outside a callback the same bad input is an input error.
  expect(() => raso.Pca.fitTransform(bad)).toThrow(expect.objectContaining({ code: "InvalidShape" }));
  for (const model of models) model.free();
});

test("inside a callback, pure state checks stay usable and free() disposes at once (Codex N1)", () => {
  const other = Pca.fit(X);
  const seen: unknown[] = [];
  let once = false;
  Pca.fit(X, {}, {
    onProgress: () => {
      if (once) return;
      once = true;
      seen.push(raso.isReady(), isPoisoned(), other.disposed);
      other.free();
      seen.push(other.disposed);
    },
  }).free();
  expect(seen).toEqual([true, false, false, true]);
});

test("the busy state ends on every path", () => {
  expect(() =>
    Pca.fit(X, {}, {
      onProgress: () => {
        throw new Error("x");
      },
    }),
  ).toThrow("x");
  expect(code(() => Pca.fit(X, {}, { onProgress: () => "stop" }))).toBe("Interrupted");
  const model = Pca.fit(X);
  expect(model.mean.length).toBe(3);
  model.free();
});

// ---------------------------------------------------------- hooks validation

test("hooks follow the options rule; a misspelt key is InvalidOption", () => {
  const onProgress = () => {};
  class Hooks {
    onProgress = onProgress;
  }
  const bad = [
    { onprogress: onProgress },
    { onProgress, extra: 1 },
    { onProgress: "stop" },
    new Hooks(),
    new Map([["onProgress", onProgress]]),
    Object.defineProperty({}, "onProgress", { get: () => onProgress, enumerable: true }),
    Object.defineProperty({}, "onProgress", { value: onProgress, enumerable: false }),
    { [Symbol("onProgress")]: onProgress },
    "hooks",
  ];
  for (const hooks of bad) {
    expect(code(() => Pca.fit(X, {}, hooks as never))).toBe("InvalidOption");
  }
  for (const hooks of [undefined, null, {}, { onProgress: undefined }, Object.create(null)]) {
    const model = Pca.fit(X, {}, hooks as never);
    model.free();
  }
});
