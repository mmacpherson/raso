// One real-panic case per process (a panic poisons the module for good):
// bun tests/helpers/panic-probe.ts entry|checkpoint
// Loads the probe build's wasm (bun run build:probe) through the package's
// own init and glue, forces a real Rust panic, and prints one JSON line.
import { init, isPoisoned, Pca, RasoError, version } from "../../src/index";

const bytes = await Bun.file(new URL("../probe-wasm/raso_bg.wasm", import.meta.url)).arrayBuffer();
const exportsProbe = WebAssembly.Module.exports(new WebAssembly.Module(bytes)).some(
  (e) => e.name === "panic_probe",
);
await init(bytes);
// The probe build's own glue, instantiated separately, reads its sentinels.
const probeGlue = await import("../probe-wasm/raso.js");
await probeGlue.default({ module_or_path: bytes });
const probeSentinels = Array.from(probeGlue.panic_probe());

const X = [[0, 1], [1, 0], [2, 2], [3, 1], [4, 5], [5, 3], [1, 4], [2, 5]];
const [atEntry, atCheckpoint] = probeSentinels;
const sentinel = process.argv[2] === "entry" ? atEntry : atCheckpoint;
const probeData = X.map((row) => [...row]);
probeData[0][0] = sentinel;

const kept = Pca.fit(X); // fitted before the panic
const freedDuring = Pca.fit(X);
const healthyBefore = kept.components.rows === 2;
let callbacks = 0;

function code(run: () => unknown): string {
  try {
    run();
    return "none";
  } catch (error) {
    return error instanceof RasoError ? error.code : `not a RasoError: ${String(error)}`;
  }
}

let panicError: unknown;
try {
  Pca.fit(probeData, {}, {
    onProgress: () => {
      callbacks++;
      freedDuring.free(); // deferred; must be dropped, not entered, after the panic
    },
  });
} catch (error) {
  panicError = error;
}
let initCode = "none";
try {
  await init(bytes);
} catch (error) {
  initCode = (error as RasoError).code;
}
console.log(
  JSON.stringify({
    exportsProbe,
    healthyBefore,
    callbacks,
    panicCode: panicError instanceof RasoError ? panicError.code : String(panicError),
    causeIsTrap: (panicError as { cause?: unknown })?.cause instanceof WebAssembly.RuntimeError,
    poisoned: isPoisoned(),
    later: {
      fit: code(() => Pca.fit(X)),
      fitTransform: code(() => Pca.fitTransform(X)),
      getter: code(() => kept.components),
      method: code(() => kept.transform(X)),
      version: code(() => version()),
      free: code(() => kept.free()),
      init: initCode,
    },
    keptDisposed: kept.disposed,
    freedDuringDisposed: freedDuring.disposed,
    sentinels: probeSentinels,
  }),
);
