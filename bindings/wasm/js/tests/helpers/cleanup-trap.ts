// One cleanup-trap case per process (a trap poisons the module for good):
// bun tests/helpers/cleanup-trap.ts deferred|failed|rust-error
// Prints one JSON line describing the fit's outcome.
import { init, isPoisoned } from "../../src/index";
import { deferFree, fitTransaction } from "../../src/lifecycle";

await init(await Bun.file(new URL("../../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());

// A module whose only export runs a real `unreachable` instruction, so its
// call throws a genuine WebAssembly.RuntimeError (a trap), not a constructed one.
const bytes = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 7, 8, 1, 4, 98, 111, 111, 109, 0, 0,
  10, 5, 1, 3, 0, 0, 11,
]);
const { instance } = await WebAssembly.instantiate(bytes);
const trapping = { free: instance.exports.boom as () => void };
let later = 0;
const counting = { free: () => void later++ };
let resultFreed = 0;
const result = { free: () => void resultFreed++ };
const callbackError = new Error("callback");
const rustError = { code: "InvalidOption", message: "from Rust" };

const mode = process.argv[2];
let returned: unknown;
let error: unknown;
try {
  if (mode === "deferred") {
    // A successful fit; a handle freed during it traps when released.
    returned = fitTransaction("Probe", undefined, () => {
      deferFree(trapping);
      deferFree(counting);
      return result;
    });
  } else if (mode === "failed") {
    // A failed callback; the handle Rust returned traps when released.
    returned = fitTransaction("Probe", { failed: true, failure: callbackError }, () => {
      deferFree(counting);
      return trapping;
    });
  } else {
    // A Rust error; a handle freed during the fit traps when released.
    returned = fitTransaction("Probe", undefined, () => {
      deferFree(trapping);
      deferFree(counting);
      throw rustError;
    });
  }
} catch (e) {
  error = e;
}
const caught = error as { code?: string; cause?: unknown } | undefined;
console.log(
  JSON.stringify({
    poisoned: isPoisoned(),
    returned: returned !== undefined,
    code: caught?.code ?? null,
    causeIsTrap: caught?.cause instanceof WebAssembly.RuntimeError,
    callbackError: error === callbackError,
    laterFrees: later,
    resultFreed,
  }),
);
