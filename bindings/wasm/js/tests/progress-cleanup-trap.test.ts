// Stage 2D: a trap while a fit cleans up (releasing a failed callback's
// returned handle, or the handles freed during the fit) poisons the module
// and is the fit's outcome, over success, a Rust error and the callback's
// own failure; the handles still queued are dropped without entering
// WebAssembly. Each case runs in its own process, since a trap is terminal.
import { expect, test } from "bun:test";

const helper = new URL("./helpers/cleanup-trap.ts", import.meta.url).pathname;

function outcome(mode: string): Record<string, unknown> {
  const run = Bun.spawnSync([process.execPath, helper, mode], { stderr: "pipe" });
  expect(run.exitCode).toBe(0);
  return JSON.parse(run.stdout.toString().trim().split("\n").at(-1) as string);
}

const poisonedNotReturned = {
  poisoned: true,
  returned: false,
  code: "Poisoned",
  causeIsTrap: true,
  laterFrees: 0,
};

test("a trap releasing a deferred handle turns a successful fit into Poisoned", () => {
  // The new handle is dropped, not freed: the module cannot run its destructor.
  expect(outcome("deferred")).toEqual({ ...poisonedNotReturned, callbackError: false, resultFreed: 0 });
});

test("a trap releasing a failed callback's returned handle wins over the callback's error", () => {
  expect(outcome("failed")).toEqual({ ...poisonedNotReturned, callbackError: false, resultFreed: 0 });
});

test("a trap releasing a deferred handle wins over a Rust error", () => {
  expect(outcome("rust-error")).toEqual({ ...poisonedNotReturned, callbackError: false, resultFreed: 0 });
});
