// A real Rust panic in the full binding (Codex, PR #37): it traps, poisons
// the module, and every later call reports Poisoned. Uses the probe build
// (`bun run build:probe`, the `panic-probe` feature), never the packaged
// wasm; each case runs in its own process, since a panic is terminal.
import { expect, test } from "bun:test";

const helper = new URL("./helpers/panic-probe.ts", import.meta.url).pathname;

function outcome(mode: string): Record<string, unknown> {
  const run = Bun.spawnSync([process.execPath, helper, mode], { stderr: "pipe" });
  if (run.exitCode !== 0) throw new Error(run.stderr.toString());
  return JSON.parse(run.stdout.toString().trim().split("\n").at(-1) as string);
}

const afterwards = {
  poisoned: true,
  later: {
    fit: "Poisoned",
    fitTransform: "Poisoned",
    getter: "Poisoned",
    method: "Poisoned",
    version: "Poisoned",
    free: "none", // free() never throws; the handle is dropped
    init: "Poisoned",
  },
  keptDisposed: true,
  sentinels: [7.1253760490183, 7.2509183376041],
};

test("a panic as a fit reads its data poisons the module", () => {
  expect(outcome("entry")).toEqual({
    exportsProbe: true,
    healthyBefore: true,
    callbacks: 0,
    freedDuringDisposed: false,
    panicCode: "Poisoned",
    causeIsTrap: true,
    ...afterwards,
  });
});

test("a panic at a checkpoint, after the callback ran, poisons the module", () => {
  expect(outcome("checkpoint")).toEqual({
    exportsProbe: true,
    healthyBefore: true,
    callbacks: 1,
    freedDuringDisposed: true,
    panicCode: "Poisoned",
    causeIsTrap: true,
    ...afterwards,
  });
});
