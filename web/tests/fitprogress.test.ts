// The demo's progress view: what the worker posts, and the estimated finish.
import { expect, test } from "bun:test";
import type { Progress } from "@mmacpherson/raso";
import { describeDuration } from "../src/lib/estimate";
import { describeFit, FitTracker, POST_INTERVAL_MS, phaseLabel, throttled } from "../src/lib/fitprogress";

function event(fields: Partial<Progress>): Progress {
  return {
    segment: 0,
    phase: "optimization",
    step: 0,
    total: 100,
    totalKind: "exact",
    restart: null,
    objective: null,
    ...fields,
  };
}

test("the throttle posts segment entries and last steps always, others every interval", () => {
  let t = 0;
  const posted: number[] = [];
  const post = throttled((p) => posted.push(p.step), () => t);
  for (let step = 0; step <= 10; step++) {
    t = step * 30; // 30 ms per unit
    post(event({ step, total: 10 }));
  }
  // 0 (entry), then one per 100 ms (at 120 ms = step 4, 240 ms = step 8), and 10 (last).
  expect(posted).toEqual([0, 4, 8, 10]);
  expect(POST_INTERVAL_MS).toBe(100);
  // An unknown total has no "last step": only entry and interval posts.
  const unknown: number[] = [];
  const postUnknown = throttled((p) => unknown.push(p.step), () => 0);
  postUnknown(event({ step: 0, total: null, totalKind: "unknown" }));
  postUnknown(event({ step: 1, total: null, totalKind: "unknown" }));
  expect(unknown).toEqual([0]);
});

test("a main loop's estimate is its rate times the steps left, labelled about", () => {
  const tracker = new FitTracker();
  tracker.update("Fitting projection A…", event({ step: 0 }), 1000);
  tracker.update("Fitting projection A…", event({ step: 20 }), 3000); // 100 ms per step
  const view = tracker.view(3000)!;
  expect(view.fraction).toBeCloseTo(0.2, 12);
  expect(view.remainingMs).toBeCloseTo(8000, 9);
  expect(view.ceiling).toBe(false);
  // Time since the last event counts down the estimate.
  expect(tracker.view(4000)!.remainingMs).toBeCloseTo(7000, 9);
  expect(describeFit(view, describeDuration)).toBe("Optimization · 20 of 100 · about 8 s left");
});

test("preprocessing shows a fraction but no time; an unknown total is indeterminate", () => {
  const tracker = new FitTracker();
  tracker.update("s", event({ phase: "neighbors", step: 0, total: 4 }), 0);
  tracker.update("s", event({ phase: "neighbors", step: 2, total: 4 }), 500);
  expect(tracker.view(500)).toMatchObject({ fraction: 0.5, remainingMs: null });
  tracker.update("s", event({ segment: 1, phase: "tree", step: 0, total: null, totalKind: "unknown" }), 600);
  expect(tracker.view(600)).toMatchObject({ fraction: null, remainingMs: null, phase: "tree" });
  expect(describeFit(tracker.view(600)!, describeDuration)).toBe("Tree");
});

test("an at_most loop's estimate is marked as a ceiling", () => {
  const tracker = new FitTracker();
  tracker.update("s", event({ step: 0, total: 300, totalKind: "at_most" }), 0);
  tracker.update("s", event({ step: 10, total: 300, totalKind: "at_most" }), 1000);
  const view = tracker.view(1000)!;
  expect(view.ceiling).toBe(true);
  expect(view.remainingMs).toBeCloseTo(29000, 9);
  expect(describeFit(view, describeDuration)).toBe(
    "Optimization · at most 10 of 300 · at most about 30 s left",
  );
});

test("restarts add the finished runs' mean time for each run left", () => {
  const tracker = new FitTracker();
  const run = (index: number, segment: number, step: number, at: number) =>
    tracker.update(
      "s",
      event({ segment, step, total: 10, restart: { index, of: 3 } }),
      at,
    );
  // Before any run finishes, a run is costed at its own rate times its total.
  run(0, 0, 0, 0);
  run(0, 0, 5, 500); // 100 ms per step
  expect(tracker.view(500)!.remainingMs).toBeCloseTo(500 + 2 * 1000, 9);
  // Run 0 took 4000 ms in all; run 1 is half done at 100 ms per step.
  run(1, 1, 0, 4000);
  run(1, 1, 5, 4500);
  const view = tracker.view(4500)!;
  expect(view.remainingMs).toBeCloseTo(500 + 1 * 4000, 9);
  expect(describeFit(view, describeDuration)).toBe("Optimization · 5 of 10 · run 2 of 3 · about 5 s left");
});

test("a new stage or a new fit starts afresh, and a skipped entry is tolerated", () => {
  const tracker = new FitTracker();
  tracker.update("A", event({ segment: 3, step: 50 }), 0);
  tracker.update("A", event({ segment: 3, step: 60 }), 1000);
  expect(tracker.view(1000)!.remainingMs).toBeCloseTo(4000, 9); // 100 ms per step, 40 left
  tracker.update("B", event({ segment: 0, step: 0, phase: "neighbors", total: 2 }), 2000);
  expect(tracker.view(2000)).toMatchObject({ stage: "B", phase: "neighbors", remainingMs: null });
  tracker.update("B", event({ segment: 0, step: 0, phase: "neighbors", total: 2 }), 2100);
  expect(tracker.view(2100)!.stage).toBe("B");
});

test("phase labels read as words", () => {
  expect(phaseLabel("shortest_paths")).toBe("Shortest paths");
  expect(phaseLabel("optimization")).toBe("Optimization");
});
