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

test("a main loop's estimate is its rate times the steps left, scoped to the phase", () => {
  const tracker = new FitTracker();
  tracker.update("Fitting projection A…", event({ step: 0 }), 1000);
  tracker.update("Fitting projection A…", event({ step: 20 }), 3000); // 100 ms per step
  const view = tracker.view(3000)!;
  expect(view.fraction).toBeCloseTo(0.2, 12);
  expect(view.remainingMs).toBeCloseTo(8000, 9);
  expect(view.toCap).toBe(false);
  // Time since the last event counts down the estimate.
  expect(tracker.view(4000)!.remainingMs).toBeCloseTo(7000, 9);
  expect(describeFit(view, describeDuration)).toBe(
    "Optimization · 20 of 100 · about 8 s left in this phase",
  );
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

test("an at_most total caps the count, and the time is an estimate to the cap, not a bound", () => {
  // Codex F2: ten iterations in 1 s of at most 300. Ten is exact; 300 is the
  // cap; 29 s is the time to the cap at the rate seen, not a maximum.
  const tracker = new FitTracker();
  tracker.update("s", event({ step: 0, total: 300, totalKind: "at_most" }), 0);
  tracker.update("s", event({ step: 10, total: 300, totalKind: "at_most" }), 1000);
  const view = tracker.view(1000)!;
  expect(view.toCap).toBe(true);
  expect(view.remainingMs).toBeCloseTo(29000, 9);
  const line = describeFit(view, describeDuration);
  expect(line).toBe("Optimization · 10 of at most 300 · about 30 s left in this phase if it runs to the cap");
  expect(line).not.toMatch(/at most (about|under|\d+ ?(ms|s|min))/);
});

test("restarts estimate the current run only, not the runs to come", () => {
  const tracker = new FitTracker();
  const run = (index: number, segment: number, step: number, at: number) =>
    tracker.update(
      "s",
      event({ segment, step, total: 10, restart: { index, of: 3 } }),
      at,
    );
  run(0, 0, 0, 0);
  run(0, 0, 5, 500); // 100 ms per step
  expect(tracker.view(500)!.remainingMs).toBeCloseTo(500, 9);
  run(1, 1, 0, 4000);
  run(1, 1, 5, 4250); // 50 ms per step in this run
  const view = tracker.view(4250)!;
  expect(view.remainingMs).toBeCloseTo(250, 9);
  expect(describeFit(view, describeDuration)).toBe(
    "Optimization · 5 of 10 · run 2 of 3 · under a second left in this run",
  );
});

test("a segment at its last step shows no time, though later work remains", () => {
  // PaCMAP's three weight phases are one optimization segment (Exact of
  // their sum), so its estimate spans them all; at the segment's last step
  // the estimate ends, and nothing claims the fit is finishing: later
  // segments, finalization and later stages are outside it.
  const tracker = new FitTracker();
  tracker.update("s", event({ step: 0, total: 9 }), 0);
  tracker.update("s", event({ step: 3, total: 9 }), 300);
  expect(tracker.view(300)!.remainingMs).toBeCloseTo(600, 9);
  tracker.update("s", event({ step: 9, total: 9 }), 900);
  const view = tracker.view(900)!;
  expect(view.remainingMs).toBeNull();
  expect(describeFit(view, describeDuration)).toBe("Optimization · 9 of 9");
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
