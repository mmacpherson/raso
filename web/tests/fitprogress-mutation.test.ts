// The edges of the demo's progress view: when the throttle lets an event
// through, what a new fit forgets, and the limits of the bar and its line.
import { expect, test } from "bun:test";
import type { Progress } from "@mmacpherson/raso";
import { describeDuration } from "../src/lib/estimate";
import { describeFit, FitTracker, POST_INTERVAL_MS, throttled } from "../src/lib/fitprogress";

function event(fields: Partial<Progress>): Progress {
  return {
    segment: 0,
    phase: "optimization",
    step: 0,
    total: 10,
    totalKind: "exact",
    restart: null,
    objective: null,
    ...fields,
  };
}

test("a segment entry is posted at once, and a step exactly one interval later", () => {
  let t = 0;
  const posted: [number, number][] = [];
  const post = throttled((p) => posted.push([p.segment, p.step]), () => t);
  post(event({ step: 1 }));
  t = 1;
  post(event({ segment: 1, step: 0 }));
  t = 1 + POST_INTERVAL_MS;
  post(event({ segment: 1, step: 1 }));
  expect(posted).toEqual([
    [0, 1],
    [1, 0],
    [1, 1],
  ]);
});

test("a new stage starts its segment afresh, whatever the segment number", () => {
  const tracker = new FitTracker();
  tracker.update("A", event({ step: 0 }), 0);
  tracker.update("A", event({ step: 2 }), 200);
  tracker.update("B", event({ step: 4 }), 1000);
  expect(tracker.view(1000)!.remainingMs).toBeNull();
});

/** Two runs of a fit of three, the first taking 4000 ms. */
function twoRuns(stage: string): FitTracker {
  const tracker = new FitTracker();
  tracker.update(stage, event({ segment: 4, restart: { index: 0, of: 3 } }), 0);
  tracker.update(stage, event({ segment: 5, restart: { index: 1, of: 3 } }), 4000);
  return tracker;
}

test.each([
  ["a new fit in the same stage", "A"],
  ["a new stage", "B"],
])("%s estimates from its own run alone", (_what, stage) => {
  const tracker = twoRuns("A");
  tracker.update(stage, event({ segment: 0, step: 0, restart: { index: 0, of: 3 } }), 9000);
  tracker.update(stage, event({ segment: 0, step: 5, restart: { index: 0, of: 3 } }), 9500);
  // 100 ms per step: 500 ms left in this run; earlier and later runs add nothing.
  expect(tracker.view(9500)!.remainingMs).toBeCloseTo(500, 9);
});

test("an overdue estimate stays at zero", () => {
  const tracker = new FitTracker();
  tracker.update("s", event({ step: 0 }), 0);
  tracker.update("s", event({ step: 9 }), 900);
  expect(tracker.view(60_000)!.remainingMs).toBe(0);
});

test("the bar is full for an empty segment and never beyond full", () => {
  const tracker = new FitTracker();
  tracker.update("s", event({ total: 0 }), 0);
  expect(tracker.view(0)!.fraction).toBe(1);
  tracker.update("s", event({ segment: 1, step: 11 }), 1);
  expect(tracker.view(1)!.fraction).toBe(1);
});

test("a fit of one run does not name its run", () => {
  const tracker = new FitTracker();
  tracker.update("s", event({ restart: { index: 0, of: 1 } }), 0);
  expect(describeFit(tracker.view(0)!, describeDuration)).toBe("Optimization · 0 of 10");
});
