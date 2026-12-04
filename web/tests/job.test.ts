import { expect, test } from "bun:test";
import { jobSlot, type WorkerLike } from "../src/lib/job";

class Fake implements WorkerLike<string, string> {
  sent: string[] = [];
  terminated = false;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  onmessageerror: ((event: MessageEvent) => void) | null = null;
  postMessage(request: string) {
    this.sent.push(request);
  }
  terminate() {
    this.terminated = true;
  }
  say(data: string) {
    this.onmessage?.({ data } as MessageEvent<string>);
  }
}

function setup() {
  const workers: Fake[] = [];
  const log: string[] = [];
  const slot = jobSlot<string, string>(() => {
    workers.push(new Fake());
    return workers.at(-1)!;
  });
  const handlers = {
    reply: (reply: string) => (log.push(reply), reply === "done"),
    failed: (message: string) => void log.push(`failed: ${message}`),
  };
  return { slot, workers, log, handlers };
}

test("cancel terminates the worker and drops what it sends later", () => {
  const { slot, workers, log, handlers } = setup();
  slot.start("fit", handlers);
  workers[0].say("progress");
  slot.cancel();
  workers[0].say("done");
  workers[0].onerror?.({ message: "late" } as ErrorEvent);
  expect(workers[0].terminated).toBe(true);
  expect(log).toEqual(["progress"]);
});

test("a new job replaces a running one, and a finished job frees its worker", () => {
  const { slot, workers, log, handlers } = setup();
  slot.start("first", handlers);
  slot.start("second", handlers);
  expect(workers[0].terminated).toBe(true);
  expect(workers[1].terminated).toBe(false);
  workers[1].say("done");
  expect(workers[1].terminated).toBe(true);
  expect(log).toEqual(["done"]);
});

test("a dead worker is reported once", () => {
  const { slot, workers, log, handlers } = setup();
  slot.start("fit", handlers);
  workers[0].onerror?.({ message: "out of memory" } as ErrorEvent);
  workers[0].onerror?.({ message: "again" } as ErrorEvent);
  expect(log).toEqual(["failed: out of memory"]);
});
