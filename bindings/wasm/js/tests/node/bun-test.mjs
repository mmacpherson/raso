// `bun:test` for node-suite.mjs: the names the suites import (test, describe,
// beforeAll, expect) over node:test, with Jest's `expect`, whose matchers are
// the ones bun implements. Nothing here relaxes a check: a test passes under
// Node only if its body returns without throwing, as under bun.
//
// beforeAll is done here, not with node:test's `before`: a describe body runs
// synchronously, so hooks registered while it runs belong to its scope, and the
// first test of a scope (or of a scope inside it) runs them once, in order.
// That behaves the same on every Node from 20.6, whether or not a top-level
// `before` is supported.
import { appendFileSync } from "node:fs";
import { format } from "node:util";
import nodeTest, { describe as nodeDescribe } from "node:test";
import { expect } from "./expect.mjs";

export { expect };

const root = { hooks: [], ran: null, parent: null };
let scope = root;

async function runHooks(s) {
  if (s.parent) await runHooks(s.parent);
  s.ran ??= (async () => {
    for (const hook of s.hooks) await hook();
  })();
  await s.ran;
}

// One line per leaf test that finished, for node-suite.mjs to count.
function record(name, ok) {
  if (process.env.RASO_NODE_SUITE_LOG) {
    appendFileSync(process.env.RASO_NODE_SUITE_LOG, `${JSON.stringify({ file: process.argv[1], name, ok })}\n`);
  }
}

function define(name, fn) {
  const owner = scope;
  return nodeTest(name, async () => {
    try {
      await runHooks(owner);
      await fn();
    } catch (error) {
      record(name, false);
      throw error;
    }
    record(name, true);
  });
}

export const test = Object.assign((name, fn) => define(name, fn), {
  each: (table) => (name, fn) => {
    for (const row of table) {
      const args = Array.isArray(row) ? row : [row];
      define(format(name, ...args), () => fn(...args));
    }
  },
});
export const it = test;

export function describe(name, body) {
  const inner = { hooks: [], ran: null, parent: scope };
  return nodeDescribe(name, () => {
    const outer = scope;
    scope = inner;
    try {
      return body();
    } finally {
      scope = outer;
    }
  });
}

export function beforeAll(hook) {
  scope.hooks.push(hook);
}
