// The published declarations name no private binding type (AGY 1).
import { expect, test } from "bun:test";
import { mkdirSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";

test("emitted .d.ts files mention no raw.* or Raw* binding type", () => {
  const root = new URL("..", import.meta.url).pathname;
  const out = join(root, "node_modules/.cache/raso-dts");
  rmSync(out, { recursive: true, force: true });
  mkdirSync(out, { recursive: true });
  const tsc = Bun.spawnSync(
    ["bun", "x", "tsc", "-p", "tsconfig.json", "--emitDeclarationOnly", "--outDir", out],
    { cwd: root },
  );
  expect(tsc.exitCode).toBe(0);
  const files = readdirSync(out).filter((f) => f.endsWith(".d.ts"));
  expect(files).toContain("index.d.ts");
  for (const file of files) {
    const text = readFileSync(join(out, file), "utf8");
    expect({ file, raw: text.match(/\braw\.|\bRaw[A-Z]\w*|from "\.\/wasm\//g) }).toEqual({ file, raw: null });
  }
  expect(readFileSync(join(out, "model.d.ts"), "utf8")).toMatch(/export declare abstract class Model \{/);
});
