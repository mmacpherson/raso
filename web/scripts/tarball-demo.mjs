// The demo, built and driven in Chromium against the PACKED package:
//
//   node scripts/tarball-demo.mjs [--tarball file.tgz] [--work dir] [--keep]
//
// web/package.json depends on "file:../bindings/wasm/js" (the directory), and
// bun copies that whole directory into web/node_modules: src/, tests/ and
// scripts/ sit beside dist/, which npm would never ship. This script builds
// the demo from only the files in the tarball:
//
// 1. Without --tarball, `npm pack` the package (offline, registry on a
//    closed port, as scripts/tarball-test.mjs does).
// 2. A scratch copy of web/ (its sources and the Chromium test, not
//    node_modules or dist) goes under <repo>/target, with a node_modules of
//    symlinks to web/node_modules' entries, except @mmacpherson/raso, which is
//    the tarball extracted (an npm install of this dependency-free package is
//    exactly that extraction). web/node_modules is never written to.
// 3. `vite build` and tests/browser/verify-playground.mjs, unchanged, run in
//    the scratch copy: the same Chromium checks as `bun run test:browser`.
// 4. The scratch directory is removed, unless --keep or --work names it.
//
// Needs web's dependencies installed (`bun install` in web/) and a Chromium
// for Playwright (or CHROMIUM_PATH), as `bun run test:browser` does.
import { execFileSync, spawnSync } from "node:child_process";
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  symlinkSync,
  readFileSync,
  statSync,
} from "node:fs";
import { join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const web = fileURLToPath(new URL("..", import.meta.url));
const repo = resolve(web, "..");
const pkgDir = join(repo, "bindings", "wasm", "js");

const args = process.argv.slice(2);
const option = (name) => {
  const i = args.indexOf(name);
  return i < 0 ? undefined : args[i + 1];
};
const keep = args.includes("--keep");
const failures = [];
const check = (ok, message) => {
  if (!ok) failures.push(message);
};

const npmEnv = {
  ...process.env,
  npm_config_offline: "true",
  npm_config_registry: "http://127.0.0.1:9/",
  npm_config_update_notifier: "false",
  npm_config_audit: "false",
  npm_config_fund: "false",
  npm_config_ignore_scripts: "true",
};

const target = join(repo, "target");
mkdirSync(target, { recursive: true });
const work = option("--work") ? resolve(option("--work")) : mkdtempSync(join(target, "tarball-demo-"));
mkdirSync(work, { recursive: true });
// Only a directory this script made is removed; one named with --work is kept.
const removable = option("--work") === undefined;

let tarball = option("--tarball") ? resolve(option("--tarball")) : undefined;
if (!tarball) {
  const packed = Object.values(
    JSON.parse(
      execFileSync("npm", ["pack", "--json", "--pack-destination", work], { cwd: pkgDir, env: npmEnv, encoding: "utf8" }),
    ),
  )[0];
  tarball = join(work, packed.filename);
}
check(existsSync(tarball), `no tarball at ${tarball}`);

// ------------------------------------------------- the scratch copy of web/
const app = join(work, "web");
mkdirSync(app, { recursive: true });
for (const name of ["index.html", "package.json", "svelte.config.js", "tsconfig.json", "vite.config.ts"]) {
  cpSync(join(web, name), join(app, name));
}
for (const dir of ["public", "src"]) cpSync(join(web, dir), join(app, dir), { recursive: true });
mkdirSync(join(app, "tests"), { recursive: true });
for (const dir of ["browser", "support"]) cpSync(join(web, "tests", dir), join(app, "tests", dir), { recursive: true });

// node_modules: a symlink to each entry of web/node_modules, except the
// package under test (and bun's and vite's caches).
const modules = join(app, "node_modules");
mkdirSync(modules);
for (const name of readdirSync(join(web, "node_modules"))) {
  if (name === "@mmacpherson" || (name.startsWith(".") && name !== ".bin")) continue;
  symlinkSync(join(web, "node_modules", name), join(modules, name));
}
const installed = join(modules, "@mmacpherson", "raso");
mkdirSync(installed, { recursive: true });
execFileSync("tar", ["-xzf", tarball, "--strip-components=1", "-C", installed]);

// What was installed is the package as published: dist/ and the documents, with
// no source, tests or scripts beside it.
const entries = readdirSync(installed).sort();
const unexpected = entries.filter((e) => !["LICENSE", "README.md", "THIRD_PARTY_NOTICES", "dist", "package.json"].includes(e));
check(unexpected.length === 0, `the installed package holds ${unexpected.join(", ")} beyond dist/ and the documents`);
check(existsSync(join(installed, "dist", "wasm", "raso_bg.wasm")), "the installed package has no dist/wasm/raso_bg.wasm");

const run = (command, argv, extra = {}) =>
  spawnSync(command, argv, { cwd: app, encoding: "utf8", env: { ...process.env, ...extra }, stdio: ["ignore", "pipe", "pipe"] });

if (failures.length === 0) {
  const build = run(process.execPath, [join(app, "node_modules", "vite", "bin", "vite.js"), "build"]);
  check(build.status === 0, `vite build against the tarball failed:\n${build.stdout}${build.stderr}`);
  if (build.status === 0) {
    const assets = readdirSync(join(app, "dist", "assets"));
    check(assets.some((a) => a.endsWith(".wasm")), "the built demo has no .wasm asset");
    // Nothing of the build may reach outside the scratch copy and the installed package.
    const text = assets
      .filter((a) => a.endsWith(".js"))
      .map((a) => readFileSync(join(app, "dist", "assets", a), "utf8"))
      .join("\n");
    check(!text.includes(web), "the built demo mentions the repository's web directory");
    const browser = run(process.execPath, [join(app, "tests", "browser", "verify-playground.mjs")], {
      SCREENSHOT_DIR: process.env.SCREENSHOT_DIR ?? join(work, "browser"),
    });
    check(browser.status === 0, `the Chromium run against the tarball failed:\n${browser.stdout}${browser.stderr}`);
  }
}

if (!keep && removable) rmSync(work, { recursive: true, force: true });
if (failures.length > 0) {
  console.error(`tarball-demo: ${failures.length} failure(s)\n- ${failures.join("\n- ")}`);
  process.exit(1);
}
console.log(`tarball-demo: ok (the demo built from ${tarball.split(sep).pop()} and driven in Chromium)`);
