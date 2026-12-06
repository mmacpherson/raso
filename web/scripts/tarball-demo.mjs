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
// The browser test is pointed at a preview server this script starts from the
// scratch build, after checking that it serves that build's index.html and
// wasm. An inherited PLAYGROUND_URL (which the browser test would otherwise
// obey), NODE_OPTIONS and NODE_PATH are dropped from every child's environment.
// SCREENSHOT_DIR and CHROMIUM_PATH, the browser test's other variables, are
// kept: they choose where screenshots go and which Chromium runs.
//
// Needs web's dependencies installed (`bun install` in web/) and a Chromium
// for Playwright (or CHROMIUM_PATH), as `bun run test:browser` does.
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { createServer } from "node:net";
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
  if (i < 0) return undefined;
  if (args[i + 1] === undefined || args[i + 1].startsWith("--")) {
    console.error(`tarball-demo: ${name} needs a value\nusage: node scripts/tarball-demo.mjs [--tarball file.tgz] [--work dir] [--keep]`);
    process.exit(2);
  }
  return args[i + 1];
};
const keep = args.includes("--keep");
const failures = [];
const check = (ok, message) => {
  if (!ok) failures.push(message);
};

// What the children run with. The browser test reads PLAYGROUND_URL, which
// would make it test whatever server that names; node reads NODE_OPTIONS and
// NODE_PATH, which can load code from outside the scratch copy. None of them
// may reach a child.
const cleanEnv = { ...process.env };
for (const name of ["PLAYGROUND_URL", "NODE_OPTIONS", "NODE_PATH", "NODE_PRESERVE_SYMLINKS", "NODE_PRESERVE_SYMLINKS_MAIN"]) {
  if (cleanEnv[name] !== undefined) console.error(`tarball-demo: ignoring ${name}=${cleanEnv[name]} from the environment`);
  delete cleanEnv[name];
}

const npmEnv = {
  ...cleanEnv,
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
if (!existsSync(tarball)) {
  console.error(`tarball-demo: no tarball at ${tarball}`);
  if (!option("--work") && !keep) rmSync(work, { recursive: true, force: true });
  process.exit(1);
}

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
if (failures.length === 0) execFileSync("tar", ["-xzf", tarball, "--strip-components=1", "-C", installed]);

// What was installed is the package as published: dist/ and the documents, with
// no source, tests or scripts beside it.
const entries = existsSync(installed) ? readdirSync(installed).sort() : [];
const unexpected = entries.filter((e) => !["LICENSE", "README.md", "THIRD_PARTY_NOTICES", "dist", "package.json"].includes(e));
check(unexpected.length === 0, `the installed package holds ${unexpected.join(", ")} beyond dist/ and the documents`);
check(existsSync(join(installed, "dist", "wasm", "raso_bg.wasm")), "the installed package has no dist/wasm/raso_bg.wasm");

const run = (command, argv, extra = {}) =>
  spawnSync(command, argv, { cwd: app, encoding: "utf8", env: { ...cleanEnv, ...extra }, stdio: ["ignore", "pipe", "pipe"] });

const freePort = () =>
  new Promise((resolvePort, reject) => {
    const probe = createServer();
    probe.once("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const { port } = probe.address();
      probe.close(() => resolvePort(port));
    });
  });

if (failures.length === 0) {
  const build = run(process.execPath, [join(app, "node_modules", "vite", "bin", "vite.js"), "build"]);
  check(build.status === 0, `vite build against the tarball failed:\n${build.stdout}${build.stderr}`);
  if (build.status === 0) {
    const dist = join(app, "dist");
    const assets = readdirSync(join(dist, "assets"));
    check(assets.some((a) => a.endsWith(".wasm")), "the built demo has no .wasm asset");
    // Nothing of the build may mention the checkout: not the web directory,
    // not the package directory, not the repository.
    const built = [join(dist, "index.html"), ...assets.map((a) => join(dist, "assets", a))].filter((f) => !f.endsWith(".wasm"));
    const text = built.map((f) => readFileSync(f, "utf8")).join("\n");
    for (const [what, path] of [["web directory", web], ["package directory", pkgDir], ["repository", repo]]) {
      check(!text.includes(path), `the built demo mentions the checkout's ${what}`);
    }
    if (failures.length === 0) {
      // Serve this build ourselves, on a free port, and check that what the
      // browser is sent is this build's index.html and its wasm, before the
      // browser test runs against that address and no other.
      const port = await freePort();
      const base = `http://127.0.0.1:${port}/raso/`;
      const server = spawn(
        process.execPath,
        [join(app, "node_modules", "vite", "bin", "vite.js"), "preview", "--host", "127.0.0.1", "--port", String(port), "--strictPort"],
        { cwd: app, env: cleanEnv, stdio: ["ignore", "ignore", "inherit"] },
      );
      try {
        let ready = false;
        for (let attempt = 0; attempt < 150 && !ready && server.exitCode === null; attempt++) {
          try {
            ready = (await fetch(base)).ok;
          } catch {
            await new Promise((r) => setTimeout(r, 200));
          }
        }
        check(ready, `no preview server of the scratch build at ${base}`);
        if (ready) {
          const served = await (await fetch(base)).text();
          check(served === readFileSync(join(dist, "index.html"), "utf8"), "the page served is not the scratch build's index.html");
          const wasm = assets.find((a) => a.endsWith(".wasm"));
          const sent = Buffer.from(await (await fetch(`${base}assets/${wasm}`)).arrayBuffer());
          check(sent.equals(readFileSync(join(dist, "assets", wasm))), "the wasm served is not the scratch build's");
          if (failures.length === 0) {
            const browser = run(process.execPath, [join(app, "tests", "browser", "verify-playground.mjs")], {
              PLAYGROUND_URL: base,
              SCREENSHOT_DIR: process.env.SCREENSHOT_DIR ?? join(work, "browser"),
            });
            check(browser.status === 0, `the Chromium run against the tarball failed:\n${browser.stdout}${browser.stderr}`);
          }
        }
      } finally {
        server.kill();
      }
    }
  }
}

if (!keep && removable) rmSync(work, { recursive: true, force: true });
if (failures.length > 0) {
  console.error(`tarball-demo: ${failures.length} failure(s)\n- ${failures.join("\n- ")}`);
  process.exit(1);
}
console.log(`tarball-demo: ok (the demo built from ${tarball.split(sep).pop()} and driven in Chromium)`);
