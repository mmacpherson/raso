// The package's API suites, run under Node against the PACKED package:
//
//   node scripts/node-suite.mjs [--tarball file.tgz] [--work dir] [--keep]
//
// The suites in tests/*.test.ts import bun:test and the sources, and run under
// bun (JavaScriptCore) against src/. This runs the same files, unmodified,
// under `node --test` (V8, on whatever Node runs the script) against the
// package a consumer installs:
//
// 1. Without --tarball, `npm pack` the package. The tarball is installed into a
//    fresh project with npm offline and its registry on a closed port, as
//    scripts/tarball-test.mjs does.
// 2. Each suite is transpiled to JavaScript (types removed, nothing else).
// 3. Three kinds of specifier are rewritten, and any other path that leaves the
//    installed package and the suite directory is an error: `bun:test` becomes
//    tests/node/bun-test.mjs; `../src/index` becomes "@mmacpherson/raso" (so
//    the package's `exports` is what loads); other `../src/...` become the
//    installed dist/ files (internal modules the suites test directly); the
//    fixtures path becomes the repository's tests/fixtures. After rewriting, no
//    emitted file may mention this checkout's src/ or dist/.
// 4. Every suite runs in its own `node --test` process. The leaf tests that
//    finish are counted and must equal EXPECTED below, per file: a suite that
//    silently lost tests, or a test.each that expands differently, fails.
//
// Not moved, because they cannot run against the installed package as it is:
//   panic-probe.test.ts (2 tests): needs the separately built probe wasm
//     (`bun run build:probe`), which is not shipped, and a second wasm build.
//   declarations.test.ts (1 test): runs tsc over src/ and greps the emitted
//     declarations; a check of the sources. The tarball test type-checks the
//     installed declarations in six settings.
// `bun test` runs all 205 tests; this runs the other 202.
//
// Needs the package built (`bun run build`), TypeScript and `expect` installed
// (`bun install` in this directory), and runs on any Node from 20.6.
import { execFileSync, spawnSync } from "node:child_process";
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const pkgDir = fileURLToPath(new URL("..", import.meta.url));
const repo = resolve(pkgDir, "..", "..", "..");
const fixtures = join(repo, "tests", "fixtures");

// Leaf tests per suite, as `bun test` counts them (205 with the two suites
// above). Keep in step with the suites.
const EXPECTED = {
  "api.test.ts": 23,
  "fixtures.test.ts": 15,
  "options.test.ts": 75,
  "validation.test.ts": 5,
  "lifecycle.test.ts": 1,
  "finalizers.test.ts": 3,
  "precedence.test.ts": 2,
  "contracts.test.ts": 11,
  "progress.test.ts": 18,
  "progress-lifecycle.test.ts": 5,
  "progress-mutation.test.ts": 43,
  "progress-cleanup-trap.test.ts": 3,
};
const NOT_MOVED = ["panic-probe.test.ts", "declarations.test.ts"];
const HELPERS = ["cleanup-trap.ts"]; // spawned by progress-cleanup-trap.test.ts

const args = process.argv.slice(2);
const option = (name) => {
  const i = args.indexOf(name);
  if (i < 0) return undefined;
  if (args[i + 1] === undefined || args[i + 1].startsWith("--")) {
    console.error(`node-suite: ${name} needs a value\nusage: node scripts/node-suite.mjs [--tarball file.tgz] [--work dir] [--keep]`);
    process.exit(2);
  }
  return args[i + 1];
};
const keep = args.includes("--keep");
const failures = [];
const check = (ok, message) => {
  if (!ok) failures.push(message);
};

// Every suite file is either run or named in NOT_MOVED: a new one cannot be
// forgotten.
const suites = readdirSync(join(pkgDir, "tests")).filter((f) => f.endsWith(".test.ts")).sort();
for (const suite of suites) {
  check(suite in EXPECTED || NOT_MOVED.includes(suite), `tests/${suite} is neither in EXPECTED nor in NOT_MOVED`);
}
for (const suite of Object.keys(EXPECTED)) check(suites.includes(suite), `EXPECTED names tests/${suite}, which does not exist`);

// What the suites and npm run with. NODE_OPTIONS (--require, --import) and
// NODE_PATH can load code from outside the installed package, and the suites
// read RASO_PACKAGE_DIST and RASO_NODE_SUITE_LOG, which this script sets
// itself; none may be inherited.
const cleanEnv = { ...process.env };
for (const name of ["NODE_OPTIONS", "NODE_PATH", "NODE_PRESERVE_SYMLINKS", "NODE_PRESERVE_SYMLINKS_MAIN", "RASO_PACKAGE_DIST", "RASO_NODE_SUITE_LOG"]) {
  if (cleanEnv[name] !== undefined) console.error(`node-suite: ignoring ${name}=${cleanEnv[name]} from the environment`);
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
const npm = (argv, cwd) => execFileSync("npm", argv, { cwd, env: npmEnv, encoding: "utf8" });

const target = join(repo, "target");
mkdirSync(target, { recursive: true });
const work = option("--work") ? resolve(option("--work")) : mkdtempSync(join(target, "node-suite-"));
mkdirSync(work, { recursive: true });
const removable = option("--work") === undefined;

let tarball = option("--tarball") ? resolve(option("--tarball")) : undefined;
if (!tarball) {
  const packed = Object.values(JSON.parse(npm(["pack", "--json", "--pack-destination", work], pkgDir)))[0];
  tarball = join(work, packed.filename);
}
check(existsSync(tarball), `no tarball at ${tarball}`);

// ---------------------------------------------------- the installed package
const app = join(work, "consumer");
mkdirSync(app, { recursive: true });
writeFileSync(join(app, "package.json"), JSON.stringify({ name: "consumer", private: true, type: "module" }));
if (failures.length === 0) npm(["install", "--no-package-lock", tarball], app);
const inst = join(app, "node_modules", "@mmacpherson", "raso");
const dist = join(inst, "dist");
check(existsSync(join(dist, "index.js")), "the installed package has no dist/index.js");

// -------------------------------------------------------------- transpile
const need = createRequire(join(pkgDir, "package.json"));
let ts;
let expectEntry;
try {
  ts = need("typescript");
  expectEntry = need.resolve("expect");
} catch (error) {
  failures.push(`typescript and expect must be installed (bun install in ${pkgDir}): ${error.message}`);
}

const suiteDir = join(app, "suite");
const shimDir = join(suiteDir, "shim");
const emitted = [];
if (failures.length === 0) {
  mkdirSync(join(suiteDir, "tests", "helpers"), { recursive: true });
  mkdirSync(shimDir, { recursive: true });
  for (const shim of ["bun-global.mjs", "bun-test.mjs"]) cpSync(join(pkgDir, "tests", "node", shim), join(shimDir, shim));
  // Jest's expect, from this checkout's devDependency.
  writeFileSync(
    join(shimDir, "expect.mjs"),
    `import jest from ${JSON.stringify(pathToFileURL(expectEntry).href)};\nexport const expect = jest.expect ?? jest.default?.expect ?? jest;\n`,
  );

  const sources = [
    ...Object.keys(EXPECTED).map((f) => ["tests", f]),
    ...HELPERS.map((f) => ["tests/helpers", f]),
  ];
  for (const [dir, file] of sources) {
    const source = readFileSync(join(pkgDir, dir, file), "utf8");
    const out = ts.transpileModule(source, {
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext, verbatimModuleSyntax: false },
      fileName: file,
    }).outputText;
    const outPath = join(suiteDir, dir, file.replace(/\.ts$/, ".js"));
    emitted.push({ path: outPath, text: out, source: join(dir, file) });
  }
}

// ---------------------------------------------------------------- rewrite
// Every quoted path in the emitted code: static and dynamic imports, and
// new URL("...", import.meta.url). (A URL resolved against another base, such
// as finalizers.test.ts's `new URL("index.js", base)`, is not a path of the
// suite and is left alone.)
const PATHS = [
  /(from\s+|import\(\s*)(["'])([^"']+)\2/g,
  /(new URL\(\s*)(["'])([^"']+)\2(?=\s*,\s*import\.meta\.url)/g,
];
const TEMPLATE = /(new URL\(\s*)`([^`$]*)((?:\$\{[^`]*)?)`(?=\s*,\s*import\.meta\.url)/g;
const toSpecifier = (from, target) => {
  const rel = relative(dirname(from), target).split(sep).join("/");
  return rel.startsWith(".") ? rel : `./${rel}`;
};
for (const file of emitted) {
  const shimGlobal = toSpecifier(file.path, join(shimDir, "bun-global.mjs"));
  const rewrite = (whole, lead, quote, spec) => {
    let next = spec;
    if (spec === "bun:test") next = toSpecifier(file.path, join(shimDir, "bun-test.mjs"));
    else if (/^(\.\.\/)+src\/index$/.test(spec)) next = "@mmacpherson/raso";
    else if (/^(\.\.\/)+src\//.test(spec)) {
      const rest = spec.replace(/^(\.\.\/)+src\//, "");
      next = toSpecifier(file.path, join(dist, rest === "" || rest.endsWith("/") || /\.\w+$/.test(rest) ? rest : `${rest}.js`));
    } else if (/^(\.\.\/)+tests\/fixtures\//.test(spec)) {
      next = toSpecifier(file.path, join(fixtures, spec.replace(/^(\.\.\/)+tests\/fixtures\//, "")));
    } else if (/^\.\/helpers\/[\w-]+\.ts$/.test(spec)) next = spec.replace(/\.ts$/, ".js");
    return `${lead}${quote}${next}${quote}`;
  };
  for (const pattern of PATHS) file.text = file.text.replace(pattern, rewrite);
  // new URL(`../../../../tests/fixtures/${path}`, import.meta.url): a template.
  file.text = file.text.replace(TEMPLATE, (whole, lead, prefix, rest) => {
    const rewritten = prefix.replace(/^(\.\.\/)+tests\/fixtures\//, toSpecifier(file.path, fixtures) + "/");
    return `${lead}\`${rewritten}${rest}\``;
  });
  // Every emitted file defines Bun before anything else runs, so a helper
  // process spawned by a suite has it too.
  file.text = `import ${JSON.stringify(shimGlobal)};\n${file.text}`;
}

// No path may leave the suite directory, the installed package or the
// repository's fixtures; no bare specifier but the package and node:.
const inside = (p, roots) => roots.some((r) => p === r || p.startsWith(r + sep));
const allowed = [suiteDir, inst, fixtures];
for (const file of emitted) {
  for (const match of PATHS.flatMap((pattern) => [...file.text.matchAll(pattern)])) {
    const spec = match[3];
    if (spec.startsWith("node:") || spec === "@mmacpherson/raso") continue;
    if (spec.startsWith(".")) {
      const resolved = resolve(dirname(file.path), spec);
      check(inside(resolved, allowed), `${file.source}: "${spec}" resolves outside the installed package and the suite: ${resolved}`);
    } else {
      check(false, `${file.source}: unexpected import "${spec}"`);
    }
  }
  for (const match of file.text.matchAll(TEMPLATE)) {
    const resolved = resolve(dirname(file.path), match[2]);
    check(inside(resolved, allowed), `${file.source}: a URL template starting "${match[2]}" resolves outside the installed package and the suite: ${resolved}`);
  }
  check(!file.text.includes("/src/"), `${file.source}: still mentions a src/ path`);
  check(!file.text.includes(pkgDir), `${file.source}: mentions this checkout's package directory`);
  check(!file.text.includes("bun:test"), `${file.source}: still imports bun:test`);
}
if (failures.length === 0) for (const file of emitted) writeFileSync(file.path, file.text);

// -------------------------------------------------------------------- run
const counts = {};
if (failures.length === 0) {
  const log = join(work, "leaf-tests.ndjson");
  writeFileSync(log, "");
  for (const suite of Object.keys(EXPECTED)) {
    const file = join(suiteDir, "tests", suite.replace(/\.ts$/, ".js"));
    const run = spawnSync(process.execPath, ["--test", file], {
      cwd: app,
      encoding: "utf8",
      env: { ...cleanEnv, RASO_PACKAGE_DIST: dist, RASO_NODE_SUITE_LOG: log },
    });
    check(run.status === 0, `${suite} failed under Node ${process.version}:\n${run.stdout}${run.stderr}`);
    const lines = readFileSync(log, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
    counts[suite] = lines.filter((l) => l.file === file && l.ok).length;
    check(counts[suite] === EXPECTED[suite], `${suite}: ${counts[suite]} tests passed under Node, expected ${EXPECTED[suite]}`);
  }
}

if (!keep && removable) rmSync(work, { recursive: true, force: true });
const total = Object.values(counts).reduce((a, b) => a + b, 0);
const expectedTotal = Object.values(EXPECTED).reduce((a, b) => a + b, 0);
if (failures.length > 0) {
  console.error(`node-suite: ${failures.length} failure(s) on Node ${process.version}\n- ${failures.join("\n- ")}`);
  process.exit(1);
}
console.log(
  `node-suite: ok on Node ${process.version}: ${total} tests in ${Object.keys(EXPECTED).length} suites passed against ${tarball.split(sep).pop()} (expected ${expectedTotal}; bun runs ${expectedTotal + 3}, the other 3 are ${NOT_MOVED.join(" and ")})`,
);
