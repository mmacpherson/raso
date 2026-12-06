// The packed package, as npm would publish it, tested without a registry:
//
//   node scripts/tarball-test.mjs [work-dir]     (after `bun run build`)
//
// 1. `npm pack` into a fresh work directory (default .tarball-test, ignored by
//    git), with npm offline and its registry pointed at a closed port, so
//    nothing reaches a registry.
// 2. The tarball holds exactly package.json, README.md, LICENSE and dist/;
//    LICENSE is the repository's; the package has no runtime dependencies;
//    the wasm is the release build, without the test-only panic probe; and
//    the sizes are within scripts/size-budget.json.
// 3. A clean project installs the tarball offline, runs every JavaScript
//    example in the packed README as written, and runs a consumer that checks
//    results. TypeScript (the package's own devDependency) then type-checks
//    the consumer and the README examples against the installed package,
//    under Node's and bundlers' module resolution, with and without
//    checking the package's own declarations.
import { execFileSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const pkgDir = fileURLToPath(new URL("..", import.meta.url));
const repoRoot = join(pkgDir, "..", "..", "..");
const work = process.argv[2] ?? join(pkgDir, ".tarball-test");
const failures = [];
const check = (ok, message) => {
  if (!ok) failures.push(message);
};

// npm, offline and unable to reach any registry even if it tried.
const npmEnv = {
  ...process.env,
  npm_config_offline: "true",
  npm_config_registry: "http://127.0.0.1:9/",
  npm_config_update_notifier: "false",
  npm_config_audit: "false",
  npm_config_fund: "false",
  npm_config_ignore_scripts: "true",
};
const npm = (args, cwd) => execFileSync("npm", args, { cwd, env: npmEnv, encoding: "utf8" });
const run = (cmd, args, cwd) => execFileSync(cmd, args, { cwd, encoding: "utf8", stdio: "pipe" });

rmSync(work, { recursive: true, force: true });
mkdirSync(work, { recursive: true });

// ------------------------------------------------------------------ pack
const packed = Object.values(JSON.parse(npm(["pack", "--json", "--pack-destination", work], pkgDir)))[0];
const tarball = join(work, packed.filename);
const pkg = JSON.parse(readFileSync(join(pkgDir, "package.json"), "utf8"));

function walk(dir) {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? walk(path) : [relative(pkgDir, path)];
  });
}
const expected = ["LICENSE", "README.md", "package.json", ...walk(join(pkgDir, "dist"))].sort();
const files = packed.files.map((f) => f.path).sort();
check(
  JSON.stringify(files) === JSON.stringify(expected),
  `tarball files differ from package.json, README.md, LICENSE and dist/:\n  packed: ${files.join(", ")}\n  expected: ${expected.join(", ")}`,
);
for (const required of ["dist/index.js", "dist/index.d.ts", "dist/wasm/raso.js", "dist/wasm/raso_bg.wasm"]) {
  check(files.includes(required), `tarball lacks ${required}`);
}
check(
  readFileSync(join(pkgDir, "LICENSE"), "utf8") === readFileSync(join(repoRoot, "LICENSE"), "utf8"),
  "bindings/wasm/js/LICENSE differs from the repository's LICENSE",
);
for (const field of ["dependencies", "peerDependencies", "optionalDependencies", "bundleDependencies", "bundledDependencies"]) {
  const value = pkg[field];
  check(value === undefined || Object.keys(value).length === 0, `package.json has ${field}; the package must have no runtime dependencies`);
}

// The release wasm: no test-only probe export, and nothing in the glue.
const wasmBytes = readFileSync(join(pkgDir, "dist", "wasm", "raso_bg.wasm"));
const wasmExports = WebAssembly.Module.exports(new WebAssembly.Module(wasmBytes)).map((e) => e.name);
check(!wasmExports.includes("panic_probe"), "the packed wasm exports panic_probe: it was built with the panic-probe feature");
check(!readFileSync(join(pkgDir, "dist", "wasm", "raso.js"), "utf8").includes("panic_probe"), "the packed glue mentions panic_probe");

// ----------------------------------------------------------- size budget
const budget = JSON.parse(readFileSync(join(pkgDir, "scripts", "size-budget.json"), "utf8"));
const sizes = { wasm: wasmBytes.length, tarball: packed.size, unpacked: packed.unpackedSize };
for (const [key, size] of Object.entries(sizes)) {
  const limit = budget.budget[key];
  check(typeof limit === "number" && size <= limit, `${key} is ${size} bytes, over its budget of ${limit} (scripts/size-budget.json)`);
}
console.log(
  `tarball-test: ${packed.filename}, ${files.length} files; ` +
    Object.entries(sizes)
      .map(([k, v]) => `${k} ${v} of ${budget.budget[k]} bytes (${((100 * v) / budget.budget[k]).toFixed(1)}%)`)
      .join(", "),
);

// ------------------------------------------------------ a clean consumer
const app = join(work, "consumer");
mkdirSync(app);
writeFileSync(join(app, "package.json"), JSON.stringify({ name: "consumer", private: true, type: "module" }, null, 2));
npm(["install", "--no-package-lock", tarball], app);
const installed = readdirSync(join(app, "node_modules")).filter((n) => !n.startsWith("."));
check(JSON.stringify(installed) === JSON.stringify(["@mmacpherson"]), `installing the tarball added ${installed.join(", ")}`);
check(
  JSON.stringify(readdirSync(join(app, "node_modules", "@mmacpherson"))) === JSON.stringify(["raso"]),
  "installing the tarball added more than @mmacpherson/raso",
);

// Every JavaScript example in the packed README, as written. The first
// loads the module itself; the others get it loaded, with sample data.
const readme = readFileSync(join(app, "node_modules", "@mmacpherson", "raso", "README.md"), "utf8");
const blocks = [...readme.matchAll(/```js\n([\s\S]*?)```/g)].map((m) => m[1]);
check(blocks.length >= 4, `the README has ${blocks.length} js examples`);
const prelude = `import { readFile as __readFile } from "node:fs/promises";
import { init as __init } from "@mmacpherson/raso";
await __init(await __readFile(new URL(import.meta.resolve("@mmacpherson/raso/raso_bg.wasm"))));
const points = Array.from({ length: 60 }, (_, i) => [(i % 3) * 4 + Math.sin(i), (i % 3) * 4 + Math.cos(i), (i % 5) * 0.1]);
const newPoints = points.slice(0, 5);
`;
const examples = blocks.map((code, i) => {
  const name = `readme-${i + 1}.mjs`;
  writeFileSync(join(app, name), (code.includes("await init(") ? "" : prelude) + code);
  return name;
});
for (const name of examples) {
  try {
    run(process.execPath, [name], app);
  } catch (error) {
    failures.push(`${name} failed:\n${error.stderr || error.message}`);
  }
}

// A consumer that checks results. The .ts is type-checked below; the .mjs
// beside it is the same code with its few type annotations removed, and runs.
const consumer = `import { readFile } from "node:fs/promises";
import {
  init,
  isPoisoned,
  isReady,
  KMeans,
  type Model,
  Pca,
  type Progress,
  RasoError,
  Umap,
  version,
} from "@mmacpherson/raso";

await init(await readFile(new URL(import.meta.resolve("@mmacpherson/raso/raso_bg.wasm"))));
const fail = (message: string): never => {
  throw new Error(message);
};
if (!isReady() || isPoisoned()) fail("not ready after init");
if (version() !== ${JSON.stringify(pkg.version)}) fail(\`version() is \${version()}\`);
const x = { data: new Float64Array(Array.from({ length: 40 * 3 }, (_, i) => Math.sin(i))), rows: 40, cols: 3 };
const pca = Pca.fit(x, { nComponents: 2 });
const scores = pca.transform(x);
if (scores.rows !== 40 || scores.cols !== 2) fail("PCA scores have the wrong shape");
const events: Progress[] = [];
const umap = Umap.fit(x, { nNeighbors: 5, nEpochs: 20, randomState: 0 }, { onProgress: (p) => void events.push(p) });
if (umap.nEpochsRun !== 20 || events.length === 0) fail("UMAP did not report its epochs");
const labels: Int32Array = KMeans.fitPredict(x, { nClusters: 3, randomState: 0n });
if (labels.length !== 40) fail("k-means labels have the wrong length");
try {
  Pca.fit({ data: new Float64Array(3), rows: 2, cols: 2 });
  fail("a bad shape was accepted");
} catch (error) {
  if (!(error instanceof RasoError) || error.code !== "InvalidShape") throw error;
}
const models: Model[] = [pca, umap];
for (const m of models) m.free();
if (!pca.disposed) fail("free() did not dispose");
console.log("consumer: ok");
`;
writeFileSync(join(app, "consumer.ts"), consumer);
// The runnable copy: the same source with the type-only syntax removed.
writeFileSync(
  join(app, "consumer.mjs"),
  consumer
    .replace(/^  type \w+,\n/gm, "")
    .replace(/const events: Progress\[\] = \[\];/, "const events = [];")
    .replace(/const fail = \(message: string\): never =>/, "const fail = (message) =>")
    .replace(/const labels: Int32Array =/, "const labels =")
    .replace(/const models: Model\[\] =/, "const models ="),
);
try {
  const out = run(process.execPath, ["consumer.mjs"], app);
  check(out.includes("consumer: ok"), `consumer.mjs printed: ${out}`);
} catch (error) {
  failures.push(`consumer.mjs failed:\n${error.stderr || error.message}`);
}

// Type checks. TypeScript is the package's devDependency; Node's own types
// are not installed (that would need a registry), so a two-line shim
// declares the one Node API the examples use.
writeFileSync(
  join(app, "node-shim.d.ts"),
  `declare module "node:fs/promises" { export function readFile(path: URL): Promise<Uint8Array>; }
interface ImportMeta { resolve(specifier: string): string; }
`,
);
const tsc = join(pkgDir, "node_modules", "typescript", "bin", "tsc");
const base = { strict: true, noEmit: true, target: "es2022", allowJs: true, checkJs: true, types: [] };
// Two consumer settings: the common one (skipLibCheck, plain ES2022), and a
// strict one that also checks the package's declarations, which name
// Symbol.dispose and so need the esnext.disposable lib (see the README).
const settings = [
  ["default", { lib: ["es2022", "dom"], skipLibCheck: true }],
  ["strict", { lib: ["es2022", "dom", "esnext.disposable"], skipLibCheck: false }],
];
const resolutions = [
  ["node", { module: "nodenext", moduleResolution: "nodenext" }],
  ["bundler", { module: "esnext", moduleResolution: "bundler" }],
];
for (const [setting, libs] of settings) {
  for (const [label, resolution] of resolutions) {
    const config = `tsconfig.${setting}.${label}.json`;
    writeFileSync(
      join(app, config),
      JSON.stringify(
        { compilerOptions: { ...base, ...libs, ...resolution }, include: ["consumer.ts", "node-shim.d.ts", ...examples] },
        null,
        2,
      ),
    );
    try {
      run(process.execPath, [tsc, "-p", config], app);
    } catch (error) {
      failures.push(`tsc (${setting}, ${label} resolution) failed:\n${error.stdout || error.message}`);
    }
  }
}

if (failures.length > 0) {
  console.error(`tarball-test: ${failures.length} failure(s)\n- ${failures.join("\n- ")}`);
  process.exit(1);
}
console.log(`tarball-test: ok (${examples.length} README examples, consumer, tsc in ${settings.length * resolutions.length} settings)`);
