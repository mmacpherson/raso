// The part of Bun's global that the suites use, for node-suite.mjs: Bun.file()
// with arrayBuffer()/json()/text(), and Bun.spawnSync() with exitCode, stdout
// and stderr. Imported first by every emitted test and helper, so a helper
// process spawned with process.execPath has it too.
import { spawnSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

// Node loads its fetch implementation (undici) the first time `fetch`,
// `Request` or `Response` is touched, and undici creates FinalizationRegistry
// objects when it loads. The package's glue touches `Response` during init,
// which would happen after finalizers.test.ts has replaced
// FinalizationRegistry with a recorder and so be counted as a package
// registry. Touching them here, before any suite runs, keeps the recorder to
// registries the package itself creates.
void [globalThis.fetch, globalThis.Request, globalThis.Response];

const path = (where) => (where instanceof URL ? fileURLToPath(where) : String(where));

globalThis.Bun ??= {
  file(where) {
    const file = path(where);
    return {
      async arrayBuffer() {
        const bytes = await readFile(file);
        return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      },
      text: () => readFile(file, "utf8"),
      json: async () => JSON.parse(await readFile(file, "utf8")),
    };
  },
  spawnSync(command, options = {}) {
    const [program, ...args] = command;
    const result = spawnSync(program, args, { stdio: ["ignore", "pipe", "pipe"], ...options });
    return { exitCode: result.status, stdout: result.stdout, stderr: result.stderr, success: result.status === 0 };
  },
};
