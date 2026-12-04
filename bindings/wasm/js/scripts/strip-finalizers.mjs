// Remove wasm-bindgen's FinalizationRegistry from the generated glue.
//
// The generated classes register each handle with a registry whose callback
// calls the Rust destructor directly, with no way to consult the package's
// poison state. After a trap that would enter the trapped instance. The
// package's Model class owns cleanup instead (src/model.ts), and checks the
// poison state when each callback runs. This rewrite replaces every generated
// registry with an inert one and fails the build if the glue's shape changes.
import { readFileSync, writeFileSync } from "node:fs";

const path = new URL("../src/wasm/raso.js", import.meta.url);
const source = readFileSync(path, "utf8");
const pattern =
  /const (\w+)Finalization = \(typeof FinalizationRegistry === 'undefined'\)\s*\? \{ register: \(\) => \{\}, unregister: \(\) => \{\} \}\s*: new FinalizationRegistry\(ptr => wasm\.__wbg_\w+_free\(ptr(?: >>> 0)?, 1\)\);/g;
const classes = (source.match(/^export class \w+ \{/gm) ?? []).length;
let replaced = 0;
const output = source.replace(pattern, (_, name) => {
  replaced++;
  return `const ${name}Finalization = { register: () => {}, unregister: () => {} };`;
});
const inert = (output.match(/^const \w+Finalization = \{ register: \(\) => \{\}, unregister: \(\) => \{\} \};$/gm) ?? [])
  .length;
if (classes === 0 || inert !== classes || output.includes("FinalizationRegistry")) {
  console.error(
    `strip-finalizers: replaced ${replaced} registries for ${classes} classes; ` +
      "the generated glue changed shape, so update this script",
  );
  process.exit(1);
}
writeFileSync(path, output);
console.log(`strip-finalizers: ${classes} classes, ${replaced} generated finalizers removed now, none left`);
