import { estimateRun, needsEstimate } from "./estimate";
import { parseFile, prepare, type Table, type Selection } from "./table";
import { runPlayground, type RunConfig, type RunResult } from "./playground";
import { init } from "@mmacpherson/raso";
import wasmUrl from "@mmacpherson/raso/raso_bg.wasm?url";
import { createBackend } from "./backend";
export type Request =
  | { kind: "parse"; file: File }
  | {
      kind: "run" | "estimate";
      table: Table;
      selection: Selection;
      config: RunConfig;
    };
export type Reply =
  | { kind: "table"; table: Table }
  | { kind: "result"; result: RunResult }
  | { kind: "estimate"; ms: number | null }
  | { kind: "progress" | "error"; message: string };
export type Completed = Extract<Reply, { kind: "table" | "result" }>;
self.onmessage = async (event: MessageEvent<Request>) => {
  try {
    if (event.data.kind === "parse") {
      self.postMessage({
        kind: "table",
        table: await parseFile(event.data.file),
      });
      return;
    }
    self.postMessage({ kind: "progress", message: "Preparing rows…" });
    const input = prepare(event.data.table, event.data.selection);
    await init(wasmUrl);
    const wasm = createBackend();
    // Before a slow run too: the probes are also the warm-up that lets the fit
    // use optimized code, which the estimate assumes.
    if (needsEstimate(input.nSamples, event.data.config)) {
      self.postMessage({ kind: "progress", message: "Timing a sample…" });
      self.postMessage({
        kind: "estimate",
        ms: estimateRun(input, event.data.config, wasm),
      });
    } else if (event.data.kind === "estimate")
      self.postMessage({ kind: "estimate", ms: 0 });
    if (event.data.kind === "estimate") return;
    const result = runPlayground(input, event.data.config, wasm, (message) =>
      self.postMessage({ kind: "progress", message }),
    );
    self.postMessage({ kind: "result", result });
  } catch (error) {
    self.postMessage({
      kind: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
