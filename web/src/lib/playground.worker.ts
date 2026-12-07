import { estimateRun, needsEstimate } from "./estimate";
import { parseFile, prepare, type Table, type Selection } from "./table";
import { runPlayground, type RunConfig, type RunResult } from "./playground";
import { init, type Progress } from "@mmacpherson/raso";
import wasmUrl from "@mmacpherson/raso/raso_bg.wasm?url";
import { createBackend, createProbeBackend } from "./backend";
import { throttled } from "./fitprogress";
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
  | { kind: "progress" | "error"; message: string }
  /** A fit's progress during the run, throttled; `stage` names the fit. */
  | { kind: "fit"; stage: string; progress: Progress };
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
    // Observed by the page only during the real run.
    let observe: ((progress: Progress) => void) | undefined;
    const wasm = createBackend(() => (observe ? { onProgress: observe } : undefined));
    // The timing probes report progress too, to nobody: the real fit does, and a
    // fit with progress reporting takes longer than one without (the eigensolver
    // reports about 13,000 times on 1,000 points, each a call out of
    // WebAssembly; in Bun, 51 s against 25 s), so a probe without it measures a
    // fit nobody runs.
    const probing = createProbeBackend();
    // Before a slow run too: the probes are also the warm-up that lets the fit
    // use optimized code, which the estimate assumes.
    if (needsEstimate(input.nSamples, event.data.config)) {
      self.postMessage({ kind: "progress", message: "Timing a sample…" });
      self.postMessage({
        kind: "estimate",
        ms: estimateRun(input, event.data.config, probing),
      });
    } else if (event.data.kind === "estimate")
      self.postMessage({ kind: "estimate", ms: 0 });
    if (event.data.kind === "estimate") return;
    let stage = "";
    const result = runPlayground(input, event.data.config, wasm, (message) => {
      stage = message;
      // A fresh throttle per stage, so each fit's first events are posted.
      observe = throttled((progress) => self.postMessage({ kind: "fit", stage, progress }));
      self.postMessage({ kind: "progress", message });
    });
    self.postMessage({ kind: "result", result });
  } catch (error) {
    self.postMessage({
      kind: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
