// One worker at a time: starting a job or cancelling terminates the previous
// worker, and nothing it sends afterwards is delivered.

export interface WorkerLike<Request, Reply> {
  postMessage(request: Request): void;
  terminate(): void;
  onmessage: ((event: MessageEvent<Reply>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  onmessageerror: ((event: MessageEvent) => void) | null;
}

export interface JobHandlers<Reply> {
  /** Return true when the reply ends the job. */
  reply(reply: Reply): boolean;
  /** The worker died or could not be reached; the job is over. */
  failed(message: string): void;
}

export function jobSlot<Request, Reply>(
  create: () => WorkerLike<Request, Reply>,
) {
  let current: WorkerLike<Request, Reply> | undefined;
  function cancel() {
    current?.terminate();
    current = undefined;
  }
  function start(request: Request, handlers: JobHandlers<Reply>) {
    cancel();
    try {
      const worker = create();
      current = worker;
      const fail = (message: string) => {
        if (current !== worker) return;
        cancel();
        handlers.failed(message);
      };
      worker.onmessage = ({ data }) => {
        if (current !== worker) return;
        if (handlers.reply(data) && current === worker) cancel();
      };
      worker.onerror = (e) =>
        fail(
          e.message ||
            "The run ran out of resources. Try fewer rows or columns.",
        );
      worker.onmessageerror = () =>
        fail("Could not read the result. Try a smaller table.");
      worker.postMessage(request);
    } catch (e) {
      cancel();
      handlers.failed(String(e));
    }
  }
  /** Whether a job is in flight. */
  const active = () => current !== undefined;
  return { start, cancel, active };
}
