<script lang="ts">
  import { onMount, untrack } from "svelte";
  import {
    Upload,
    Play,
    Square,
    ArrowUpRight,
    ChartScatter,
    ChevronRight,
    Code2,
    Package,
    Sun,
    Moon,
    Monitor,
  } from "@lucide/svelte";
  import { NEXT, setChoice, theme } from "./lib/theme.svelte";
  import { DATASETS, type Dataset } from "./lib/datasets";
  import { makeTable, prepare, type Table, type Selection } from "./lib/table";
  import { METHODS } from "./lib/projection";
  import { CLUSTER_METHODS } from "./lib/clustering";
  import {
    needsEstimate,
    describeDuration,
    describeProgress,
    PROBE_DEADLINE_MS,
    WORTH_SHOWING_MS,
    unestimated,
  } from "./lib/estimate";
  import { jobSlot } from "./lib/job";
  import { describeFit, FitTracker, type FitView } from "./lib/fitprogress";
  import {
    defaultProjection,
    defaultClustering,
    sizeAdvisory,
    clusters,
    type Mode,
    type ProjectionConfig,
    type Coloring,
    type RunResult,
    type RunConfig,
  } from "./lib/playground";
  import type { Request, Reply, Completed } from "./lib/playground.worker";
  import ProjectionControls from "./lib/components/ProjectionControls.svelte";
  import ClusterControls from "./lib/components/ClusterControls.svelte";
  import Scatter from "./lib/components/Scatter.svelte";
  import Legend from "./lib/components/Legend.svelte";
  import { presetFor, projectionOf, clusteringOf, matchesPreset, PRESETS } from "./lib/presets";
  import { effectiveClustering, effectiveProjection, effectiveSelection } from "./lib/effective";
  import {
    AUTO_RUN_DELAY_MS,
    decide,
    mayAutoRun,
    needsRunButton,
    supersedes,
    type Ended,
  } from "./lib/autorun";
  import { projectionSummary } from "./lib/summary";
  import {
    columnReport,
    columnSpreads,
    constantColumns,
    dominatingColumns,
    incompleteRows,
    prepareForGuidance,
    round2,
    suggestRadius,
  } from "./lib/guidance";
  import { configProblem } from "./lib/validate";
  import {
    readColours,
    truthColours,
    truthLegend,
    truthName,
    truthOptionLabel,
  } from "./lib/colouring";
  function builtIn(d: Dataset): Table {
    return makeTable(
      d.label,
      [
        ...Array.from({ length: d.nFeatures }, (_, j) => `Feature ${j + 1}`),
        "ID",
      ],
      Array.from({ length: d.nSamples }, (_, i) => [
        ...d.data.slice(i * d.nFeatures, (i + 1) * d.nFeatures),
        `Point ${i + 1}`,
      ]),
    );
  }
  let table = $state<Table>(builtIn(DATASETS[0])),
    revision = $state(0);
  let uploaded = $state<Table | null>(null),
    source = $state(DATASETS[0].id);
  let selected = $state<number[]>(
      Array.from({ length: DATASETS[0].nFeatures }, (_, i) => i),
    ),
    label = $state<number | null>(DATASETS[0].nFeatures);
  let standardize = $state(false),
    subsample = $state(false),
    sampleSize = $state(1000),
    sampleSeed = $state(42);
  let mode = $state<Mode>("single");
  const opening = presetFor(DATASETS[0].id);
  let a = $state<ProjectionConfig>(projectionOf(opening.a)),
    b = $state<ProjectionConfig>(projectionOf(opening.b));
  let coloring = $state<Coloring>(opening.coloring),
    clustering = $state(clusteringOf(opening));
  let result = $state<RunResult | null>(null),
    error = $state<string | null>(null),
    busy = $state(false),
    status = $state("Ready"),
    highlighted = $state<number | null>(null),
    dragging = $state(false),
    acceptedLarge = $state(false);
  const newWorker = () =>
    new Worker(new URL("./lib/playground.worker.ts", import.meta.url), {
      type: "module",
    });
  const job = jobSlot<Request, Reply>(newWorker);
  const probe = jobSlot<Request, Reply>(newWorker);
  // A job that starts cancels the idle probe, and the probe effect depends only on the
  // settings; so when a job ends having cut a probe short, this tells the effect to look
  // again, and the settings that still have no estimate get their probe.
  let probeCut = false,
    probeRetry = $state(0);
  // The probe's deadline: it lives and dies with the probe, whatever cancels the probe.
  let giveUp: ReturnType<typeof setTimeout> | undefined;
  function cancelProbe() {
    clearTimeout(giveUp);
    probe.cancel();
  }
  // The estimate belongs to one combination of data and settings.
  let estimate = $state<{ key: string; ms: number | null; expired?: boolean } | null>(null),
    runningSince = $state<number | null>(null),
    now = $state(0);
  // The fit in progress, from the worker's throttled events.
  let tracker = new FitTracker(),
    fitView = $state<FitView | null>(null);
  let resultProjectionKey = $state(""),
    resultGroupingKey = $state("");
  // What a run uses is the settings in view: a value the visitor cannot see (an
  // option of a method not chosen, the sample seed while sampling is off) is
  // neither validated nor sent, so it can neither fail a fit nor mark a result stale.
  const config = $derived<RunConfig>({
    mode,
    a: effectiveProjection(a),
    b: effectiveProjection(b),
    coloring,
    clustering: effectiveClustering(coloring, clustering),
  });
  const selection = $derived<Selection>(
    effectiveSelection({ features: selected, label, standardize, subsample, sampleSize, sampleSeed }),
  );
  const key = $derived(
    JSON.stringify({ source, revision, selection, config }),
  );
  // The built-in dataset on show, if any: its truth can colour the points.
  const dataset = $derived(
    source === "uploaded"
      ? null
      : (DATASETS.find((d) => d.id === source) ?? null),
  );
  // A result stays valid for any plain colouring (none, or the dataset's truth);
  // only a clustering needs its own fit.
  const projectionKey = $derived(
    JSON.stringify({ source, revision, selection, mode, a: config.a, b: mode === "compare" ? config.b : null }),
  );
  const groupingKey = $derived(
    clusters(coloring) ? JSON.stringify({ coloring, clustering: config.clustering }) : "",
  );
  const wanted = $derived(projectionKey + "|" + groupingKey);
  const advisory = $derived(
    sizeAdvisory(
      Math.min(table.rows.length, subsample ? sampleSize : table.rows.length),
      selected.length,
      config,
    ),
  );
  // The line about what to look for holds only while the view is set up as the preset.
  const expectation = $derived.by(() => {
    const preset = dataset ? PRESETS[dataset.id] : undefined;
    if (!preset || !dataset || !result || stale) return null;
    const view = {
      mode,
      a,
      b,
      coloring,
      clustering,
      preparation: {
        standardize,
        subsample,
        allFeatures: selected.length === dataset.nFeatures,
      },
    };
    return matchesPreset(preset, view)
      ? preset.expect +
          (mode === "compare" && preset.alsoCompare ? ` ${preset.alsoCompare}` : "")
      : null;
  });
  // What a clustering found, in words: a plot that is all one color looks like
  // coloring is off, and gray points are easy to miss.
  const groupingNote = $derived.by(() => {
    if (!result || !clusters(coloring) || stale) return null;
    const method = CLUSTER_METHODS.find((m) => m.id === coloring)!;
    const noise = result.labels.filter((l) => l < 0).length;
    const groups = new Set(result.labels.filter((l) => l >= 0)).size;
    const radius = coloring === "dbscan" ? ` With radius ${clustering.eps}` : "";
    if (groups === 0)
      return `${method.label} found no groups: every point is noise (gray).${
        radius ? `${radius}, no point has ${clustering.minSamples} others within reach. Try a larger radius.` : ""
      }`;
    if (groups === 1 && noise === 0)
      return `${method.label} found 1 group: every point is in it, so all points have one color.${
        radius ? `${radius}, every point is within reach of another. Try a smaller radius.` : ""
      }`;
    return `${method.label} found ${groups} groups${noise ? ` and ${noise} noise points (gray)` : ""}.`;
  });
  const stale = $derived(
    result !== null &&
      (resultProjectionKey !== projectionKey ||
        (clusters(coloring) && resultGroupingKey !== groupingKey)),
  );
  // What the points show: one color, the dataset's truth, or the fitted clusters.
  const shown = $derived.by(() => {
    if (!result) return null;
    if (coloring === "truth" && dataset)
      return {
        labels: Array<number>(result.input.nSamples).fill(0),
        // The plot's colors are the theme's, read when the theme changes.
        colors: (void theme.resolved, truthColours(dataset, result.input.sourceRows, readColours())),
        legend: truthLegend(dataset),
      };
    if (!clusters(coloring))
      return {
        labels: Array<number>(result.input.nSamples).fill(0),
        colors: undefined,
        legend: null,
      };
    return { labels: result.labels, colors: undefined, legend: null };
  });
  const rowsToFit = $derived(
    Math.min(table.rows.length, subsample ? sampleSize : table.rows.length),
  );
  const problem = $derived(
    configProblem(config, { subsample, sampleSize, sampleSeed }),
  );
  // The estimate belongs to what is computed (rows, columns, methods and their
  // settings, the clustering when one is fitted), not to the coloring.
  const estimateMs = $derived(estimate?.key === wanted ? estimate.ms : null);
  const estimateShown = $derived(
    estimateMs !== null && estimateMs >= WORTH_SHOWING_MS,
  );
  const estimating = $derived(
    needsEstimate(rowsToFit, config) &&
      !problem &&
      estimate?.key !== wanted,
  );
  // Whether a change can run by itself, and what is wrong if it cannot.
  const decision = $derived(
    decide({
      rows: rowsToFit,
      config,
      estimateMs,
      estimating,
      advisory: Boolean(advisory),
    }),
  );
  // The last run started, and how it ended: a cancelled or failed one is retried
  // only by the Run button, and a running one is stopped if its settings change.
  let attempt = $state<{ key: string; ended: Ended } | null>(null);
  let job_ = $state<{ kind: "run" | "parse"; projection: string; grouping: string } | null>(null);
  const waiting = $derived(result === null || stale);
  const needsButton = $derived(
    needsRunButton({
      action: decision.action,
      waiting,
      wanted,
      attemptKey: attempt?.key ?? null,
      attemptEnded: attempt?.ended ?? null,
    }),
  );
  const parsing = $derived(busy && job_?.kind === "parse");
  // The first line of the progress slot: the elapsed time and estimate while a fit
  // runs, otherwise what is known about the time of the next one. One line, always.
  const slotEstimate = $derived(
    runningSince === null && !estimating && estimateShown && !needsButton && !unestimated(rowsToFit, config),
  );
  const slotLine = $derived.by(() => {
    if (runningSince !== null)
      return now - runningSince >= 1000
        ? describeProgress(
            now - runningSince,
            estimateMs,
            unestimated(rowsToFit, config) ? (coloring === "gmm" ? "the Gaussian mixture" : "k-means") : null,
          )
        : "";
    if (unestimated(rowsToFit, config))
      return `No time estimate for ${coloring === "gmm" ? "the Gaussian mixture" : "k-means"}: it depends on how soon the fit converges.`;
    if (estimating) return "Timing a sample of rows to estimate the fitting time…";
    if (estimateShown && !needsButton) return `Estimated fitting time on this machine: ${describeDuration(estimateMs!)}.`;
    return "";
  });
  // A fit is running that still computes what is wanted (a recoloring since it
  // started does not change that): do not start another.
  const compatibleRunning = $derived(
    busy &&
      job_?.kind === "run" &&
      !supersedes(job_, { projection: projectionKey, grouping: groupingKey, clustered: clusters(coloring) }),
  );
  // One line for the state of the page, in the order of what matters.
  const statusLine = $derived.by(() => {
    if (busy) return status;
    if (problem) return problem;
    const mine = waiting && attempt?.key === wanted;
    if (mine && attempt?.ended === "cancelled") return "Cancelled. Run to try again.";
    if (mine && attempt?.ended === "failed") return "That run did not finish. Run to try again.";
    if (stale) return needsButton ? "Settings changed. Run to update the view." : "Updating…";
    // The result on the page is for these settings.
    return result ? "Finished" : status;
  });
  // What a file the visitor opened gets: which columns are used, how many rows
  // are left out, whether one column would dominate, and a DBSCAN radius.
  const own = $derived(source === "uploaded");
  const columnNotes = $derived(own ? columnReport(table, selected, label) : null);
  const incomplete = $derived(own ? incompleteRows(table, selected) : null);
  // The rows a fit uses (complete rows, after any sampling), before standardizing:
  // what is said about spread and constant columns is about these, not about each
  // column's own numbers.
  const preparation = $derived(
    own ? prepareForGuidance(table, { ...selection, standardize: false }) : null,
  );
  const usedRows = $derived(preparation?.kind === "ok" ? preparation.rows : null);
  const spreads = $derived(
    usedRows
      ? columnSpreads(usedRows.data, usedRows.nSamples, usedRows.nFeatures, usedRows.featureNames)
      : [],
  );
  const constants = $derived(constantColumns(spreads));
  const dominating = $derived(!standardize ? dominatingColumns(spreads) : null);
  // DBSCAN's radius, for the rows and the standardization the fit will use and
  // the distance it is set to.
  const suggestedEps = $derived.by(() => {
    if (coloring !== "dbscan" || !selected.length) return null;
    try {
      const p = prepare(table, selection);
      const metric = clustering.metric as "euclidean" | "manhattan" | "cosine";
      return suggestRadius(p.data, p.nSamples, p.nFeatures, clustering.minSamples, metric);
    } catch {
      return null;
    }
  });
  let sheetOpen = $state(false);
  let sheetToggle = $state<HTMLButtonElement>();
  // What the closed sheet says: the method, the data, and the settings in one line.
  const sheetTitle = $derived(
    `${METHODS.find((m) => m.id === a.method)?.label}${mode === "compare" ? ` and ${METHODS.find((m) => m.id === b.method)?.label}` : ""} · ${table.name}`,
  );
  const sheetSummary = $derived(
    problem ??
      (projectionSummary(a.method, a.options) || "no settings") +
        (busy ? " · fitting…" : stale && needsButton ? " · run to update" : ""),
  );
  const title = $derived.by(() => {
    if (!result) return "";
    const name = (m: string) => METHODS.find((x) => x.id === m)?.label ?? m;
    return result.b
      ? `${name(result.a.method)} and ${name(result.b.method)} of ${table.name}`
      : `${name(result.a.method)} of ${table.name}`;
  });
  const subtitle = $derived.by(() => {
    if (!result) return "";
    const own = result.config.a.options;
    const parts = [
      `${result.input.nSamples.toLocaleString()} points`,
      `fitted in ${describeFitted(result.a.elapsedMs + (result.b?.elapsedMs ?? 0))}`,
    ];
    if (["umap", "tsne", "pacmap"].includes(result.a.method) && !result.b)
      parts.push(`seed ${own.seed}`);
    return parts.join(" · ");
  });
  const describeFitted = (ms: number) =>
    ms < 1000 ? `${ms.toFixed(ms < 10 ? 1 : 0)} ms` : `${(ms / 1000).toFixed(1)} s`;
  // Time a sample of the selected rows shortly after the settings settle.
  $effect(() => {
    const forKey = wanted;
    void probeRetry;
    // Nothing to time for settings that cannot run, a result that is current, or a
    // fit that is already running for what is wanted.
    if (problem || (result !== null && !stale) || compatibleRunning) return;
    if (!untrack(() => needsEstimate(rowsToFit, config))) return;
    // Already timed (a job that cut the probe short has ended, but the estimate came). A
    // "none" that only the deadline recorded does not count: the probe is tried again.
    if (untrack(() => estimate?.key === forKey && !estimate.expired)) return;
    const timer = setTimeout(() => {
      let answered = false;
      const done = (ms: number | null) => {
        answered = true;
        clearTimeout(giveUp);
        estimate = { key: forKey, ms };
      };
      // No answer in time: ask without a time, and let a late answer fill it in.
      giveUp = setTimeout(() => {
        if (!answered) estimate = { key: forKey, ms: null, expired: true };
      }, PROBE_DEADLINE_MS);
      probe.start(
        {
          kind: "estimate",
          table: $state.snapshot(table),
          selection: $state.snapshot(selection),
          config: $state.snapshot(config),
        },
        {
          reply(message) {
            if (message.kind === "estimate") done(message.ms);
            else if (message.kind === "error") done(null);
            else return false;
            return true;
          },
          failed: () => done(null),
        },
      );
    }, 300);
    return () => {
      clearTimeout(timer);
      cancelProbe();
    };
  });
  $effect(() => {
    if (runningSince === null) return;
    const tick = setInterval(() => {
      now = performance.now();
      fitView = tracker.view(now);
    }, 250);
    return () => clearInterval(tick);
  });
  $effect(() => {
    key;
    acceptedLarge = false;
  });
  function stop(message = "Cancelled. Change settings or run again.") {
    job.cancel();
    if (probeCut) {
      probeCut = false;
      probeRetry++;
    }
    job_ = null;
    busy = false;
    runningSince = null;
    tracker = new FitTracker();
    fitView = null;
    status = message;
  }
  // Cancel, asked for by the visitor: the run for these settings can be retried.
  function cancelRun() {
    // The visitor cancels what is wanted now, which a compatible fit was serving.
    if (attempt?.ended === "running") attempt = { key: wanted, ended: "cancelled" };
    stop();
  }
  function setTable(next: Table) {
    table = next;
    revision++;
    selected = next.numeric.flatMap((yes, i) => (yes ? [i] : []));
    label = next.columns.findIndex((_, i) => !next.numeric[i]);
    if (label === -1) label = null;
    // Own data may have columns in different units; the built-in ones share a scale.
    standardize = source === "uploaded";
    subsample = false;
    // An uploaded table has no truth to color by.
    if (coloring === "truth" && source === "uploaded") coloring = "none";
    result = null;
    error = null;
    highlighted = null;
  }
  // A built-in dataset opens with the methods and coloring that show its
  // structure; any other table opens with the generic pair.
  function applyPreset(datasetId: string | null) {
    const preset = presetFor(datasetId);
    a = projectionOf(preset.a);
    b = projectionOf(preset.b);
    coloring = preset.coloring;
    clustering = clusteringOf(preset);
  }
  function changeSource() {
    stop("Ready");
    applyPreset(source === "uploaded" ? null : source);
    setTable(
      source === "uploaded"
        ? uploaded!
        : builtIn(DATASETS.find((d) => d.id === source)!),
    );
  }
  function start(
    request: Request,
    onComplete: (message: Completed) => void,
    requestKey = wanted,
  ) {
    stop();
    job_ = {
      kind: request.kind === "parse" ? "parse" : "run",
      projection: projectionKey,
      grouping: groupingKey,
    };
    busy = true;
    error = null;
    status = request.kind === "parse" ? "Reading file…" : "Preparing rows…";
    if (request.kind === "run") runningSince = now = performance.now();
    // The run times its own sample, so an idle probe would only compete.
    if (probe.active()) probeCut = true;
    cancelProbe();
    const failed = (message: string) => {
      const ending = attempt?.ended === "running" ? attempt.key : null;
      stop("Could not finish.");
      error = message;
      if (ending !== null) attempt = { key: ending, ended: "failed" };
    };
    job.start(request, {
      reply(message) {
        if (message.kind === "estimate") {
          // The estimate shown beforehand stays if there is one.
          if (estimate?.key !== requestKey) estimate = { key: requestKey, ms: message.ms };
          runningSince = now = performance.now();
          return false;
        }
        if (message.kind === "progress") {
          status = message.message;
          return false;
        }
        if (message.kind === "fit") {
          const at = performance.now();
          tracker.update(message.stage, message.progress, at);
          fitView = tracker.view(at);
          return false;
        }
        if (message.kind === "error") failed(message.message);
        else if (message.kind === "table" || message.kind === "result") {
          stop("Ready");
          onComplete(message);
        }
        return true;
      },
      failed,
    });
  }
  function upload(file?: File) {
    if (!file) return;
    start({ kind: "parse", file }, (message) => {
      if (message.kind !== "table") return;
      uploaded = message.table;
      source = "uploaded";
      applyPreset(null);
      setTable(message.table);
      status = `Loaded ${table.name}. Choose features, then run.`;
    });
  }
  function drop(event: DragEvent) {
    event.preventDefault();
    dragging = false;
    if (busy) return;
    const files = event.dataTransfer?.files;
    if (files?.length !== 1) {
      error = "Choose one CSV or Parquet file at a time.";
      return;
    }
    upload(files[0]);
  }
  function run() {
    if (advisory && !acceptedLarge) return;
    // A run would end the read of a file and fit the table it replaces.
    if (parsing || problem) return;
    const runProjectionKey = projectionKey,
      runGroupingKey = groupingKey,
      runWanted = wanted,
      runKey = wanted;
    attempt = { key: runWanted, ended: "running" };
    highlighted = null;
    start(
      {
        kind: "run",
        table: $state.snapshot(table),
        selection: $state.snapshot(selection),
        config: $state.snapshot(config),
      },
      (message) => {
        if (message.kind !== "result") return;
        result = message.result;
        resultProjectionKey = runProjectionKey;
        resultGroupingKey = runGroupingKey;
        status = "Finished";
        attempt = { key: runWanted, ended: "finished" };
      },
      runKey,
    );
  }
  function toggleColumn(index: number, checked: boolean) {
    selected = checked
      ? [...selected, index].sort((x, y) => x - y)
      : selected.filter((i) => i !== index);
  }
  function changeLabel() {
    if (label !== null) selected = selected.filter((i) => i !== label);
  }
  // An error belongs to the settings that caused it; changing them clears it.
  $effect(() => {
    wanted;
    untrack(() => {
      if (error && !busy) error = null;
    });
  });
  // A change runs by itself once the typing has paused, if the settings are valid
  // and the fit is fast; otherwise the Run button is shown.
  $effect(() => {
    const ok = mayAutoRun({
      problem,
      action: decision.action,
      waiting,
      parsing,
      hasFeatures: selected.length > 0,
      attemptKey: attempt?.key ?? null,
      wanted,
      compatibleRunning,
    });
    if (!ok) return;
    const timer = setTimeout(() => untrack(run), AUTO_RUN_DELAY_MS);
    return () => clearTimeout(timer);
  });
  // A fit that was started for settings that no longer apply is stopped at once,
  // whether or not another starts: the new settings may be invalid, need the Run
  // button, or already be on the page.
  $effect(() => {
    const now = { projection: projectionKey, grouping: groupingKey, clustered: clusters(coloring) };
    untrack(() => {
      if (busy && job_?.kind === "run" && supersedes(job_, now)) {
        attempt = null;
        stop();
        status = waiting ? "Settings changed." : "Finished";
      }
    });
  });
  onMount(() => {
    run();
    return () => job.cancel();
  });
</script>

<svelte:window
  onkeydown={(event) => {
    // Escape closes the phone sheet and returns focus to its toggle.
    if (event.key === "Escape" && sheetOpen) {
      sheetOpen = false;
      sheetToggle?.focus();
    }
  }}
/>
<svelte:head
  ><title>raso — high dimensions, low profile.</title><meta
    name="description"
    content="Pure-Rust linear and nonlinear projections and clustering — running 100% in your browser."
  /></svelte:head
>
<div class="app">
  <header class="topbar">
    <div class="brand">
      <svg
        xmlns="http://www.w3.org/2000/svg"
        width="22"
        height="22"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        stroke-width="2"
        stroke-linecap="round"
        stroke-linejoin="round"
        aria-hidden="true"
        ><path d="M11 3v18M3 14h18M11 5a8 8 0 0 0 0 16" /><circle
          cx="16"
          cy="7"
          r="4"
        /><path d="M11 14h7v6h-7" /></svg
      >
      <h1>raso</h1>
      <span class="tagline">high dimensions, low profile.</span>
    </div>
    <nav class="links">
      <a href="https://github.com/mmacpherson/raso" target="_blank" rel="noreferrer"
        ><Code2 size={15} /> GitHub</a
      >
      <a href="https://pypi.org/project/raso/" target="_blank" rel="noreferrer"
        ><Package size={15} /> PyPI</a
      >
      <a href="https://crates.io/crates/raso" target="_blank" rel="noreferrer"
        ><Package size={15} /> crates.io</a
      >
    </nav>
    <button
      type="button"
      class="theme-toggle"
      data-choice={theme.choice}
      aria-label={`Color theme: ${theme.choice === "system" ? `system (${theme.resolved})` : theme.choice}. Switch to ${NEXT[theme.choice]}.`}
      title={`Theme: ${theme.choice === "system" ? `system (${theme.resolved})` : theme.choice}. Click for ${NEXT[theme.choice]}.`}
      onclick={() => setChoice(NEXT[theme.choice])}
    >
      {#if theme.choice === "system"}<Monitor size={16} />{:else if theme.choice === "light"}<Sun size={16} />{:else}<Moon size={16} />{/if}
    </button>
  </header>
  <div class="layout">
    <aside class="controls" class:open={sheetOpen} aria-label="Controls">
      <!-- On a phone the controls are a sheet over the plot; this bar is what shows when it is closed. -->
      <div class="sheet-bar">
        <button
          type="button"
          class="sheet-toggle"
          bind:this={sheetToggle}
          aria-expanded={sheetOpen}
          aria-label={sheetOpen ? "Close the controls" : "Open the controls"}
          onclick={() => (sheetOpen = !sheetOpen)}
        >
          <strong>{sheetTitle}</strong>
          <small>{sheetSummary}</small>
          <ChevronRight size={16} />
        </button>
        {#if busy}<button type="button" class="cancel" onclick={cancelRun}
            ><Square size={14} />Cancel</button
          >{:else if needsButton}<button
            type="button"
            class="primary compact"
            disabled={!selected.length || Boolean(problem) || Boolean(advisory && !acceptedLarge)}
            onclick={() => {
              sheetOpen = false;
              run();
            }}><Play size={14} />Run</button
          >{/if}
      </div>
      <div class="controls-body">
      <div class="mode-switch" aria-label="View mode">
        <button
          class:active={mode === "single"}
          aria-pressed={mode === "single"}
          onclick={() => (mode = "single")}>Single method</button
        ><button
          class:active={mode === "compare"}
          aria-pressed={mode === "compare"}
          onclick={() => (mode = "compare")}>Compare two methods</button
        >
      </div>
      <div class="group">
        <label class="dataset-select"
          >Dataset<select
            aria-label="Dataset"
            bind:value={source}
            disabled={busy && runningSince === null}
            onchange={changeSource}
            >{#each DATASETS as ds}<option value={ds.id}>{ds.label}</option
              >{/each}{#if uploaded}<option value="uploaded"
                >{uploaded.name}</option
              >{/if}</select
          ></label
        >
        <div class="table-overview">
          <strong>{table.name}</strong><span
            >{table.rows.length.toLocaleString()} rows</span
          ><span>{selected.length} selected features</span>
        </div>
        <div
          class:dragging
          class="dropzone"
          role="region"
          aria-label="File drop area"
          ondragover={(e) => {
            e.preventDefault();
            dragging = true;
          }}
          ondragleave={() => {
            dragging = false;
          }}
          ondrop={drop}
        >
          <Upload size={18} />
          <div>
            <label class="file-label" for="table-upload">Open CSV or Parquet</label
            ><span> or drop a file</span>
          </div>
          <input
            id="table-upload"
            aria-label="Upload CSV or Parquet"
            type="file"
            accept=".csv,.parquet"
            onchange={(e) => {
              upload(e.currentTarget.files?.[0]);
              e.currentTarget.value = "";
            }}
          />
        </div>
        {#if own && columnNotes && incomplete}<div class="data-notes" aria-label="About this table">
            <p>
              <strong>Using {columnNotes.used.length} of {table.columns.length} columns:</strong>
              {columnNotes.used.join(", ") || "none"}.
            </p>
            {#if columnNotes.left.length}<p>
                Left out: {#each columnNotes.left as column, i}{i ? "; " : ""}<em>{column.name}</em>
                  ({column.reason}){/each}.
              </p>{/if}
            {#if incomplete.dropped}<p>
                {incomplete.dropped.toLocaleString()} of {incomplete.total.toLocaleString()} rows are left out:
                {#each incomplete.columns as c, i}{i ? ", " : ""}<em>{c.name}</em> is missing or not a number in
                  {c.count.toLocaleString()}{/each}.
              </p>{/if}
            {#if constants.length}<p>
                <em>{constants.join(", ")}</em> {constants.length === 1 ? "has" : "have"} the same value in
                every row used and tells the methods nothing; uncheck {constants.length === 1 ? "it" : "them"}.
              </p>{/if}
            {#if preparation?.kind === "no-features"}<p class="warning-line">
                No column is selected, so nothing can be fitted.
              </p>{:else if preparation?.kind === "no-complete-rows"}<p class="warning-line">
                No row has a number in every selected column, so nothing can be fitted{preparation.columns.length
                  ? `; the columns with the most gaps are ${preparation.columns.join(", ")}`
                  : ""}. Uncheck the columns that are mostly empty.
              </p>{:else if preparation?.kind === "one-complete-row"}<p class="warning-line">
                Only one row has a number in every selected column, and at least two are needed to fit anything.
              </p>{:else if preparation?.kind === "invalid"}<p class="warning-line">
                The rows cannot be prepared with these settings: {preparation.message}
              </p>{/if}
            {#if dominating}<p class="warning-line">
                <strong>{dominating.names.slice(0, 3).join(", ")}</strong>
                {dominating.names.length === 1 ? "varies" : "vary"} about {round2(dominating.times).toLocaleString("en-US")}
                times more than a typical column, so distances are mostly about {dominating.names.length === 1 ? "it" : "them"}.
                <button type="button" class="linklike" onclick={() => (standardize = true)}
                  >Standardize</button
                >
                to give every column the same weight.
              </p>{:else if standardize}<p>
                Standardized: each column that varies is rescaled to the same spread, so each counts equally.{constants.length ? " A column with one value becomes 0." : ""}
              </p>{/if}
          </div>{/if}
        <details class="data-options">
          <summary>Columns & preparation <ChevronRight size={15} /></summary>
          <div class="preparation">
            <div>
              <h3>Feature columns</h3>
              <p class="hint">
                Numeric columns are selected automatically. Uncheck IDs or
                unwanted features.
              </p>
              <div class="columns">
                {#each table.columns as column, i}<label class="check"
                    ><input
                      type="checkbox"
                      aria-label={`Feature ${column}`}
                      checked={selected.includes(i)}
                      disabled={label === i}
                      onchange={(e) => toggleColumn(i, e.currentTarget.checked)}
                    /><span>{column}</span>{#if !table.numeric[i]}<small
                        >text / mixed</small
                      >{/if}</label
                  >{/each}
              </div>
            </div>
            <div class="prep-controls">
              <label
                >Point label / ID<select
                  aria-label="Point label / ID"
                  bind:value={label}
                  onchange={changeLabel}
                  ><option value={null}>Row number</option
                  >{#each table.columns as c, i}<option value={i}>{c}</option
                    >{/each}</select
                ></label
              >
              <label class="check"
                ><input type="checkbox" bind:checked={standardize} />Standardize
                features (z-score)</label
              >
              <p class="hint">
                Give columns with different units comparable weight. Constant
                columns become zero. Uses the rows included in this run.
              </p>
              <label class="check"
                ><input type="checkbox" bind:checked={subsample} />Seeded random
                subsample</label
              >
              {#if subsample}<div class="inline-fields">
                  <label
                    >Sample rows<input
                      aria-label="Sample rows"
                      type="number"
                      min="2"
                      max="100000"
                      step="1"
                      bind:value={sampleSize}
                    /></label
                  ><label
                    >Sample seed<input
                      aria-label="Sample seed"
                      type="number"
                      min="0"
                      max="4294967295"
                      step="1"
                      bind:value={sampleSeed}
                    /></label
                  >
                </div>{/if}
              <p class="hint">
                Rows missing a selected feature or containing a non-finite value
                are dropped before sampling. The result reports the count.
              </p>
            </div>
          </div>
          <p class="limits">
            Files stay in your browser. Up to 64 MiB per file, 100,000 rows, 256
            columns and 5 million cells. Parquet must be a flat table, with at
            most 256 MiB of decoded data. Limits apply before sampling.
          </p>
        </details>
      </div>
      <ProjectionControls
        heading={mode === "single" ? "Projection" : "Projection A"}
        bind:method={a.method}
        bind:options={a.options}
      />
      {#if mode === "compare"}<ProjectionControls
          heading="Projection B"
          bind:method={b.method}
          bind:options={b.options}
        />{/if}
      <ClusterControls
        bind:method={coloring}
        bind:options={clustering}
        truth={dataset ? truthOptionLabel(dataset) : null}
        {suggestedEps}
      />
      </div>
      <div class="run-area">
        {#if advisory}<aside class="advisory">
            <strong>Check the size before running</strong>
            <p>{advisory}</p>
            <label class="check"
              ><input
                type="checkbox"
                bind:checked={acceptedLarge}
                disabled={busy}
              />Run with these rows and methods</label
            >
          </aside>{/if}
        <div class="run-bar">
          {#if needsButton && !busy}<button
              class="primary"
              onclick={run}
              disabled={!selected.length ||
                Boolean(problem) ||
                Boolean(advisory && !acceptedLarge)}
              ><Play size={16} />{mode === "compare"
                ? "Run comparison"
                : "Run projection"}{#if estimateShown}
                <small>({describeDuration(estimateMs!)})</small>{/if}</button
            >{/if}{#if busy}<button class="cancel" onclick={cancelRun}
              ><Square size={14} />Cancel</button
            >{/if}
        </div>
        <p role="status" class="status-line" title={statusLine}>{statusLine}</p>
        <!-- A slot of fixed size, so that nothing below or above it moves while a fit
             starts, reports and ends: the lines and bars come and go inside it. -->
        <div class="progress-slot" class:timing={runningSince !== null}>
          <p class="line" title={slotLine}>
            {#if slotEstimate}<span class="estimate" data-ms={Math.round(estimateMs!)}
                >{slotLine}</span
              >{:else}{slotLine}{/if}
          </p>
          {#if runningSince !== null}
            {#if estimateShown && now - runningSince < estimateMs!}<progress
                class="bar"
                title="Elapsed time against the estimate"
                aria-label="Estimated progress, from elapsed time only"
                max={estimateMs}
                value={now - runningSince}
              ></progress>{:else if estimateShown}<progress
                class="bar over"
                title="The estimate has passed; the fit is still running"
                aria-label="The fit is taking longer than estimated"
              ></progress>{:else}<span class="bar-gap"></span>{/if}
            {#if fitView}<p class="line fit-progress" data-phase={fitView.phase} title={describeFit(fitView, describeDuration)}
                >{describeFit(fitView, describeDuration)}</p
              >{#if fitView.fraction !== null}<progress
                  class="bar"
                  aria-label="Progress of the current step of the fit"
                  max="1"
                  value={fitView.fraction}
                ></progress>{:else}<progress
                  class="bar"
                  aria-label="Progress of the current step of the fit (unknown length)"
                ></progress>{/if}{/if}
          {/if}
        </div>
        {#if error}<p role="alert" class="error">{error}</p>{/if}
      </div>
    </aside>
    <main class="stage" aria-label="Projection playground">
      {#if result}
        <div class="titlebar">
          <h2>{title}</h2>
          <small>{subtitle}</small>
          {#if stale && (busy || needsButton)}<span class="previous" role="note"
              >{busy
                ? "Fitting the new settings; this is the previous result."
                : "This is the previous result. Run to update it."}</span
            >{/if}
        </div>
        {#if result.converged === false}<p class="warning">
            The Gaussian mixture reached its iteration limit. Increase it to give
            the fit more time to converge.
          </p>{/if}
        <div class="plots" class:single={!result.b} class:stale={stale || busy}>
          {#each [result.a, ...(result.b ? [result.b] : [])] as projection, i}<article
              class="plot"
            >
              <header>
                <div>
                  <span class="plot-letter"
                    >{result.b ? (i === 0 ? "A" : "B") : "01"}</span
                  >
                  <h3>
                    {METHODS.find((m) => m.id === projection.method)?.label}
                  </h3>
                </div>
                <span class="time">{projection.elapsedMs.toFixed(1)} ms</span>
              </header>
              <Scatter
                coords={projection.coords}
                labels={shown!.labels}
                colors={shown!.colors}
                pointLabels={result.input.labels}
                title={`${result.b ? (i === 0 ? "A" : "B") : "Single"} projection`}
                large={!result.b}
                fill
                {highlighted}
                dimOthers={!(stale || busy)}
                onhighlight={(index) => (highlighted = index)}
              />
              <footer>
                {projection.dimensions === 1
                  ? "One output dimension; vertical positions are zero."
                  : "Each view has its own scale; axis proportions are preserved."}
              </footer>
            </article>{/each}
        </div>
        {#if shown?.legend}<Legend legend={shown.legend} />{/if}
        {#if own}<p class="grouping-note reminder">
            A plot shows distances between points. A gap or an island is a hint,
            not proof of a group: check it against the data.
          </p>{/if}
        {#if groupingNote}<p class="grouping-note" data-testid="grouping-note">
            {groupingNote}
          </p>{/if}
        {#if expectation}<p class="expect" data-testid="expect">
            <strong>What you should see:</strong> {expectation}
          </p>{/if}
        <div class="result-summary">
          <span
            ><strong>{result.input.nSamples.toLocaleString()}</strong> plotted rows</span
          ><span
            >{result.input.nFeatures} features{result.input.standardized
              ? " · standardized"
              : ""}</span
          ><span
            >{result.input.dropped.toLocaleString()} incomplete rows dropped</span
          >{#if result.input.nSamples < result.input.complete}<span
              >Sampled from {result.input.complete.toLocaleString()} complete rows</span
            >{/if}<span
            >{clusters(result.config.coloring)
              ? `${CLUSTER_METHODS.find((m) => m.id === result!.config.coloring)?.label} · ${result.clusterMs.toFixed(1)} ms`
              : "No clustering"}</span
          >{#if coloring === "truth" && dataset}<span
              >Colored by: {truthOptionLabel(dataset).toLowerCase()}</span
            >{/if}
        </div>
        <div class="point-info" aria-live="polite">
          {#if highlighted !== null}<strong
              >{result.input.labels[highlighted]}</strong
            ><span>Source row {result.input.sourceRows[highlighted] + 1}</span
            >{#if coloring === "truth" && dataset}<span
                >{truthName(dataset, result.input.sourceRows[highlighted])}</span
              >{:else if clusters(coloring)}<span
                >{result.labels[highlighted] === -1
                  ? "Noise"
                  : `Cluster ${result.labels[highlighted] + 1}`}</span
              >{/if}{:else}Hover a point to see its label{result.b
              ? " and find it in both views"
              : ""}.{/if}
        </div>
      {:else}<div class="empty">
          <ChartScatter size={32} />
          <h3>{busy ? "Fitting…" : "Ready to project"}</h3>
          <p>
            {busy
              ? "The first view appears here."
              : "Choose your features and methods; a fast fit runs by itself."}
          </p>
        </div>{/if}
    </main>
  </div>
  <section class="guide">
    <h2>Choose a method that fits the question</h2>
    <div>
      <p>
        <strong>Start with the broad picture.</strong> PCA and SVD find strong directions
        in a table; PPCA fits a related model with noise. They are useful starting
        points for large tables. MDS tries to preserve distances between points.
      </p>
      <p>
        <strong>Look for local structure.</strong> Kernel PCA, spectral embedding,
        Isomap, PaCMAP, t-SNE and UMAP offer different views of curved or local relationships.
        Gaps on a map do not automatically mean groups are far apart in the original
        data.
      </p>
      <p>
        <strong>Choose grouping separately.</strong> k-Means finds compact groups,
        Gaussian mixtures allow overlapping groups, and agglomerative clustering builds
        a hierarchy. DBSCAN and HDBSCAN find dense regions and can leave points as
        noise. Colors always come from the original selected features.
      </p>
    </div>
  </section>
  <footer class="site-footer">
    <span>raso · high dimensions, low profile.</span><a
      href="https://github.com/mmacpherson/raso"
      >Documentation & source <ArrowUpRight size={14} /></a
    >
  </footer>
</div>
