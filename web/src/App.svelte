<script lang="ts">
  import { onMount } from "svelte";
  import Comparison from "./lib/components/Comparison.svelte";
  import {
    BookOpen,
    Code2,
    Cpu,
    ExternalLink,
    Package,
    RefreshCw,
    SlidersHorizontal,
    Sparkles,
  } from "@lucide/svelte";
  import { DATASETS, type Dataset } from "./lib/datasets";
  import initWasm, { hdbscan_fit, umap_fit_transform } from "./wasm/raso_wasm";

  interface HdbscanResult {
    labels: number[];
    probabilities: number[];
    clusterPersistence: number[];
  }

  const PALETTE = [
    "#58a6ff",
    "#f78166",
    "#3fb950",
    "#d2a8ff",
    "#ffa657",
    "#39c5cf",
    "#ff7b72",
    "#79c0ff",
    "#e3b341",
    "#a5d6ff",
  ];

  let comparisonMode = $state(false);
  let wasmReady = $state(false);
  let errorMsg = $state<string | null>(null);

  let datasetId = $state(DATASETS[0].id);
  let dataset = $derived<Dataset>(
    DATASETS.find((d) => d.id === datasetId) ?? DATASETS[0],
  );

  // UMAP controls
  let nNeighbors = $state(DATASETS[0].defaults.nNeighbors);
  let minDist = $state(DATASETS[0].defaults.minDist);
  let nEpochs = $state(250);
  let umapMetric = $state<"euclidean" | "cosine" | "manhattan">("euclidean");
  let seed = $state(42);

  // HDBSCAN controls
  let minClusterSize = $state(DATASETS[0].defaults.minClusterSize);
  let minSamples = $state(0); // 0 = default (same as minClusterSize)
  let selectionMethod = $state<"eom" | "leaf">("eom");
  let epsilon = $state(0.0);
  let allowSingleCluster = $state(false);
  let clusterOnUmap = $state(DATASETS[0].defaults.clusterOnUmap);

  // Results
  let coords = $state<Float64Array>(new Float64Array());
  let hdbscan = $state<HdbscanResult | null>(null);
  let umapMs = $state(0);
  let hdbscanMs = $state(0);
  let hoveredIdx = $state<number | null>(null);

  let canvasEl = $state<HTMLCanvasElement | null>(null);
  let screenPoints: { x: number; y: number }[] = [];

  let nClusters = $derived.by(() => {
    if (!hdbscan) return 0;
    return new Set(hdbscan.labels.filter((l) => l >= 0)).size;
  });

  let nNoise = $derived.by(() => {
    if (!hdbscan) return 0;
    return hdbscan.labels.filter((l) => l === -1).length;
  });

  function selectDataset(id: string) {
    datasetId = id;
    const ds = DATASETS.find((d) => d.id === id) ?? DATASETS[0];
    nNeighbors = ds.defaults.nNeighbors;
    minDist = ds.defaults.minDist;
    minClusterSize = ds.defaults.minClusterSize;
    clusterOnUmap = ds.defaults.clusterOnUmap;
    if (!comparisonMode) runPipeline();
  }

  function runPipeline() {
    if (!wasmReady || comparisonMode) return;
    errorMsg = null;
    try {
      const ds = dataset;
      const t0 = performance.now();
      const rawCoords = umap_fit_transform(
        ds.data,
        ds.nSamples,
        ds.nFeatures,
        Math.min(nNeighbors, ds.nSamples - 1),
        2,
        minDist,
        umapMetric,
        nEpochs,
        BigInt(seed),
      );
      umapMs = performance.now() - t0;
      coords = new Float64Array(rawCoords);

      runClusteringOnly();
    } catch (err) {
      errorMsg = String(err);
    }
  }

  function runClusteringOnly() {
    if (!wasmReady || coords.length === 0) return;
    errorMsg = null;
    try {
      const ds = dataset;
      const clusterInput = clusterOnUmap ? coords : ds.data;
      const clusterDims = clusterOnUmap ? 2 : ds.nFeatures;
      const t1 = performance.now();
      const res = hdbscan_fit(
        clusterInput,
        ds.nSamples,
        clusterDims,
        minClusterSize,
        minSamples,
        "euclidean",
        selectionMethod,
        epsilon,
        allowSingleCluster,
      ) as HdbscanResult;
      hdbscanMs = performance.now() - t1;
      hdbscan = res;
      drawCanvas();
    } catch (err) {
      errorMsg = String(err);
    }
  }

  function drawCanvas() {
    if (!canvasEl || coords.length === 0 || !hdbscan) return;
    const ctx = canvasEl.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvasEl.getBoundingClientRect();
    const width = Math.max(300, Math.round(rect.width));
    const height = Math.max(260, Math.round(rect.height));
    if (canvasEl.width !== width * dpr || canvasEl.height !== height * dpr) {
      canvasEl.width = width * dpr;
      canvasEl.height = height * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#0d1117";
    ctx.fillRect(0, 0, width, height);

    const n = coords.length / 2;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      const x = coords[i * 2];
      const y = coords[i * 2 + 1];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const pad = 34;
    const spanX = maxX - minX || 1;
    const spanY = maxY - minY || 1;

    // Subtle grid
    ctx.strokeStyle = "rgba(255,255,255,0.04)";
    ctx.lineWidth = 1;
    for (let g = 1; g < 4; g++) {
      const gx = pad + ((width - pad * 2) * g) / 4;
      const gy = pad + ((height - pad * 2) * g) / 4;
      ctx.beginPath();
      ctx.moveTo(gx, pad);
      ctx.lineTo(gx, height - pad);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(pad, gy);
      ctx.lineTo(width - pad, gy);
      ctx.stroke();
    }

    screenPoints = new Array(n);
    for (let i = 0; i < n; i++) {
      const sx = pad + ((coords[i * 2] - minX) / spanX) * (width - pad * 2);
      const sy =
        height - pad - ((coords[i * 2 + 1] - minY) / spanY) * (height - pad * 2);
      screenPoints[i] = { x: sx, y: sy };

      const label = hdbscan.labels[i];
      const prob = hdbscan.probabilities[i];
      const isHovered = hoveredIdx === i;

      if (label < 0) {
        ctx.fillStyle = "rgba(139, 148, 158, 0.45)";
      } else {
        const hex = PALETTE[label % PALETTE.length];
        const alpha = 0.35 + 0.65 * prob;
        ctx.fillStyle = hexToRgba(hex, alpha);
      }

      ctx.beginPath();
      ctx.arc(sx, sy, isHovered ? 7 : label < 0 ? 3.2 : 4.6, 0, Math.PI * 2);
      ctx.fill();

      if (isHovered) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
  }

  function hexToRgba(hex: string, alpha: number): string {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(2)})`;
  }

  function handleMouseMove(e: MouseEvent) {
    if (!canvasEl || screenPoints.length === 0) return;
    const rect = canvasEl.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best: number | null = null;
    let bestDist = 14 * 14;
    for (let i = 0; i < screenPoints.length; i++) {
      const dx = screenPoints[i].x - mx;
      const dy = screenPoints[i].y - my;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestDist) {
        bestDist = d2;
        best = i;
      }
    }
    if (best !== hoveredIdx) {
      hoveredIdx = best;
      drawCanvas();
    }
  }

  function handleMouseLeave() {
    if (hoveredIdx !== null) {
      hoveredIdx = null;
      drawCanvas();
    }
  }

  onMount(async () => {
    try {
      await initWasm();
      wasmReady = true;
      runPipeline();
    } catch (err) {
      errorMsg = `Failed to initialize WebAssembly module: ${err}`;
    }
  });
</script>

<main class="shell">
  <header class="hero">
    <div class="hero-top">
      <div class="brand">
        <svg
          xmlns="http://www.w3.org/2000/svg"
          width="28"
          height="28"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
          stroke-linejoin="round"
          aria-hidden="true"
        >
          <path d="M11 3v18M3 14h18M11 5a8 8 0 0 0 0 16" />
          <circle cx="16" cy="7" r="4" />
          <path d="M11 14h7v6h-7" />
        </svg>
        <h1>raso</h1>
        <span class="pill">high dimensions, low profile.</span>
      </div>
      <nav class="links">
        <a href="https://github.com/mmacpherson/raso" target="_blank" rel="noreferrer">
          <Code2 size={16} /> GitHub
        </a>
        <a href="https://pypi.org/project/raso/" target="_blank" rel="noreferrer">
          <Package size={16} /> PyPI
        </a>
        <a href="https://crates.io/crates/raso" target="_blank" rel="noreferrer">
          <Package size={16} /> crates.io
        </a>
      </nav>
    </div>
    <p class="subtitle">
      Pure-Rust <strong>linear and nonlinear projections</strong> and <strong>HDBSCAN</strong> compiled to
      WebAssembly — running 100% locally in your browser with no server and no
      <code>SharedArrayBuffer</code> headers.
    </p>
  </header>

  <div class="mode-switch" aria-label="Demo mode">
    <button aria-pressed={!comparisonMode} class:active={!comparisonMode} onclick={() => { comparisonMode = false; setTimeout(runPipeline, 0); }}>Explore UMAP + HDBSCAN</button>
    <button aria-pressed={comparisonMode} class:active={comparisonMode} onclick={() => { comparisonMode = true; }}>Who wore it better? A vs. B</button>
  </div>
  <section class="playground" class:comparing={comparisonMode}>
    <aside class="controls">
      <div class="group">
        <h2><Sparkles size={15} /> Dataset</h2>
        <div class="dataset-buttons">
          {#each DATASETS as ds}
            <button
              class:active={datasetId === ds.id}
              onclick={() => selectDataset(ds.id)}
            >
              {ds.label}
            </button>
          {/each}
        </div>
        <p class="hint">{dataset.summary}</p>
      </div>

      <div class="group">
        <h2><SlidersHorizontal size={15} /> UMAP (Projection)</h2>
        <label>
          <span>n_neighbors <b>{nNeighbors}</b></span>
          <input
            type="range"
            min="3"
            max="40"
            step="1"
            value={nNeighbors}
            oninput={(e) => {
              nNeighbors = Number(e.currentTarget.value);
            }}
            onchange={(e) => {
              nNeighbors = Number(e.currentTarget.value);
              runPipeline();
            }}
          />
        </label>
        <label>
          <span>min_dist <b>{minDist.toFixed(2)}</b></span>
          <input
            type="range"
            min="0"
            max="0.95"
            step="0.05"
            value={minDist}
            oninput={(e) => {
              minDist = Number(e.currentTarget.value);
            }}
            onchange={(e) => {
              minDist = Number(e.currentTarget.value);
              runPipeline();
            }}
          />
        </label>
        <label>
          <span>n_epochs <b>{nEpochs}</b></span>
          <input
            type="range"
            min="50"
            max="500"
            step="50"
            value={nEpochs}
            oninput={(e) => {
              nEpochs = Number(e.currentTarget.value);
            }}
            onchange={(e) => {
              nEpochs = Number(e.currentTarget.value);
              runPipeline();
            }}
          />
        </label>
        <div class="row">
          <label class="inline">
            <span>Metric</span>
            <select
              value={umapMetric}
              onchange={(e) => {
                umapMetric = e.currentTarget.value as "euclidean" | "cosine" | "manhattan";
                runPipeline();
              }}
            >
              <option value="euclidean">Euclidean</option>
              <option value="cosine">Cosine</option>
              <option value="manhattan">Manhattan</option>
            </select>
          </label>
          <button
            class="seed-btn"
            onclick={() => {
              seed = (seed + 1) % 1000;
              runPipeline();
            }}
          >
            <RefreshCw size={14} /> Seed {seed}
          </button>
        </div>
      </div>

      {#if !comparisonMode}
      <div class="group">
        <h2><Cpu size={15} /> HDBSCAN (Clustering)</h2>
        <label>
          <span>min_cluster_size <b>{minClusterSize}</b></span>
          <input
            type="range"
            min="2"
            max="30"
            step="1"
            value={minClusterSize}
            oninput={(e) => {
              minClusterSize = Number(e.currentTarget.value);
              runClusteringOnly();
            }}
          />
        </label>
        <label>
          <span>
            min_samples <b>{minSamples === 0 ? `auto (${minClusterSize})` : minSamples}</b>
          </span>
          <input
            type="range"
            min="0"
            max="20"
            step="1"
            value={minSamples}
            oninput={(e) => {
              minSamples = Number(e.currentTarget.value);
              runClusteringOnly();
            }}
          />
        </label>
        <label>
          <span>cluster_selection_epsilon <b>{epsilon.toFixed(2)}</b></span>
          <input
            type="range"
            min="0"
            max="3"
            step="0.1"
            value={epsilon}
            oninput={(e) => {
              epsilon = Number(e.currentTarget.value);
              runClusteringOnly();
            }}
          />
        </label>
        <div class="row">
          <label class="inline">
            <span>Method</span>
            <select
              value={selectionMethod}
              onchange={(e) => {
                selectionMethod = e.currentTarget.value as "eom" | "leaf";
                runClusteringOnly();
              }}
            >
              <option value="eom">EOM</option>
              <option value="leaf">Leaf</option>
            </select>
          </label>
          <label class="checkbox">
            <input
              type="checkbox"
              checked={clusterOnUmap}
              onchange={(e) => {
                clusterOnUmap = e.currentTarget.checked;
                runClusteringOnly();
              }}
            />
            Cluster on 2D UMAP
          </label>
        </div>
        <label class="checkbox">
          <input
            type="checkbox"
            checked={allowSingleCluster}
            onchange={(e) => {
              allowSingleCluster = e.currentTarget.checked;
              runClusteringOnly();
            }}
          />
          allow_single_cluster
        </label>
      </div>
      {/if}
    </aside>

    {#if comparisonMode}
      <Comparison {dataset} ready={wasmReady} initializationError={errorMsg} options={{ nNeighbors, minDist, nEpochs, metric: umapMetric, seed, ppcaMaxIter: 300, ppcaTol: 1e-6 }} />
    {:else}
    <div class="stage">
      <div class="metrics">
        <span>Points: <b>{dataset.nSamples}</b> ({dataset.nFeatures}D → 2D)</span>
        <span>Clusters: <b>{nClusters}</b></span>
        <span>Noise: <b>{nNoise}</b></span>
        <span>UMAP: <b>{umapMs.toFixed(1)} ms</b></span>
        <span>HDBSCAN: <b>{hdbscanMs.toFixed(1)} ms</b></span>
      </div>

      {#if errorMsg}
        <div class="error">{errorMsg}</div>
      {/if}

      <div class="canvas-wrap">
        <canvas
          bind:this={canvasEl}
          onmousemove={handleMouseMove}
          onmouseleave={handleMouseLeave}
        ></canvas>
        {#if hoveredIdx !== null && hdbscan}
          {@const lbl = hdbscan.labels[hoveredIdx]}
          {@const prob = hdbscan.probabilities[hoveredIdx]}
          <div class="tooltip">
            <b>Point #{hoveredIdx}</b> ·
            {lbl < 0 ? "Noise (-1)" : `Cluster ${lbl}`} ·
            prob {prob.toFixed(2)}
            {#if lbl >= 0 && hdbscan.clusterPersistence[lbl] !== undefined}
              · persistence {hdbscan.clusterPersistence[lbl].toFixed(2)}
            {/if}
          </div>
        {/if}
      </div>
      <p class="caption">
        Point opacity reflects HDBSCAN membership probability; muted gray points
        are classified as noise (<code>-1</code>). Hover any point to inspect.
      </p>
    </div>
    {/if}
  </section>

  <section class="explainer">
    <h2><BookOpen size={18} /> How it works</h2>
    <p class="projection-guide">Start with PCA for a deterministic view of variance and global linear structure. PPCA adds a linear latent-variable model with isotropic noise, fitted by EM without a full feature covariance matrix. Classical MDS starts from distances; with Euclidean feature distances it matches PCA up to rotation/reflection. Uncentered SVD retains the mean direction; kernel PCA adds nonlinear feature similarities. Spectral embedding preserves graph neighborhoods, Isomap approximates geodesic distances, and PaCMAP balances nearby and distant pairs. Use UMAP or t-SNE to inspect nonlinear neighborhoods, but do not read their cluster gaps as original distances. A visually cleaner separation alone does not establish better preservation.</p>
    <div class="cards">
      <article>
        <h3>1. UMAP — Flattening high-D structure</h3>
        <p>
          High-dimensional embeddings are hard to inspect directly. UMAP builds a
          local neighborhood graph where each point's distance scale adapts to
          its local density, then lays that fuzzy graph out in 2D using
          stochastic gradient descent so nearby points stay together while
          unrelated points are pushed apart.
        </p>
        <p class="note">
          <strong>80/20 note:</strong> <code>raso-umap</code> uses exact
          brute-force k-NN (fast and exact up to ~10k points, zero NN-Descent
          complexity) with smooth k-NN weights and negative-sampling SGD.
        </p>
      </article>
      <article>
        <h3>2. HDBSCAN — Finding density islands</h3>
        <p>
          Unlike k-means, HDBSCAN does not require choosing <em>k</em> upfront
          and handles non-convex shapes and varying densities. It computes each
          point's core distance, builds a minimum spanning tree of
          mutual-reachability distances, condenses the hierarchy by
          <code>min_cluster_size</code>, and extracts the most persistent
          clusters (EOM or Leaf), leaving sparse outliers as noise.
        </p>
      </article>
    </div>

    <h3>Go deeper — recommended explainers</h3>
    <ul class="reading">
      <li>
        <a
          href="https://pair-code.github.io/understanding-umap/"
          target="_blank"
          rel="noreferrer"
        >
          Google PAIR: Understanding UMAP <ExternalLink size={13} />
        </a>
        — interactive visual guide to how <code>n_neighbors</code> and
        <code>min_dist</code> trade off local vs. global structure.
      </li>
      <li>
        <a
          href="https://umap-learn.readthedocs.io/en/latest/how_umap_works.html"
          target="_blank"
          rel="noreferrer"
        >
          UMAP Documentation: How UMAP Works <ExternalLink size={13} />
        </a>
        — accessible walkthrough of fuzzy simplicial sets by Leland McInnes
        (<a href="https://arxiv.org/abs/1802.03426" target="_blank" rel="noreferrer">arXiv:1802.03426</a>).
      </li>
      <li>
        <a
          href="https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html"
          target="_blank"
          rel="noreferrer"
        >
          HDBSCAN Documentation: How HDBSCAN Works <ExternalLink size={13} />
        </a>
        — step-by-step diagrams of mutual reachability, the condensed tree, and
        Excess of Mass stability.
      </li>
    </ul>
  </section>
</main>

<style>
  .mode-switch { display: flex; gap: .5rem; flex-wrap: wrap; margin: 1rem 0; }
  .mode-switch button { color: var(--muted); background: var(--panel); border: 1px solid var(--panel-border); border-radius: 8px; padding: .65rem 1rem; cursor: pointer; }
  .mode-switch button.active { color: var(--accent); border-color: var(--accent); }
  .projection-guide { color: var(--muted); line-height: 1.7; }
  .comparing { grid-template-columns: 230px minmax(0, 1fr); }

  .shell {
    max-width: 1120px;
    margin: 0 auto;
    padding: 2rem 1.25rem 4rem;
  }

  .hero {
    margin-bottom: 1.75rem;
  }

  .hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    color: var(--accent);
  }

  .brand h1 {
    margin: 0;
    font-size: 1.75rem;
    color: var(--text);
    letter-spacing: -0.02em;
  }

  .pill {
    font-size: 0.75rem;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }

  .links {
    display: flex;
    gap: 1rem;
    font-size: 0.9rem;
  }

  .links a {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    color: var(--muted);
  }

  .links a:hover {
    color: var(--text);
  }

  .subtitle {
    margin: 0.6rem 0 0;
    color: var(--muted);
    max-width: 70ch;
  }

  .playground {
    display: grid;
    grid-template-columns: 310px 1fr;
    gap: 1.25rem;
    align-items: start;
  }

  @media (max-width: 820px) {
    .playground {
      grid-template-columns: 1fr;
    }
  }

  .controls {
    background: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: var(--radius);
    padding: 1rem;
    display: flex;
    flex-direction: column;
    gap: 1.1rem;
  }

  .group h2 {
    margin: 0 0 0.6rem;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 0.4rem;
  }

  .dataset-buttons {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.4rem;
  }

  .dataset-buttons button {
    background: transparent;
    border: 1px solid var(--panel-border);
    color: var(--text);
    border-radius: 6px;
    padding: 0.4rem 0.5rem;
    font-size: 0.82rem;
    cursor: pointer;
  }

  .dataset-buttons button.active {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
    font-weight: 600;
  }

  .hint {
    margin: 0.5rem 0 0;
    font-size: 0.8rem;
    color: var(--muted);
  }

  label {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
    font-size: 0.83rem;
    margin-bottom: 0.5rem;
  }

  label span {
    display: flex;
    justify-content: space-between;
    color: var(--muted);
  }

  label b {
    color: var(--text);
    font-weight: 600;
  }

  input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
  }

  select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--panel-border);
    border-radius: 6px;
    padding: 0.3rem 0.45rem;
    font-size: 0.82rem;
  }

  .row {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 0.5rem;
    margin-top: 0.25rem;
  }

  .inline {
    margin-bottom: 0;
  }

  .checkbox {
    flex-direction: row;
    align-items: center;
    gap: 0.45rem;
    color: var(--muted);
    cursor: pointer;
    margin-bottom: 0.25rem;
  }

  .seed-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--panel-border);
    border-radius: 6px;
    padding: 0.35rem 0.6rem;
    font-size: 0.82rem;
    cursor: pointer;
  }

  .seed-btn:hover {
    border-color: var(--accent);
  }

  .stage {
    background: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: var(--radius);
    padding: 1rem;
  }

  .metrics {
    display: flex;
    flex-wrap: wrap;
    gap: 0.9rem;
    font-size: 0.83rem;
    color: var(--muted);
    margin-bottom: 0.75rem;
  }

  .metrics b {
    color: var(--text);
  }

  .canvas-wrap {
    position: relative;
    width: 100%;
    height: 460px;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--panel-border);
  }

  canvas {
    width: 100%;
    height: 100%;
    display: block;
  }

  .tooltip {
    position: absolute;
    left: 12px;
    bottom: 12px;
    background: rgba(15, 18, 22, 0.92);
    border: 1px solid var(--panel-border);
    border-radius: 6px;
    padding: 0.35rem 0.65rem;
    font-size: 0.8rem;
    pointer-events: none;
  }

  .caption {
    margin: 0.6rem 0 0;
    font-size: 0.8rem;
    color: var(--muted);
  }

  .error {
    background: rgba(248, 81, 73, 0.14);
    border: 1px solid #f85149;
    color: #ffa198;
    border-radius: 6px;
    padding: 0.5rem 0.75rem;
    font-size: 0.85rem;
    margin-bottom: 0.75rem;
  }

  .explainer {
    margin-top: 2.5rem;
    padding-top: 1.75rem;
    border-top: 1px solid var(--panel-border);
  }

  .explainer h2 {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    margin: 0 0 1rem;
    font-size: 1.25rem;
  }

  .cards {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    margin-bottom: 1.5rem;
  }

  @media (max-width: 720px) {
    .cards {
      grid-template-columns: 1fr;
    }
  }

  article {
    background: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: var(--radius);
    padding: 1rem 1.15rem;
  }

  article h3 {
    margin: 0 0 0.5rem;
    font-size: 1rem;
  }

  article p {
    margin: 0 0 0.6rem;
    font-size: 0.9rem;
    color: var(--muted);
  }

  article .note {
    margin-bottom: 0;
    font-size: 0.83rem;
  }

  .reading {
    list-style: none;
    padding: 0;
    margin: 0.5rem 0 0;
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    font-size: 0.9rem;
    color: var(--muted);
  }

  .reading a {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    font-weight: 500;
  }

  code {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.88em;
    color: var(--text);
  }
</style>
