<script lang="ts">
  import { projectionSummary } from "../summary";
  import {
    METHODS,
    tsneExaggerationIterations,
    type ProjectionMethod,
    type ProjectionOptions,
  } from "../projection";
  let {
    heading,
    method = $bindable(),
    options = $bindable(),
  }: {
    heading: string;
    method: ProjectionMethod;
    options: ProjectionOptions;
  } = $props();
  const hasSettings = $derived(!["pca", "svd", "mds", "ppca"].includes(method));
  const summary = $derived(projectionSummary(method, options));
  // A fresh seed draws the layout again.
  const reroll = () => (options.seed = Math.floor(Math.random() * 2 ** 32));
</script>

<section class="control-card">
  <h3>{heading}</h3>
  <label
    >Method<select aria-label={heading} bind:value={method}
      >{#each METHODS as m}<option value={m.id}>{m.label}</option
        >{/each}</select
    ></label
  >
  {#if ["pca", "svd", "mds"].includes(method)}<p class="hint">
      {method === "pca"
        ? "Find the directions with the most variation."
        : method === "svd"
          ? "Find strong directions without subtracting the mean."
          : "Lay out points to preserve their distances."} No additional settings.
    </p>{/if}
  {#if method === "ppca"}<p class="hint">
      Probabilistic PCA: principal directions plus a noise level, fitted in
      closed form. No additional settings.
    </p>{/if}
  {#if hasSettings}<details class="settings">
    <summary>Settings<small>{summary}</small></summary>
  {#if method === "umap"}
    <label
      >Neighbors<input
        aria-label={`${heading} neighbors`}
        type="number"
        min="1"
        step="1"
        bind:value={options.nNeighbors}
      /></label
    >
    <label
      >Minimum spacing<input
        aria-label={`${heading} minimum spacing`}
        type="number"
        min="0"
        max="1"
        step="0.05"
        bind:value={options.minDist}
      /></label
    >
    <label
      >Iterations<input
        aria-label={`${heading} iterations`}
        type="number"
        min="1"
        step="1"
        bind:value={options.nEpochs}
      /></label
    >
  {/if}
  {#if ["spectral", "isomap", "pacmap"].includes(method)}
    <label
      >Neighbors<input
        aria-label={`${heading} neighbors`}
        type="number"
        min="1"
        step="1"
        bind:value={options.graphNeighbors}
      /></label
    >
    <p class="hint">
      Neighbor counts are limited to the available rows. {method !== "pacmap"
        ? "If groups are disconnected, try more neighbors."
        : ""}
    </p>
  {/if}
  {#if method === "pacmap"}<label
      >Iterations<input
        aria-label={`${heading} iterations`}
        type="number"
        min="3"
        step="1"
        bind:value={options.pacmapIter}
      /></label
    >{/if}
  {#if method === "tsne"}
    <label
      >Perplexity<input
        type="number"
        min="1"
        step="1"
        bind:value={options.tsnePerplexity}
      /></label
    >
    <label
      >Iterations<input
        aria-label={`${heading} iterations`}
        type="number"
        min="1"
        step="1"
        bind:value={options.tsneIter}
      /></label
    >
    <p class="hint">
      Early exaggeration takes the first 250 iterations. It is shortened to leave
      250 to refine the layout, and skipped at 250 iterations or fewer. This run:
      {tsneExaggerationIterations(options.tsneIter || 0)} exaggerated.
    </p>
  {/if}
  {#if ["umap", "tsne"].includes(method)}<label
      >Distance<select bind:value={options.metric}
        ><option value="euclidean">Euclidean</option><option value="cosine"
          >Cosine</option
        ><option value="manhattan">Manhattan</option></select
      ></label
    >{/if}
  {#if method === "kernel_pca"}
    <label
      >Kernel<select
        aria-label={`${heading} kernel`}
        bind:value={options.kernel}
        ><option value="rbf">RBF</option><option value="poly">Polynomial</option
        ><option value="cosine">Cosine</option></select
      ></label
    >
    {#if options.kernel !== "cosine"}<label
        >Gamma<input
          type="number"
          min="0.000001"
          step="0.1"
          bind:value={options.kernelGamma}
        /></label
      >{/if}
    {#if options.kernel === "poly"}<label
        >Degree<input
          type="number"
          min="1"
          step="1"
          bind:value={options.kernelDegree}
        /></label
      >{/if}
  {/if}
  {#if ["umap", "tsne", "pacmap"].includes(method)}<label
      >Random seed<span class="seed"
        ><input
          aria-label={`${heading} seed`}
          type="number"
          min="0"
          max="4294967295"
          step="1"
          bind:value={options.seed}
        /><button
          type="button"
          class="reroll"
          aria-label={`${heading}: draw again with a new seed`}
          title="Draw again with a new seed"
          onclick={reroll}>↻</button
        ></span
      ></label
    >{/if}
  </details>{/if}
</section>
