<script lang="ts">
  import { CLUSTER_METHODS, type ClusterOptions } from "../clustering";
  import { clusteringSummary } from "../summary";
  import type { Coloring } from "../playground";
  let {
    method = $bindable(),
    options = $bindable(),
    truth = null,
    suggestedEps = null,
  }: {
    method: Coloring;
    options: ClusterOptions;
    /** What the dataset's own truth is called ("The dataset's own groups"), or null if it has none. */
    truth?: string | null;
    /** A DBSCAN radius worked out from the data, if there is one. */
    suggestedEps?: { radius: number; rows: number } | null;
  } = $props();
  const summary = $derived(
    method !== "none" && method !== "truth" ? clusteringSummary(method, options) : "",
  );
</script>

<section class="control-card">
  <label
    >Color by<select aria-label="Color by" bind:value={method}
      >{#if truth}<option value="truth">{truth}</option
        >{/if}<option value="none">None — one color</option
      ><optgroup label="A clustering fitted to the data"
        >{#each CLUSTER_METHODS as m}<option value={m.id}>{m.label}</option
          >{/each}</optgroup
      ></select
    ></label
  >
  <p class="hint">
    {#if method === "truth"}These colors are the answer the dataset was generated
      with. No method computed them; use them to judge a projection or a
      clustering.{:else}Groups are fitted to the selected original
      features, before projection. {method === "none"
        ? "All points use one color."
        : "Gray points are noise."}{/if}
  </p>
  {#if method === "dbscan" && suggestedEps !== null}<p class="hint">
      Suggested radius for these data and {options.metric} distance:
      <button
        type="button"
        class="linklike"
        title="Use this radius"
        onclick={() => (options.eps = suggestedEps.radius)}>{suggestedEps.radius}</button
      >. At it, 95% of {suggestedEps.rows.toLocaleString("en-US")} sampled points have at least
      {options.minSamples} points within reach, themselves included. A starting point, not an answer.
    </p>{/if}
  {#if method === "dbscan" && suggestedEps === null}<p class="hint">
      No radius is suggested: it needs a minimum samples of 2 or more, no more than the number of rows,
      points that do not all coincide, and distances small and large enough to compute.
    </p>{/if}
  {#if method !== "none" && method !== "truth"}<details class="settings">
    <summary>Settings<small>{summary}</small></summary>
  {#if ["kmeans", "agglomerative", "gmm"].includes(method)}<label
      >Number of clusters<input
        aria-label="Cluster count"
        type="number"
        min="1"
        step="1"
        bind:value={options.nClusters}
      /></label
    >{/if}
  {#if method === "dbscan"}<label
      >Neighborhood radius<input
        aria-label="DBSCAN radius"
        type="number"
        min="0.000001"
        step="0.1"
        bind:value={options.eps}
      /></label
    >{/if}
  {#if method === "hdbscan"}
    <label
      >Minimum cluster size<input
        aria-label="Minimum cluster size"
        type="number"
        min="2"
        step="1"
        bind:value={options.minClusterSize}
      /></label
    >
    <label
      >Selection<select bind:value={options.selection}
        ><option value="eom">Persistent groups</option><option value="leaf"
          >Smallest groups</option
        ></select
      ></label
    >
    <label
      >Merge radius<input
        type="number"
        min="0"
        step="0.1"
        bind:value={options.clusterEpsilon}
      /></label
    >
    <label class="check"
      ><input type="checkbox" bind:checked={options.allowSingle} />Allow a
      single cluster</label
    >
  {/if}
  {#if ["dbscan", "hdbscan"].includes(method)}<label
      >Minimum samples<input
        aria-label="Minimum samples"
        type="number"
        min="1"
        step="1"
        bind:value={options.minSamples}
      /></label
    >{/if}
  {#if method === "hdbscan"}<p class="hint">
      Minimum samples is limited to one fewer than the number of rows.
    </p>{/if}
  {#if method === "agglomerative"}<label
      >Linkage<select aria-label="Linkage" bind:value={options.linkage}
        ><option value="ward">Ward</option><option value="complete"
          >Complete</option
        ><option value="average">Average</option><option value="single"
          >Single</option
        ></select
      ></label
    >{/if}
  {#if ["dbscan", "hdbscan", "agglomerative"].includes(method)}<label
      >Distance<select aria-label="Cluster distance" bind:value={options.metric}
        ><option value="euclidean">Euclidean</option><option value="cosine"
          >Cosine</option
        ><option value="manhattan">Manhattan</option></select
      ></label
    >{#if method === "agglomerative" && options.linkage === "ward"}<p
        class="hint"
      >
        Ward requires Euclidean distance.
      </p>{/if}{/if}
  {#if method === "gmm"}
    <label
      >Covariance<select
        aria-label="Covariance"
        bind:value={options.covarianceType}
        ><option value="diag">Diagonal</option><option value="full">Full</option
        ><option value="spherical">Spherical</option><option value="tied"
          >Tied</option
        ></select
      ></label
    >
    <label
      >Regularization<input
        type="number"
        min="0"
        step="0.000001"
        bind:value={options.regCovar}
      /></label
    >
  {/if}
  {#if ["kmeans", "gmm"].includes(method)}
    <label
      >Restarts<input
        aria-label="Clustering restarts"
        type="number"
        min="1"
        step="1"
        bind:value={options.nInit}
      /></label
    >
    <label
      >Iteration limit<input
        type="number"
        min="1"
        step="1"
        bind:value={options.maxIter}
      /></label
    >
    <label
      >Convergence tolerance<input
        type="number"
        min="0"
        step="0.0001"
        bind:value={options.tol}
      /></label
    >
    <label
      >Random seed<input
        aria-label="Clustering seed"
        type="number"
        min="0"
        max="4294967295"
        step="1"
        bind:value={options.seed}
      /></label
    >
  {/if}
  </details>{/if}
</section>
