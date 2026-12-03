<script lang="ts">
  import type { Dataset } from "../datasets";
  import { compareProjections, METHODS, type ProjectionMethod, type ProjectionOptions, type ProjectionResult } from "../projection";
  import * as wasm from "../../wasm/raso_wasm";
  import { cluster, CLUSTER_METHODS, type ClusterMethod } from "../clustering";
  import Scatter from "./Scatter.svelte";
  let { dataset, ready, options, initializationError = null }: { dataset: Dataset; ready: boolean; options: ProjectionOptions; initializationError?: string | null } = $props();
  let methodA = $state<ProjectionMethod>("pca");
  let methodB = $state<ProjectionMethod>("umap");
  let result = $state<{ a: ProjectionResult; b: ProjectionResult } | null>(null);
  let clusterMethod = $state<ClusterMethod>("hdbscan");
  let nClusters = $state(4);
  let eps = $state(1);
  let minSamples = $state(5);
  let clusterMetric = $state("euclidean");
  let linkage = $state("ward");
  let covarianceType = $state("full");
  let clusterTime = $state(0);
  let gmmConverged = $state(true);
  let labels = $state<number[]>([]);
  let error = $state<string | null>(null);
  let busy = $state(false);
  let highlighted = $state<number | null>(null);
  let iterations = $state(300);
  let neighbors = $state(30);
  let kernel = $state<"rbf" | "poly" | "cosine">("rbf");
  let gamma = $state(0.1);
  let pacmapIterations = $state(450);
  const descriptions: Record<ProjectionMethod, string> = {
    svd: "Uncentered linear axes preserve the strongest directions, including the mean. Useful for latent semantic analysis of dense matrices.",
    kernel_pca: "PCA in a nonlinear feature space defined by the selected kernel. Gamma changes the scale of RBF and polynomial similarities.",
    spectral: "Laplacian eigenvectors preserve a connected neighborhood graph. Global gaps are not original distances.",
    isomap: "Shortest paths approximate manifold distances, then classical MDS lays them out. Disconnected graphs need more neighbors.",
    pacmap: "Neighbor, mid-near and further pairs balance local and global structure through three optimization phases. Seeded random initialization.",
    pca: "Orthonormal axes maximize retained variance. Distances along the axes stay in input units.",
    ppca: "EM fits a linear latent-variable model with isotropic noise. Plotted coordinates are posterior latent means.",
    mds: "Classical MDS preserves Euclidean distances. On these feature datasets it agrees with PCA up to rotation/reflection.",
    umap: "A neighborhood graph becomes a nonlinear layout. Cluster gaps and global distances need cautious interpretation.",
    tsne: "Matches Gaussian high-D affinities to a heavy-tailed Student-t 2D layout; strong local clusters, non-metric global gaps.",
  };
  $effect(() => {
    const ds = dataset, a = methodA, b = methodB;
    const settings = { ...options, ppcaMaxIter: iterations, graphNeighbors: neighbors, kernel, kernelGamma: gamma, pacmapIter: pacmapIterations };
    const cm = clusterMethod;
    const clusterOptions = {nClusters,eps,minSamples,minClusterSize:ds.defaults.minClusterSize,metric:clusterMetric,linkage,covarianceType,seed:42};
    if (!ready) return;
    busy = true; error = null; highlighted = null;
    // Let the status paint before running the small, synchronous WASM examples.
    const task = setTimeout(() => {
      try {
        const clustering = cluster(cm, ds, clusterOptions, wasm);
        const next = compareProjections(a, b, ds, settings, wasm);
        labels = clustering.labels; clusterTime = clustering.elapsedMs; gmmConverged = clustering.converged ?? true; result = next;
      } catch (err) {
        result = null; error = String(err);
      } finally { busy = false; }
    }, 0);
    return () => clearTimeout(task);
  });
</script>
<section aria-label="Projection comparison" class="comparison" aria-busy={busy}>
  <h2>Compare two methods</h2>
  <p>Same {dataset.nSamples} points, two projections side by side. Choose A and B, then hover a point to find it in both views.</p>
  <div class="selectors">
    <label>A
      <select aria-label="Method A" value={methodA} onchange={(e) => { methodA = e.currentTarget.value as ProjectionMethod; }}>
        {#each METHODS as method}<option value={method.id}>{method.label}</option>{/each}
      </select>
    </label>
    <label>B
      <select aria-label="Method B" value={methodB} onchange={(e) => { methodB = e.currentTarget.value as ProjectionMethod; }}>
        {#each METHODS as method}<option value={method.id}>{method.label}</option>{/each}
      </select>
    </label>
    <label>Graph neighbors
      <input aria-label="Graph neighbors" type="number" min="1" max={dataset.nSamples - 1} bind:value={neighbors} />
    </label>
    {#if methodA === "kernel_pca" || methodB === "kernel_pca"}
      <label>Kernel<select aria-label="Kernel" bind:value={kernel}><option value="rbf">RBF</option><option value="poly">Polynomial (degree 3)</option><option value="cosine">Cosine</option></select></label>
      {#if kernel !== "cosine"}<label>Gamma<input aria-label="Kernel gamma" type="number" min="0.000001" step="0.1" bind:value={gamma} /></label>{/if}
    {/if}
    {#if methodA === "pacmap" || methodB === "pacmap"}
      <label>PaCMAP iterations<select aria-label="PaCMAP iterations" bind:value={pacmapIterations}><option value={90}>90</option><option value={450}>450</option><option value={900}>900</option></select></label>
    {/if}
    {#if methodA === "ppca" || methodB === "ppca"}
      <label>PPCA iteration cap
        <select aria-label="PPCA iteration cap" value={iterations} onchange={(e) => { iterations = Number(e.currentTarget.value); }}>
          <option value={100}>100</option><option value={300}>300</option><option value={1000}>1000</option>
        </select>
      </label>
    {/if}
  </div>
  <div class="selectors">
    <label>Clustering method<select aria-label="Clustering method" bind:value={clusterMethod}>
      {#each CLUSTER_METHODS as method}<option value={method.id}>{method.label}</option>{/each}
    </select></label>
    {#if ["kmeans","agglomerative","gmm"].includes(clusterMethod)}
      <label>Clusters<input aria-label="Cluster count" type="number" min="1" max={dataset.nSamples} bind:value={nClusters} /></label>
    {/if}
    {#if clusterMethod === "dbscan"}
      <label>Radius ε<input aria-label="DBSCAN radius" type="number" min="0.000001" step="0.1" bind:value={eps} /></label>
      <label>Min samples<input aria-label="DBSCAN min samples" type="number" min="1" bind:value={minSamples} /></label>
    {/if}
    {#if clusterMethod === "agglomerative"}
      <label>Linkage<select aria-label="Linkage" bind:value={linkage}><option value="ward">Ward</option><option value="complete">Complete</option><option value="average">Average</option><option value="single">Single</option></select></label>
    {/if}
    {#if clusterMethod === "dbscan" || clusterMethod === "agglomerative"}
      <label>Cluster metric<select aria-label="Cluster metric" bind:value={clusterMetric}><option value="euclidean">Euclidean</option><option value="cosine">Cosine</option><option value="manhattan">Manhattan</option></select></label>
      {#if clusterMethod === "agglomerative" && linkage === "ward"}<span class="note">Ward requires Euclidean distance.</span>{/if}
    {/if}
    {#if clusterMethod === "gmm"}
      <label>Covariance<select aria-label="Covariance" bind:value={covarianceType}><option value="full">Full</option><option value="diag">Diagonal</option><option value="spherical">Spherical</option><option value="tied">Tied</option></select></label>
    {/if}
  </div>
  <p class="status" role="status">{!ready ? "Loading…" : busy ? "Computing both projections…" : highlighted !== null ? `Point #${highlighted} highlighted in both views` : "Each view fits its own scale; axis aspect ratio is preserved."}</p>
  {#if error || (!ready && initializationError)}<p role="alert" class="error">{error ?? initializationError}</p>{/if}
  {#if result}
    <p class="timing">Shared clustering: {clusterTime.toFixed(1)} ms{#if !gmmConverged} · GMM reached its iteration cap; the fit has not converged.{/if}</p>
    <div class="panels" class:busy>
      {#each [{ side: "A", projection: result.a }, { side: "B", projection: result.b }] as panel}
        <article>
          <header><strong>{panel.side} · {METHODS.find(m => m.id === panel.projection.method)?.label}</strong><span class="timing">{panel.projection.elapsedMs.toFixed(1)} ms</span></header>
          <Scatter coords={panel.projection.coords} {labels} {highlighted} onhighlight={(i) => { highlighted = i; }} title={`${panel.side}: ${panel.projection.method} projection of ${dataset.label}`} />
          <p>{descriptions[panel.projection.method]}</p>
          {#if panel.projection.dimensions === 1}<p class="note">1 output dimension; the vertical coordinate is zero.{#if panel.projection.method === "ppca"} PPCA requires fewer latent dimensions than input features.{/if}</p>{/if}
        </article>
      {/each}
    </div>
  {/if}
  <p class="footnote">Colors are shared {CLUSTER_METHODS.find(m => m.id === clusterMethod)?.label} labels fitted to the original features; gray means noise. HDBSCAN uses dataset defaults; k-Means and GMM use seed 42. DBSCAN radius is measured in the selected input-space metric. Clustering is computed once for both views. Timing measures projection calls, including their JS/WASM boundary, on this device. Dense eigensolvers are exact to numerical tolerance; PPCA uses EM (relative likelihood tolerance {options.ppcaTol}) and may reach its iteration cap; Graph neighbors applies to spectral embedding, Isomap and PaCMAP; UMAP uses its sidebar controls. Spectral embedding and Isomap require a connected graph: increase neighbors if a disconnected-graph error appears. Kernel PCA, spectral embedding and Isomap use dense matrices and are intended here for small datasets.</p>
</section>
<style>
  .comparison { min-width: 0; padding: 1.2rem; border: 1px solid var(--panel-border); border-radius: 12px; background: var(--panel); }
  h2 { margin: 0 0 .5rem; font-size: 1.35rem; }
  p { color: var(--muted); font-size: .85rem; line-height: 1.55; }
  .selectors { display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }
  label { display: flex; align-items: center; gap: .5rem; font-weight: 600; font-size: .85rem; }
  input { width: 5rem; color: var(--text); background: #161b22; border: 1px solid var(--panel-border); padding: .5rem; border-radius: 6px; }
  select { color: var(--text); background: #161b22; border: 1px solid var(--panel-border); padding: .5rem; border-radius: 6px; }
  .status { min-height: 1.5rem; }
  .panels { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: .8rem; }
  .busy { opacity: .45; pointer-events: none; }
  article { min-width: 0; border: 1px solid var(--panel-border); border-radius: 10px; overflow: hidden; }
  header { display: flex; justify-content: space-between; align-items: center; gap: .5rem; padding: .8rem; font-size: .85rem; }
  .timing { white-space: nowrap; font-variant-numeric: tabular-nums; color: #79c0ff; }
  article p { padding: 0 .8rem; }
  .footnote { font-size: .75rem; }
  .error { color: #ff7b72; }
  .note { color: #e3b341; }
  @media (max-width: 700px) { .panels { grid-template-columns: 1fr; } }
</style>
