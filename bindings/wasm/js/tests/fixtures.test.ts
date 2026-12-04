// The package against raso's reference fixtures (the outputs of scikit-learn,
// hdbscan, pacmap and the rest), so that every getter and method is tied to an
// independent value and not only to the package itself.
import { beforeAll, expect, test } from "bun:test";
import {
  Agglomerative, Dbscan, GaussianMixture, Hdbscan, init, Isomap, KernelPca, KMeans, Mds, Pacmap, Pca, Ppca,
  SpectralEmbedding, Tsne, TruncatedSvd, Umap, type IndexMatrix, type Matrix,
} from "../src/index";

beforeAll(async () => {
  await init(await Bun.file(new URL("../src/wasm/raso_bg.wasm", import.meta.url)).arrayBuffer());
});

const load = (path: string) => Bun.file(new URL(`../../../../tests/fixtures/${path}`, import.meta.url)).json();

function close(actual: ArrayLike<number>, expected: number[] | number[][], tol = 1e-8, scale?: number) {
  const e = (expected as number[]).flat() as number[];
  expect(actual.length).toBe(e.length);
  const s = scale ?? Math.max(...e.map(Math.abs));
  const worst = e.reduce((m, v, i) => Math.max(m, Math.abs(actual[i] - v)), 0);
  expect(worst).toBeLessThanOrEqual(tol * s);
}
/** Columns may each differ by sign; several matrices share one sign per column. */
function columns(actual: Matrix[], expected: number[][][], tol = 1e-8) {
  const e = expected.flat();
  const a = actual.flatMap((m) => Array.from({ length: m.rows }, (_, r) => Array.from(m.data.slice(r * m.cols, (r + 1) * m.cols))));
  expect([a.length, a[0].length]).toEqual([e.length, e[0].length]);
  for (let c = 0; c < e[0].length; c++) {
    const sign = Math.sign(a.reduce((s, row, r) => s + row[c] * e[r][c], 0)) || 1;
    close(a.map((row) => sign * row[c]), e.map((row) => row[c]), tol);
  }
}
const transpose = (m: Matrix): Matrix => ({
  rows: m.cols, cols: m.rows,
  data: Float64Array.from({ length: m.rows * m.cols }, (_, i) => m.data[(i % m.rows) * m.cols + Math.floor(i / m.rows)]),
});
const transposed = (m: number[][]) => m[0].map((_, c) => m.map((row) => row[c]));
const times = (a: Matrix, b: Matrix): number[] => {
  const out: number[] = [];
  for (let r = 0; r < a.rows; r++)
    for (let c = 0; c < b.cols; c++) {
      let s = 0;
      for (let k = 0; k < a.cols; k++) s += a.data[r * a.cols + k] * b.data[k * b.cols + c];
      out.push(s);
    }
  return out;
};
/** Clusters as sorted member lists; negative labels (noise) are left out. */
const partition = (labels: ArrayLike<number>) => {
  const groups = new Map<number, number[]>();
  Array.from(labels).forEach((l, i) => l >= 0 && groups.set(l, [...(groups.get(l) ?? []), i]));
  return [...groups.values()].map(String).sort();
};
const noise = (labels: ArrayLike<number>) => Array.from(labels).flatMap((l, i) => (l < 0 ? [i] : []));
function preservation(x: number[][], y: Matrix, k: number) {
  const near = (rows: ArrayLike<number>[]) => rows.map((a, i) =>
    rows.map((b, j) => [Array.from(a).reduce((s, v, c) => s + (v - b[c]) ** 2, 0), j] as const)
      .filter(([, j]) => j !== i).sort((p, q) => p[0] - q[0]).slice(0, k).map(([, j]) => j));
  const high = near(x);
  const low = near(Array.from({ length: y.rows }, (_, r) => y.data.slice(r * y.cols, (r + 1) * y.cols)));
  return high.reduce((s, row, i) => s + row.filter((j) => low[i].includes(j)).length, 0) / (x.length * k);
}

test("PCA matches scikit-learn", async () => {
  const d = await load("pca/tall.json");
  using m = Pca.fit(d.train, { nComponents: d.n_components });
  close(m.mean, d.mean);
  close(m.explainedVariance, d.explained_variance);
  close(m.explainedVarianceRatio, d.explained_variance_ratio);
  columns([transpose(m.components)], [transposed(d.components)]);
  const scores = [m.transform(d.train), m.transform(d.test)];
  columns(scores, [d.train_scores, d.test_scores]);
  // Every component retained here, so the round trip is exact.
  close(m.inverseTransform(scores[1]).data, d.test);
});

test("truncated SVD matches scikit-learn", async () => {
  const d = await load("truncated_svd/tall.json");
  using m = TruncatedSvd.fit(d.train, { nComponents: d.n_components });
  close(m.singularValues, d.singular_values);
  close(m.explainedVariance, d.explained_variance);
  close(m.explainedVarianceRatio, d.explained_variance_ratio);
  columns([transpose(m.components)], [transposed(d.components)]);
  const test_ = m.transform(d.test);
  columns([m.transform(d.train), test_], [d.train_scores, d.test_scores]);
  close(m.inverseTransform(test_).data, times(test_, m.components));
});

test("kernel PCA matches scikit-learn", async () => {
  const d = await load("kernel_pca/rbf.json");
  using m = KernelPca.fit(d.train, { nComponents: d.n_components, kernel: "rbf", gamma: d.gamma });
  close(m.eigenvalues, d.eigenvalues);
  columns([m.embedding, m.transform(d.test)], [d.train_scores, d.test_scores]);
});

test("PPCA matches the maximum-likelihood solution", async () => {
  const d = await load("ppca/tall.json");
  const want = d.maximum_likelihood;
  using m = Ppca.fit(d.data, { nComponents: d.n_components });
  close([m.noiseVariance], [want.noise_variance]);
  close(m.mean, d.mean);
  const w = m.components;
  close(times(transpose(w), w).map((v, i) => v + (i % (w.cols + 1) === 0 ? m.noiseVariance : 0)), want.covariance);
  close(m.logLikelihoodHistory, [want.log_likelihood]);
  const head = d.data.slice(0, want.reconstruction.length);
  const z = m.transform(head);
  close(m.inverseTransform(z).data, want.reconstruction);
  close(m.observationMean(z).data, want.observation_mean);
});

test("classical MDS matches scikit-learn", async () => {
  const d = await load("mds/euclidean.json");
  using m = Mds.fitDistances(d.distances, { nComponents: d.n_components });
  close(m.eigenvalues.slice(0, d.eigenvalues.length), d.eigenvalues);
  columns([m.embedding], [d.embedding]);
  columns([Mds.fitTransform(d.points, { nComponents: d.n_components })], [d.embedding]);
  columns([Mds.fitTransformDistances(d.distances, { nComponents: d.n_components })], [d.embedding]);
});

test("spectral embedding matches scikit-learn and SciPy", async () => {
  const d = await load("spectral/knn_moons.json");
  using m = SpectralEmbedding.fitAffinity(d.affinity, { nComponents: d.n_components });
  close(m.eigenvalues, d.eigenvalues, 1e-8, 1);
  columns([m.embedding], [d.embedding]);
  close(m.affinity.data, d.affinity);
  const w: number[][] = d.affinity;
  const degree = w.map((row) => row.reduce((a, b) => a + b, 0));
  close(m.normalizedLaplacian.data, w.map((row, i) => row.map((v, j) => (i === j ? 1 : 0) - v / Math.sqrt(degree[i] * degree[j]))), 1e-12, 1);
  using graph = SpectralEmbedding.fit(d.data, { nComponents: d.n_components, nNeighbors: d.n_neighbors });
  columns([graph.embedding], [d.embedding]);
  columns([SpectralEmbedding.fitTransform(d.data, { nComponents: d.n_components, nNeighbors: d.n_neighbors })], [d.embedding]);
  columns([SpectralEmbedding.fitTransformAffinity(d.affinity, { nComponents: d.n_components })], [d.embedding]);
});

test("Isomap matches scikit-learn", async () => {
  const d = await load("isomap/s_curve.json");
  using m = Isomap.fit(d.train, { nNeighbors: d.n_neighbors, nComponents: d.n_components });
  close(m.geodesicDistances.data, d.geodesics);
  close(m.eigenvalues.slice(0, d.n_components), d.eigenvalues);
  columns([m.embedding, m.transform(d.test)], [d.train_scores, d.test_scores]);
});

test("PaCMAP: pair counts per sample and quality within the reference's spread", async () => {
  const d = await load("quality/pacmap_blobs.json");
  using m = Pacmap.fit(d.data, { randomState: 3 });
  const n = d.data.length;
  const first = (p: IndexMatrix) => Array.from({ length: p.rows }, (_, r) => p.data[2 * r]);
  // 10 neighbours, 10 * 0.5 mid-near and 10 * 2 further pairs per sample.
  for (const [pairs, k] of [[m.pairNeighbors, 10], [m.pairMidNear, 5], [m.pairFurther, 20]] as const) {
    expect(pairs.rows).toBe(n * k);
    expect(first(pairs)).toEqual(Array.from({ length: n * k }, (_, r) => Math.floor(r / k)));
  }
  const key = (p: IndexMatrix) => Array.from({ length: p.rows }, (_, r) => `${p.data[2 * r]} ${p.data[2 * r + 1]}`);
  const near = new Set(key(m.pairNeighbors));
  expect(key(m.pairFurther).filter((k) => near.has(k))).toEqual([]);
  const ref = d.reference_pca_init.preservation;
  expect(Math.abs(preservation(d.data, m.embedding, d.neighbors) - ref.mean)).toBeLessThanOrEqual(ref.margin);
});

test("t-SNE: quality and KL divergence near the reference", async () => {
  const d = await load("quality/tsne_blobs.json");
  using m = Tsne.fit(d.data, { perplexity: d.perplexity, learningRate: d.learning_rate, nIter: d.iterations, randomState: 3 });
  const keep = d.reference.preservation;
  expect(Math.abs(preservation(d.data, m.embedding, d.neighbors) - keep.mean)).toBeLessThanOrEqual(keep.margin);
  const kl = d.reference.kl_divergence;
  // Twice the 20-seed spread: one seed is judged here.
  expect(Math.abs(m.klDivergence - kl.mean)).toBeLessThanOrEqual(2 * kl.margin);
});

test("UMAP: quality, and transform lands training rows near their own place", async () => {
  const d = await load("umap/blobs.json");
  using m = Umap.fit(d.data, { randomState: 3 });
  const keep = d.reference_spectral_init.preservation;
  const y = m.embedding;
  expect(Math.abs(preservation(d.data, y, d.neighbors) - keep.mean)).toBeLessThanOrEqual(keep.margin);
  const z = m.transform(d.data);
  const span = Math.max(...y.data) - Math.min(...y.data);
  const error = Array.from({ length: y.rows }, (_, r) => Math.hypot(z.data[2 * r] - y.data[2 * r], z.data[2 * r + 1] - y.data[2 * r + 1]));
  expect(error.sort((a, b) => a - b)[y.rows >> 1]).toBeLessThan(0.15 * span);
});

test("HDBSCAN matches the hdbscan package", async () => {
  const d = await load("hdbscan/blobs.json");
  const run = d.runs[0];
  const want = run.references.hdbscan;
  using m = Hdbscan.fit(d.data, { minClusterSize: run.min_cluster_size, minSamples: run.min_samples });
  expect(noise(m.labels)).toEqual(noise(want.labels));
  expect(partition(m.labels)).toEqual(partition(want.labels));
  close(m.probabilities, want.probabilities, 1e-9, 1);
  const ours = m.labels;
  const persistence = m.clusterPersistence;
  ours.forEach((l, i) => l >= 0 && expect(persistence[l]).toBeCloseTo(want.persistence[want.labels[i]], 9));
  expect(persistence.length).toBe(want.persistence.length);
});

test("k-means follows scikit-learn's traced iteration", async () => {
  const d = await load("kmeans/trace_separated.json");
  const run = d.runs[0];
  using m = KMeans.fit(d.data, { nClusters: d.init.length, initCenters: d.init, tol: 0, maxIter: run.max_iter });
  expect(Array.from(m.labels)).toEqual(run.labels);
  close(m.clusterCenters.data, run.centers);
  close([m.inertia], [run.inertia]);
  expect(m.nIter).toBe(run.n_iter);
  const distance = m.transform(d.data);
  const centers: number[][] = run.centers;
  close(distance.data, d.data.map((x: number[]) => centers.map((c) => Math.hypot(...x.map((v, i) => v - c[i])))), 1e-8);
  expect(Array.from(m.predict(d.data))).toEqual(run.labels);
});

test("DBSCAN matches scikit-learn", async () => {
  const d = await load("dbscan/blobs.json");
  const run = d.runs[0];
  using m = Dbscan.fit(d.data, { eps: run.eps, minSamples: run.min_samples });
  expect(Array.from(m.labels)).toEqual(run.labels);
  expect(Array.from(m.coreSampleIndices)).toEqual(run.core);
});

test("agglomerative merges, heights and cuts match the references", async () => {
  const d = await load("agglomerative/blobs.json");
  const run = d.runs[0];
  const want = run.references.scipy;
  const k = d.cuts[1];
  using m = Agglomerative.fit(d.data, { linkage: run.linkage, metric: run.metric, nClusters: k });
  close(m.distances, want.distances);
  expect(Array.from(m.children.data)).toEqual(want.children.flat());
  expect(partition(m.labels)).toEqual(partition(run.references.sklearn.labels[1]));
  expect([...new Set(m.labels)].sort()).toEqual(Array.from({ length: k }, (_, i) => i));
  expect(Array.from(Agglomerative.fitPredict(d.data, { linkage: run.linkage, metric: run.metric, nClusters: k }))).toEqual(Array.from(m.labels));
});

test("Gaussian mixture follows scikit-learn from a given start", async () => {
  const d = await load("gmm/trace_separated.json");
  const run = d.runs[0];
  const p: number[][][] = run.precisions_init;
  const state = run.states[2];
  using m = GaussianMixture.fit(d.data, {
    nComponents: p.length, weightsInit: run.weights_init, meansInit: run.means_init,
    precisionsInit: { type: "full", data: p.flat(2), shape: [p.length, p[0].length, p[0].length] },
    regCovar: 0, maxIter: state.n_iter, tol: 0,
  });
  close(m.weights, state.weights);
  close(m.means.data, state.means);
  expect(m.covariances.shape).toEqual([p.length, p[0].length, p[0].length]);
  close(m.covariances.data, state.covariances.flat(2));
  expect(m.nIter).toBe(state.n_iter);
  expect(m.converged).toBe(false);
  const scores = m.scoreSamples(d.data);
  const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
  close([mean], [state.score]);
  close([m.lowerBound], [mean]);
  const proba = m.predictProba(d.data);
  const labels = Array.from(m.predict(d.data));
  expect(labels).toEqual(Array.from({ length: proba.rows }, (_, r) => {
    const row = Array.from(proba.data.slice(r * proba.cols, (r + 1) * proba.cols));
    return row.indexOf(Math.max(...row));
  }));
  // k - 1 weights, k * d means and k * d (d + 1) / 2 covariance parameters.
  const [c, dim] = [p.length, p[0].length];
  const free = c - 1 + c * dim + (c * dim * (dim + 1)) / 2;
  const total = mean * scores.length;
  close([m.aic(d.data)], [-2 * total + 2 * free]);
  close([m.bic(d.data)], [-2 * total + free * Math.log(scores.length)]);
});
