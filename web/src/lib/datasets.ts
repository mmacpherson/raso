export interface Dataset {
  id: string;
  label: string;
  summary: string;
  nSamples: number;
  nFeatures: number;
  data: Float64Array;
  /** Optional ground-truth group or continuous color coordinate (0..1) for reference. */
  truth: number[];
  /** Suggested defaults that show the dataset clearly. */
  defaults: {
    nNeighbors: number;
    minDist: number;
    minClusterSize: number;
    clusterOnUmap: boolean;
  };
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function makeHighDimBlobs(): Dataset {
  const rng = mulberry32(42);
  const nClusters = 5;
  const perCluster = 48;
  const nFeatures = 10;
  const nSamples = nClusters * perCluster;
  const data = new Float64Array(nSamples * nFeatures);
  const truth: number[] = [];

  const centers: number[][] = [];
  for (let c = 0; c < nClusters; c++) {
    const center: number[] = [];
    for (let d = 0; d < nFeatures; d++) {
      center.push((rng() - 0.5) * 14);
    }
    centers.push(center);
  }

  let idx = 0;
  for (let c = 0; c < nClusters; c++) {
    for (let i = 0; i < perCluster; i++) {
      for (let d = 0; d < nFeatures; d++) {
        data[idx * nFeatures + d] = centers[c][d] + normal(rng) * 0.9;
      }
      truth.push(c);
      idx++;
    }
  }

  return {
    id: "blobs-10d",
    label: "10D Blobs",
    summary: "240 points across 5 Gaussian clusters in 10 dimensions — flattened to 2D by UMAP.",
    nSamples,
    nFeatures,
    data,
    truth,
    defaults: { nNeighbors: 15, minDist: 0.1, minClusterSize: 10, clusterOnUmap: true },
  };
}

function makeSwissRoll(): Dataset {
  const rng = mulberry32(7);
  const nSamples = 240;
  const nFeatures = 3;
  const data = new Float64Array(nSamples * nFeatures);
  const truth: number[] = [];

  for (let i = 0; i < nSamples; i++) {
    const t = 1.5 * Math.PI * (1 + 2 * (i / nSamples));
    const y = rng() * 10;
    data[i * 3 + 0] = t * Math.cos(t) + normal(rng) * 0.35;
    data[i * 3 + 1] = y + normal(rng) * 0.35;
    data[i * 3 + 2] = t * Math.sin(t) + normal(rng) * 0.35;
    truth.push(i / nSamples);
  }

  return {
    id: "swiss-roll",
    label: "3D Swiss Roll",
    summary: "240 points on a rolled 2D manifold in 3D space — UMAP unrolls local neighborhoods.",
    nSamples,
    nFeatures,
    data,
    truth,
    defaults: { nNeighbors: 12, minDist: 0.2, minClusterSize: 12, clusterOnUmap: true },
  };
}

function makeMoons(): Dataset {
  const rng = mulberry32(13);
  const perMoon = 110;
  const nSamples = perMoon * 2;
  const data = new Float64Array(nSamples * 2);
  const truth: number[] = [];

  for (let i = 0; i < perMoon; i++) {
    const angle = (Math.PI * i) / perMoon;
    data[i * 2 + 0] = Math.cos(angle) + normal(rng) * 0.06;
    data[i * 2 + 1] = Math.sin(angle) + normal(rng) * 0.06;
    truth.push(0);

    const j = perMoon + i;
    data[j * 2 + 0] = 1 - Math.cos(angle) + normal(rng) * 0.06;
    data[j * 2 + 1] = 0.5 - Math.sin(angle) + normal(rng) * 0.06;
    truth.push(1);
  }

  return {
    id: "moons",
    label: "Two Moons",
    summary: "220 points in two interleaving non-convex arcs — where k-means fails and HDBSCAN shines.",
    nSamples,
    nFeatures: 2,
    data,
    truth,
    defaults: { nNeighbors: 12, minDist: 0.1, minClusterSize: 8, clusterOnUmap: false },
  };
}

function makeVaryingDensity(): Dataset {
  const rng = mulberry32(99);
  const specs = [
    { cx: 0, cy: 0, std: 0.35, n: 65 },
    { cx: 7, cy: 6, std: 1.35, n: 75 },
    { cx: 13, cy: 0, std: 0.65, n: 65 },
  ];
  const nNoise = 18;
  const nSamples = specs.reduce((acc, s) => acc + s.n, 0) + nNoise;
  const data = new Float64Array(nSamples * 2);
  const truth: number[] = [];

  let idx = 0;
  specs.forEach((s, ci) => {
    for (let i = 0; i < s.n; i++) {
      data[idx * 2 + 0] = s.cx + normal(rng) * s.std;
      data[idx * 2 + 1] = s.cy + normal(rng) * s.std;
      truth.push(ci);
      idx++;
    }
  });
  for (let i = 0; i < nNoise; i++) {
    data[idx * 2 + 0] = -3 + rng() * 19;
    data[idx * 2 + 1] = -4 + rng() * 14;
    truth.push(-1);
    idx++;
  }

  return {
    id: "varying-density",
    label: "Varying Density + Noise",
    summary: "Three clusters at different densities plus scattered noise — HDBSCAN adapts per cluster.",
    nSamples,
    nFeatures: 2,
    data,
    truth,
    defaults: { nNeighbors: 15, minDist: 0.1, minClusterSize: 8, clusterOnUmap: false },
  };
}

export const DATASETS: Dataset[] = [
  makeHighDimBlobs(),
  makeSwissRoll(),
  makeMoons(),
  makeVaryingDensity(),
];
