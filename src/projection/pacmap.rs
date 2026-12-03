//! Pairwise Controlled Manifold Approximation Projection (PaCMAP).
//!
//! Uses exact Euclidean neighbors, local density rescaling, second-of-six
//! mid-near sampling, nonneighbor further pairs, and the original three-phase
//! rational losses with Adam. Unlike the authors' approximate-neighbor Python
//! implementation this implementation uses f64 and seeded ChaCha8 sampling.
//! Random Gaussian initialization is used. Exact pair search costs O(n² d)
//! time and O(n²) storage; optimization costs O(n k q) per iteration.
use ndarray::{Array2, ArrayView2};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PacmapError {
    #[error("PaCMAP requires at least two samples and one feature")]
    InvalidShape,
    #[error("n_components and n_neighbors must be positive")]
    InvalidDimensions,
    #[error("input contains nonfinite values")]
    NonFiniteInput,
    #[error("pair ratios must be finite and nonnegative")]
    InvalidRatio,
    #[error("learning rate must be finite and positive")]
    InvalidLearningRate,
    #[error("iteration counts must have a positive, representable sum")]
    InvalidIterations,
    #[error("distance or optimizer state cannot be represented reliably in f64")]
    NumericalOverflow,
}

/// Directed sample pairs; the same unordered pair may occur in both directions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairSet {
    pub neighbors: Vec<[usize; 2]>,
    pub mid_near: Vec<[usize; 2]>,
    pub further: Vec<[usize; 2]>,
}

#[derive(Clone, Copy, Debug)]
pub enum PairKind {
    Neighbor,
    MidNear,
    Further,
}

/// Original phase weights, ordered [neighbor, mid-near, further].
/// Zero-length phases are skipped. After the schedule, final-phase weights apply.
pub fn phase_weights(iter: usize, num_iters: [usize; 3]) -> [f64; 3] {
    if iter < num_iters[0] {
        let ratio = iter as f64 / num_iters[0] as f64;
        [2.0, (1.0 - ratio) * 1000.0 + ratio * 3.0, 1.0]
    } else if iter.saturating_sub(num_iters[0]) < num_iters[1] {
        [3.0, 3.0, 1.0]
    } else {
        [1.0, 0.0, 1.0]
    }
}

/// Return the weighted pair loss and its gradient multiplier: multiplying the
/// second result by `(y_i-y_j)` gives the gradient at endpoint i (negate for j).
/// `squared_distance` must be nonnegative and finite, and weight finite.
pub fn pair_objective_gradient(squared_distance: f64, kind: PairKind, weight: f64) -> (f64, f64) {
    let shifted = 1.0 + squared_distance;
    match kind {
        PairKind::Neighbor => {
            let inv = 1.0 / (10.0 + shifted);
            (weight * (shifted * inv), weight * (20.0 * inv * inv))
        }
        PairKind::MidNear => {
            let inv = 1.0 / (10000.0 + shifted);
            (weight * (shifted * inv), weight * (20000.0 * inv * inv))
        }
        PairKind::Further => {
            let inv = 1.0 / (1.0 + shifted);
            (weight * inv, -weight * 2.0 * inv * inv)
        }
    }
}

/// Seeded exact-neighbor PaCMAP. Ratios round to nearest integers; requested
/// neighbor and sampled-pair counts clamp to available distinct candidates.
/// For fewer than six candidates a mid-near draw uses all available candidates
/// and takes the second closest (the only candidate if just one remains).
///
/// Input distances are normalized globally before local density scaling, so
/// changing input units does not change the effective sigma floor. Distances
/// whose dynamic range cannot be represented after normalization return an
/// error rather than silently treating distinct samples as duplicates. Failures
/// preserve any previously fitted model rather than publishing partial state.
#[derive(Clone, Debug)]
pub struct Pacmap {
    n_components: usize,
    n_neighbors: usize,
    mn_ratio: f64,
    fp_ratio: f64,
    learning_rate: f64,
    num_iters: [usize; 3],
    seed: u64,
    embedding: Option<Array2<f64>>,
    pairs: Option<PairSet>,
}
impl Default for Pacmap {
    fn default() -> Self {
        Self::new()
    }
}
impl Pacmap {
    pub fn new() -> Self {
        Self {
            n_components: 2,
            n_neighbors: 10,
            mn_ratio: 0.5,
            fp_ratio: 2.0,
            learning_rate: 1.0,
            num_iters: [100, 100, 250],
            seed: 0,
            embedding: None,
            pairs: None,
        }
    }
    pub fn n_components(mut self, n: usize) -> Self {
        self.n_components = n;
        self
    }
    pub fn n_neighbors(mut self, n: usize) -> Self {
        self.n_neighbors = n;
        self
    }
    pub fn mn_ratio(mut self, v: f64) -> Self {
        self.mn_ratio = v;
        self
    }
    pub fn fp_ratio(mut self, v: f64) -> Self {
        self.fp_ratio = v;
        self
    }
    pub fn learning_rate(mut self, v: f64) -> Self {
        self.learning_rate = v;
        self
    }
    pub fn num_iters(mut self, v: [usize; 3]) -> Self {
        self.num_iters = v;
        self
    }
    pub fn random_state(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    pub fn embedding(&self) -> Option<&Array2<f64>> {
        self.embedding.as_ref()
    }
    pub fn pairs(&self) -> Option<&PairSet> {
        self.pairs.as_ref()
    }
    pub fn fit(&mut self, data: ArrayView2<'_, f64>) -> Result<&mut Self, PacmapError> {
        let (n, d) = data.dim();
        if n < 2 || d == 0 {
            return Err(PacmapError::InvalidShape);
        }
        if self.n_components == 0 || self.n_neighbors == 0 {
            return Err(PacmapError::InvalidDimensions);
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(PacmapError::InvalidLearningRate);
        }
        if [self.mn_ratio, self.fp_ratio]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(PacmapError::InvalidRatio);
        }
        let total = self
            .num_iters
            .into_iter()
            .try_fold(0_usize, usize::checked_add)
            .filter(|&n| n > 0)
            .ok_or(PacmapError::InvalidIterations)?;
        if !data.iter().all(|v| v.is_finite()) {
            return Err(PacmapError::NonFiniteInput);
        }
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let pairs = sample_pairs(
            data,
            self.n_neighbors,
            self.mn_ratio,
            self.fp_ratio,
            &mut rng,
        )?;
        let mut y = Array2::from_shape_fn((n, self.n_components), |_| {
            let u = rng.random::<f64>().max(f64::MIN_POSITIVE);
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * rng.random::<f64>()).cos() * 1e-4
        });
        let mut adam = Adam::new(y.dim());
        let mut grad = Array2::<f64>::zeros(y.dim());
        for iter in 0..total {
            let weights = phase_weights(iter, self.num_iters);
            grad.fill(0.0);
            for (edges, kind, weight) in [
                (&pairs.neighbors, PairKind::Neighbor, weights[0]),
                (&pairs.mid_near, PairKind::MidNear, weights[1]),
                (&pairs.further, PairKind::Further, weights[2]),
            ] {
                if weight == 0.0 {
                    continue;
                }
                for &[i, j] in edges {
                    let sq = (0..self.n_components)
                        .map(|k| (y[[i, k]] - y[[j, k]]).powi(2))
                        .sum::<f64>();
                    if !sq.is_finite() {
                        return Err(PacmapError::NumericalOverflow);
                    }
                    let (_, mult) = pair_objective_gradient(sq, kind, weight);
                    for k in 0..self.n_components {
                        let g = mult * (y[[i, k]] - y[[j, k]]);
                        grad[[i, k]] += g;
                        grad[[j, k]] -= g;
                    }
                }
            }
            adam.step(&mut y, grad.view(), self.learning_rate)?;
            for mut column in y.columns_mut() {
                let mean = column.iter().map(|v| v / n as f64).sum::<f64>();
                for value in &mut column {
                    *value -= mean;
                }
            }
            if !y.iter().all(|v| v.is_finite()) {
                return Err(PacmapError::NumericalOverflow);
            }
        }
        self.embedding = Some(y);
        self.pairs = Some(pairs);
        Ok(self)
    }
    pub fn fit_transform(&mut self, data: ArrayView2<'_, f64>) -> Result<Array2<f64>, PacmapError> {
        self.fit(data)?;
        Ok(self
            .embedding
            .as_ref()
            .expect("fit populated embedding")
            .clone())
    }
}

struct Adam {
    first: Array2<f64>,
    second: Array2<f64>,
    beta1_power: f64,
    beta2_power: f64,
}
impl Adam {
    fn new(shape: (usize, usize)) -> Self {
        Self {
            first: Array2::zeros(shape),
            second: Array2::zeros(shape),
            beta1_power: 1.0,
            beta2_power: 1.0,
        }
    }
    fn step(
        &mut self,
        position: &mut Array2<f64>,
        gradient: ArrayView2<'_, f64>,
        learning_rate: f64,
    ) -> Result<(), PacmapError> {
        self.beta1_power *= 0.9;
        self.beta2_power *= 0.999;
        let rate = learning_rate * (1.0 - self.beta2_power).sqrt() / (1.0 - self.beta1_power);
        for (((a, m), v), g) in position
            .iter_mut()
            .zip(self.first.iter_mut())
            .zip(self.second.iter_mut())
            .zip(gradient.iter())
        {
            *m += 0.1 * (*g - *m);
            *v += 0.001 * (g * g - *v);
            *a -= rate * *m / (v.sqrt() + 1e-7);
            if !a.is_finite() || !m.is_finite() || !v.is_finite() {
                return Err(PacmapError::NumericalOverflow);
            }
        }
        Ok(())
    }
}

fn sample_pairs(
    data: ArrayView2<'_, f64>,
    requested: usize,
    mn_ratio: f64,
    fp_ratio: f64,
    rng: &mut ChaCha8Rng,
) -> Result<PairSet, PacmapError> {
    let n = data.nrows();
    let k = requested.min(n - 1);
    // Compute differences per pair before scaling. A shared origin can erase
    // local geometry if that origin is a very distant outlier; scaling raw
    // coordinates can also erase variation beside a huge constant column.
    let mut distance = Array2::<f64>::zeros((n, n));
    let mut max_distance = 0.0_f64;
    for i in 0..n {
        for j in i + 1..n {
            let dist = data
                .row(i)
                .iter()
                .zip(data.row(j))
                .fold(0.0_f64, |sum, (&a, &b)| sum.hypot(a - b));
            if !dist.is_finite() {
                return Err(PacmapError::NumericalOverflow);
            }
            distance[[i, j]] = dist;
            distance[[j, i]] = dist;
            max_distance = max_distance.max(dist);
        }
    }
    if max_distance > 0.0 {
        for value in &mut distance {
            let normalized = *value / max_distance;
            if *value > 0.0 && normalized == 0.0 {
                return Err(PacmapError::NumericalOverflow);
            }
            *value = normalized;
        }
    }
    let sorted: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            let mut row: Vec<_> = (0..n).filter(|&j| j != i).collect();
            row.sort_by(|&a, &b| {
                distance[[i, a]]
                    .total_cmp(&distance[[i, b]])
                    .then(a.cmp(&b))
            });
            row
        })
        .collect();
    // Fourth through sixth nearest other samples, or available tail for tiny n.
    let sigma: Vec<_> = (0..n)
        .map(|i| {
            let end = (n - 1).min(6);
            let start = 3.min(end - 1);
            (sorted[i][start..end]
                .iter()
                .map(|&j| distance[[i, j]])
                .sum::<f64>()
                / (end - start) as f64)
                .max(1e-10)
        })
        .collect();
    let mut pairs = PairSet {
        neighbors: Vec::new(),
        mid_near: Vec::new(),
        further: Vec::new(),
    };
    let mn_count = ((k as f64 * mn_ratio).round() as usize).min(n - 1);
    let fp_count = ((k as f64 * fp_ratio).round() as usize).min(n - 1 - k);
    for i in 0..n {
        let mut candidates = sorted[i][..k.saturating_add(50).min(n - 1)].to_vec();
        candidates.sort_by(|&a, &b| {
            let score = |j| distance[[i, j]] / sigma[i].sqrt() / sigma[j].sqrt();
            score(a).total_cmp(&score(b)).then(a.cmp(&b))
        });
        let neighbors = &candidates[..k];
        pairs.neighbors.extend(neighbors.iter().map(|&j| [i, j]));
        let mut remaining: Vec<_> = (0..n).filter(|&j| j != i).collect();
        for _ in 0..mn_count {
            remaining.shuffle(rng);
            let count = remaining.len().min(6);
            let mut drawn = remaining[..count].to_vec();
            drawn.sort_by(|&a, &b| {
                distance[[i, a]]
                    .total_cmp(&distance[[i, b]])
                    .then(a.cmp(&b))
            });
            let picked = drawn[1.min(count - 1)];
            pairs.mid_near.push([i, picked]);
            remaining.retain(|&j| j != picked);
        }
        let mut further: Vec<_> = (0..n)
            .filter(|&j| j != i && !neighbors.contains(&j))
            .collect();
        further.shuffle(rng);
        pairs
            .further
            .extend(further[..fp_count].iter().map(|&j| [i, j]));
    }
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn adam_matches_independent_bias_corrected_scalar_fixture() {
        let mut adam = Adam::new((1, 1));
        let mut position = array![[2.0]];
        // Independent scalar recurrence, beta1=.9, beta2=.999, epsilon=1e-7.
        for (g, expected) in [
            (1.5, 1.3000014757264633),
            (-0.3, 0.9422839615438492),
            (0.2, 0.6100780986545803),
        ] {
            adam.step(&mut position, array![[g]].view(), 0.7).unwrap();
            assert!((position[[0, 0]] - expected).abs() < 1e-12);
        }
    }
}
