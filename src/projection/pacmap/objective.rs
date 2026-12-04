//! PaCMAP's pair losses and phase weights. Reached from outside the crate
//! only through `raso::__internal`, for raso's own tests.

/// Kind of sample pair, which selects the loss in [`pair_objective_gradient`].
#[derive(Clone, Copy, Debug)]
pub enum PairKind {
    /// Neighbour pair; loss `(1 + d²) / (11 + d²)` in the embedding distance `d`.
    Neighbor,
    /// Mid-near pair; loss `(1 + d²) / (10001 + d²)`.
    MidNear,
    /// Further pair; loss `1 / (2 + d²)`, which repels.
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
