use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

/// Generate isotropic Gaussian blobs.
pub fn make_blobs(
    centers: &[[f64; 2]],
    points_per_cluster: usize,
    std_dev: f64,
    seed: u64,
) -> (Array2<f64>, Vec<i32>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let n = centers.len() * points_per_cluster;
    let mut data = Array2::zeros((n, 2));
    let mut labels = Vec::with_capacity(n);
    let normal = Normal::new(0.0, std_dev).unwrap();

    for (ci, center) in centers.iter().enumerate() {
        for j in 0..points_per_cluster {
            let row = ci * points_per_cluster + j;
            data[[row, 0]] = center[0] + normal.sample(&mut rng);
            data[[row, 1]] = center[1] + normal.sample(&mut rng);
            labels.push(ci as i32);
        }
    }
    (data, labels)
}

/// Generate two interleaving half-circles (moons).
pub fn make_moons(n_per_moon: usize, noise: f64, seed: u64) -> Array2<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, noise).unwrap();
    let n = n_per_moon * 2;
    let mut data = Array2::zeros((n, 2));

    for i in 0..n_per_moon {
        let t = std::f64::consts::PI * (i as f64) / (n_per_moon as f64 - 1.0);
        data[[i, 0]] = t.cos() + normal.sample(&mut rng);
        data[[i, 1]] = t.sin() + normal.sample(&mut rng);
    }
    for i in 0..n_per_moon {
        let t = std::f64::consts::PI * (i as f64) / (n_per_moon as f64 - 1.0);
        data[[n_per_moon + i, 0]] = 1.0 - t.cos() + normal.sample(&mut rng);
        data[[n_per_moon + i, 1]] = 0.5 - t.sin() + normal.sample(&mut rng);
    }
    data
}

/// Generate concentric circles.
pub fn make_circles(n_per_circle: usize, noise: f64, factor: f64, seed: u64) -> Array2<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, noise).unwrap();
    let n = n_per_circle * 2;
    let mut data = Array2::zeros((n, 2));

    for i in 0..n_per_circle {
        let t = 2.0 * std::f64::consts::PI * (i as f64) / (n_per_circle as f64);
        data[[i, 0]] = t.cos() + normal.sample(&mut rng);
        data[[i, 1]] = t.sin() + normal.sample(&mut rng);
    }
    for i in 0..n_per_circle {
        let t = 2.0 * std::f64::consts::PI * (i as f64) / (n_per_circle as f64);
        data[[n_per_circle + i, 0]] = factor * t.cos() + normal.sample(&mut rng);
        data[[n_per_circle + i, 1]] = factor * t.sin() + normal.sample(&mut rng);
    }
    data
}

/// Generate blobs with different densities (different std_dev per cluster).
pub fn make_varying_density_blobs(
    centers: &[[f64; 2]],
    std_devs: &[f64],
    points_per_cluster: usize,
    seed: u64,
) -> Array2<f64> {
    assert_eq!(centers.len(), std_devs.len());
    let mut rng = StdRng::seed_from_u64(seed);
    let n = centers.len() * points_per_cluster;
    let mut data = Array2::zeros((n, 2));

    for (ci, (center, &sd)) in centers.iter().zip(std_devs.iter()).enumerate() {
        let normal = Normal::new(0.0, sd).unwrap();
        for j in 0..points_per_cluster {
            let row = ci * points_per_cluster + j;
            data[[row, 0]] = center[0] + normal.sample(&mut rng);
            data[[row, 1]] = center[1] + normal.sample(&mut rng);
        }
    }
    data
}
