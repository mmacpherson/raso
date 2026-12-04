mod cluster;
pub use cluster::*;
mod dr_suite;
pub use dr_suite::*;
use ndarray::ArrayView2;
use raso::cluster::hdbscan::{ClusterSelectionMethod, DistanceMetric as HdbscanMetric, Hdbscan};
use raso::projection::umap::{DistanceMetric as UmapMetric, Umap};
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HdbscanOutput {
    labels: Vec<i32>,
    probabilities: Vec<f64>,
    cluster_persistence: Vec<f64>,
}

fn parse_umap_metric(metric: &str) -> Result<UmapMetric, JsValue> {
    match metric {
        "euclidean" => Ok(UmapMetric::Euclidean),
        "cosine" => Ok(UmapMetric::Cosine),
        "manhattan" => Ok(UmapMetric::Manhattan),
        other => Err(JsValue::from_str(&format!(
            "unknown metric '{other}' (expected euclidean, cosine, or manhattan)"
        ))),
    }
}

fn parse_hdbscan_metric(metric: &str) -> Result<HdbscanMetric, JsValue> {
    match metric {
        "euclidean" => Ok(HdbscanMetric::Euclidean),
        "cosine" => Ok(HdbscanMetric::Cosine),
        "manhattan" => Ok(HdbscanMetric::Manhattan),
        other => Err(JsValue::from_str(&format!(
            "unknown metric '{other}' (expected euclidean, cosine, or manhattan)"
        ))),
    }
}

fn parse_selection_method(method: &str) -> Result<ClusterSelectionMethod, JsValue> {
    match method {
        "eom" => Ok(ClusterSelectionMethod::Eom),
        "leaf" => Ok(ClusterSelectionMethod::Leaf),
        other => Err(JsValue::from_str(&format!(
            "unknown selection method '{other}' (expected eom or leaf)"
        ))),
    }
}

/// Run UMAP on a flat row-major `(n_samples, n_features)` slice and return
/// a flat row-major `(n_samples, n_components)` embedding.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn umap_fit_transform(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    n_neighbors: usize,
    n_components: usize,
    min_dist: f64,
    metric: &str,
    n_epochs: usize,
    seed: u64,
) -> Result<Vec<f64>, JsValue> {
    let view = ArrayView2::from_shape((n_samples, n_features), data)
        .map_err(|e| JsValue::from_str(&format!("invalid input shape: {e}")))?;
    let metric = parse_umap_metric(metric)?;

    let mut model = Umap::new()
        .n_neighbors(n_neighbors)
        .n_components(n_components)
        .min_dist(min_dist)
        .metric(metric)
        .random_state(seed);
    if n_epochs > 0 {
        model = model.n_epochs(n_epochs);
    }

    let embedding = model
        .fit_transform(view)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;

    Ok(embedding.into_raw_vec_and_offset().0)
}

/// Run HDBSCAN on a flat row-major `(n_samples, n_features)` slice and return
/// `{ labels, probabilities, clusterPersistence }`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn hdbscan_fit(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    min_cluster_size: usize,
    min_samples: usize,
    metric: &str,
    method: &str,
    epsilon: f64,
    allow_single_cluster: bool,
) -> Result<JsValue, JsValue> {
    let view = ArrayView2::from_shape((n_samples, n_features), data)
        .map_err(|e| JsValue::from_str(&format!("invalid input shape: {e}")))?;
    let metric = parse_hdbscan_metric(metric)?;
    let method = parse_selection_method(method)?;

    let mut model = Hdbscan::new()
        .min_cluster_size(min_cluster_size)
        .metric(metric)
        .cluster_selection_method(method)
        .cluster_selection_epsilon(epsilon)
        .allow_single_cluster(allow_single_cluster);
    if min_samples > 0 {
        model = model.min_samples(min_samples);
    }

    let result = model
        .fit(view)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;

    let output = HdbscanOutput {
        probabilities: result.probabilities().to_vec(),
        cluster_persistence: result.cluster_persistence().to_vec(),
        labels: result.into_labels().to_vec(),
    };
    serde_wasm_bindgen::to_value(&output).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Exact centered PCA. Returns row-major scores with sample-variance axes.
#[wasm_bindgen]
pub fn pca_fit_transform(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    n_components: usize,
) -> Result<Vec<f64>, JsValue> {
    let view = ArrayView2::from_shape((n_samples, n_features), data)
        .map_err(|e| JsValue::from_str(&format!("invalid input shape: {e}")))?;
    raso::projection::pca::Pca::new()
        .n_components(n_components)
        .fit_transform(view)
        .map(|x| x.into_raw_vec_and_offset().0)
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Probabilistic PCA (closed-form maximum likelihood); returns posterior latent
/// means, not PCA scores. `max_iter` and `tol` are validated but only used by
/// the EM solver, which this binding does not select; `seed` is unused.
/// Requires 0 < n_components < n_features and n_components < n_samples.
#[wasm_bindgen]
pub fn ppca_fit_transform(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    n_components: usize,
    max_iter: usize,
    tol: f64,
    seed: u64,
) -> Result<Vec<f64>, JsValue> {
    let view = ArrayView2::from_shape((n_samples, n_features), data)
        .map_err(|e| JsValue::from_str(&format!("invalid input shape: {e}")))?;
    raso::projection::pca::Ppca::new()
        .n_components(n_components)
        .max_iter(max_iter)
        .tol(tol)
        .random_state(seed)
        .fit_transform(view)
        .map(|x| x.into_raw_vec_and_offset().0)
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Classical MDS of Euclidean distances between input rows.
#[wasm_bindgen]
pub fn mds_fit_transform(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    n_components: usize,
) -> Result<Vec<f64>, JsValue> {
    let view = ArrayView2::from_shape((n_samples, n_features), data)
        .map_err(|e| JsValue::from_str(&format!("invalid input shape: {e}")))?;
    raso::projection::mds::Mds::new()
        .n_components(n_components)
        .fit_transform(view)
        .map(|x| x.into_raw_vec_and_offset().0)
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Exact t-SNE on a flat row-major `(n_samples, n_features)` slice.
///
/// `early_exaggeration` and `early_exaggeration_iter` may be omitted
/// (`undefined` in JavaScript) for the library defaults, 12 and 250. When
/// `n_iter` is no larger than the exaggeration phase, every iteration is
/// exaggerated and the layout is never refined, so a caller that runs few
/// iterations should shorten the phase.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn tsne_fit_transform(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    n_components: usize,
    perplexity: f64,
    learning_rate: f64,
    n_iter: usize,
    metric: &str,
    seed: u64,
    early_exaggeration: Option<f64>,
    early_exaggeration_iter: Option<usize>,
) -> Result<Vec<f64>, JsValue> {
    let view = ArrayView2::from_shape((n_samples, n_features), data)
        .map_err(|e| JsValue::from_str(&format!("invalid input shape: {e}")))?;
    let metric = match metric {
        "euclidean" => raso::projection::tsne::DistanceMetric::Euclidean,
        "cosine" => raso::projection::tsne::DistanceMetric::Cosine,
        "manhattan" => raso::projection::tsne::DistanceMetric::Manhattan,
        other => {
            return Err(JsValue::from_str(&format!(
                "unknown metric '{other}' (expected euclidean, cosine, or manhattan)"
            )));
        }
    };
    let mut model = raso::projection::tsne::Tsne::new()
        .n_components(n_components)
        .perplexity(perplexity)
        .learning_rate(learning_rate)
        .n_iter(n_iter)
        .metric(metric)
        .random_state(seed);
    if let Some(factor) = early_exaggeration {
        model = model.early_exaggeration(factor);
    }
    if let Some(iterations) = early_exaggeration_iter {
        model = model.early_exaggeration_iter(iterations);
    }
    model
        .fit_transform(view)
        .map(|x| x.into_raw_vec_and_offset().0)
        .map_err(|e| JsValue::from_str(&e.to_string()))
}
