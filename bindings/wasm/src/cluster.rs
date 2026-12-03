use ndarray::ArrayView2;
use raso::cluster::{
    Agglomerative, CovarianceType, Covariances, Dbscan, DistanceMetric, GaussianMixture, KMeans,
    Linkage,
};
use serde::Serialize;
use wasm_bindgen::prelude::*;
fn err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}
fn data_view(data: &[f64], n: usize, d: usize) -> Result<ArrayView2<'_, f64>, JsValue> {
    ArrayView2::from_shape((n, d), data).map_err(err)
}
fn metric(s: &str) -> Result<DistanceMetric, JsValue> {
    match s {
        "euclidean" => Ok(DistanceMetric::Euclidean),
        "cosine" => Ok(DistanceMetric::Cosine),
        "manhattan" => Ok(DistanceMetric::Manhattan),
        _ => Err(err("unknown metric")),
    }
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct KMeansOutput {
    labels: Vec<i32>,
    cluster_centers: Vec<Vec<f64>>,
    inertia: f64,
    n_iter: usize,
}
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn kmeans_fit(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    n_clusters: usize,
    n_init: usize,
    max_iter: usize,
    tol: f64,
    seed: u64,
) -> Result<JsValue, JsValue> {
    let x = data_view(data, n_samples, n_features)?;
    let mut m = KMeans::new()
        .n_clusters(n_clusters)
        .n_init(n_init)
        .max_iter(max_iter)
        .tol(tol)
        .random_state(seed);
    m.fit(x).map_err(err)?;
    serde_wasm_bindgen::to_value(&KMeansOutput {
        labels: m.labels().unwrap().to_vec(),
        cluster_centers: m
            .cluster_centers()
            .unwrap()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect(),
        inertia: m.inertia().unwrap(),
        n_iter: m.n_iter().unwrap(),
    })
    .map_err(err)
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DbscanOutput {
    labels: Vec<i32>,
    core_sample_indices: Vec<usize>,
}
#[wasm_bindgen]
pub fn dbscan_fit(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    eps: f64,
    min_samples: usize,
    metric_name: &str,
) -> Result<JsValue, JsValue> {
    let mut m = Dbscan::new()
        .eps(eps)
        .min_samples(min_samples)
        .metric(metric(metric_name)?);
    m.fit(data_view(data, n_samples, n_features)?)
        .map_err(err)?;
    serde_wasm_bindgen::to_value(&DbscanOutput {
        labels: m.labels().unwrap().to_vec(),
        core_sample_indices: m.core_sample_indices().unwrap().to_vec(),
    })
    .map_err(err)
}
#[derive(Serialize)]
struct AggOutput {
    labels: Vec<i32>,
    children: Vec<Vec<usize>>,
    distances: Vec<f64>,
}
#[wasm_bindgen]
pub fn agglomerative_fit(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    n_clusters: usize,
    linkage: &str,
    metric_name: &str,
) -> Result<JsValue, JsValue> {
    let l = match linkage {
        "ward" => Linkage::Ward,
        "single" => Linkage::Single,
        "average" => Linkage::Average,
        "complete" => Linkage::Complete,
        _ => return Err(err("unknown linkage")),
    };
    let mut m = Agglomerative::new()
        .n_clusters(n_clusters)
        .linkage(l)
        .metric(metric(metric_name)?);
    m.fit(data_view(data, n_samples, n_features)?)
        .map_err(err)?;
    serde_wasm_bindgen::to_value(&AggOutput {
        labels: m.labels().unwrap().to_vec(),
        children: m
            .children()
            .unwrap()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect(),
        distances: m.distances().unwrap().to_vec(),
    })
    .map_err(err)
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
#[serde(untagged)]
enum CovarianceOutput {
    Full(Vec<Vec<Vec<f64>>>),
    Matrix(Vec<Vec<f64>>),
    Spherical(Vec<f64>),
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GmmOutput {
    labels: Vec<i32>,
    weights: Vec<f64>,
    means: Vec<Vec<f64>>,
    probabilities: Vec<Vec<f64>>,
    covariances: CovarianceOutput,
    covariance_type: String,
    converged: bool,
    n_iter: usize,
    lower_bound: f64,
}
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn gmm_fit(
    data: &[f64],
    n_samples: usize,
    n_features: usize,
    n_components: usize,
    covariance_type: &str,
    reg_covar: f64,
    max_iter: usize,
    tol: f64,
    n_init: usize,
    seed: u64,
) -> Result<JsValue, JsValue> {
    let c = match covariance_type {
        "full" => CovarianceType::Full,
        "diag" => CovarianceType::Diag,
        "spherical" => CovarianceType::Spherical,
        "tied" => CovarianceType::Tied,
        _ => return Err(err("unknown covariance type")),
    };
    let x = data_view(data, n_samples, n_features)?;
    let mut m = GaussianMixture::new()
        .n_components(n_components)
        .covariance_type(c)
        .reg_covar(reg_covar)
        .max_iter(max_iter)
        .tol(tol)
        .n_init(n_init)
        .random_state(seed);
    m.fit(x).map_err(err)?;
    serde_wasm_bindgen::to_value(&GmmOutput {
        labels: m.predict(x).map_err(err)?.to_vec(),
        weights: m.weights().unwrap().to_vec(),
        means: m
            .means()
            .unwrap()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect(),
        probabilities: m
            .predict_proba(x)
            .map_err(err)?
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect(),
        covariances: match m.covariances().unwrap() {
            Covariances::Full(a) => CovarianceOutput::Full(
                a.outer_iter()
                    .map(|matrix| matrix.rows().into_iter().map(|row| row.to_vec()).collect())
                    .collect(),
            ),
            Covariances::Diag(a) | Covariances::Tied(a) => {
                CovarianceOutput::Matrix(a.rows().into_iter().map(|row| row.to_vec()).collect())
            }
            Covariances::Spherical(a) => CovarianceOutput::Spherical(a.to_vec()),
        },
        covariance_type: covariance_type.to_owned(),
        converged: m.converged(),
        n_iter: m.n_iter().unwrap(),
        lower_bound: m.lower_bound().unwrap(),
    })
    .map_err(err)
}
