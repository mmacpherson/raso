//! The five clusterers: one fit function and one model class each.

use crate::codes::Coded;
use crate::projection::metric;
use crate::{
    MatrixOption, error, index, index_matrix, invalid_option, labels, matrix, observed, options,
    tagged, vector, view,
};
use js_sys::Int32Array;
use ndarray::{Array1, Array2, Array3};
use raso::cluster::hdbscan::ClusterSelectionMethod;
use raso::cluster::{
    Agglomerative, AgglomerativeModel, CovarianceType, Covariances, Dbscan, DbscanModel,
    GaussianMixture, GaussianMixtureModel, Hdbscan, HdbscanModel, KMeans, KMeansModel, Linkage,
    Precisions,
};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

// ------------------------------------------------------------------ HDBSCAN

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct HdbscanOptions {
    min_cluster_size: Option<usize>,
    min_samples: Option<usize>,
    metric: Option<String>,
    cluster_selection_epsilon: Option<f64>,
    cluster_selection_method: Option<String>,
    allow_single_cluster: Option<bool>,
}

#[wasm_bindgen]
pub struct RawHdbscan(HdbscanModel);

#[wasm_bindgen]
pub fn hdbscan_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawHdbscan, JsValue> {
    let o: HdbscanOptions = options("Hdbscan", opts)?;
    let mut params = Hdbscan::new();
    if let Some(v) = o.min_cluster_size {
        params = params.min_cluster_size(v);
    }
    if let Some(v) = o.min_samples {
        params = params.min_samples(v);
    }
    if let Some(m) = metric("Hdbscan", o.metric.as_deref())? {
        params = params.metric(m);
    }
    if let Some(v) = o.cluster_selection_epsilon {
        params = params.cluster_selection_epsilon(v);
    }
    match o.cluster_selection_method.as_deref() {
        None | Some("eom") => {}
        Some("leaf") => params = params.cluster_selection_method(ClusterSelectionMethod::Leaf),
        Some(other) => {
            return Err(invalid_option(
                "Hdbscan",
                "clusterSelectionMethod",
                other,
                "\"eom\", \"leaf\"",
            ));
        }
    }
    if let Some(v) = o.allow_single_cluster {
        params = params.allow_single_cluster(v);
    }
    let x = view("Hdbscan", data, rows, cols)?;
    observed(
        "Hdbscan",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawHdbscan)
}

#[wasm_bindgen]
impl RawHdbscan {
    pub fn labels(&self) -> Int32Array {
        labels(self.0.labels().as_slice().expect("labels are contiguous"))
    }
    pub fn probabilities(&self) -> Vec<f64> {
        self.0.probabilities().to_vec()
    }
    pub fn cluster_persistence(&self) -> Vec<f64> {
        self.0.cluster_persistence().to_vec()
    }
}

// ------------------------------------------------------------------ k-means

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct KMeansOptions {
    n_clusters: Option<usize>,
    n_init: Option<usize>,
    max_iter: Option<usize>,
    tol: Option<f64>,
    random_state: Option<u64>,
    init_centers: Option<MatrixOption>,
}

#[wasm_bindgen]
pub struct RawKMeans(KMeansModel);

#[wasm_bindgen]
pub fn kmeans_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawKMeans, JsValue> {
    let o: KMeansOptions = options("KMeans", opts)?;
    let mut params = KMeans::new();
    if let Some(v) = o.n_clusters {
        params = params.n_clusters(v);
    }
    if let Some(v) = o.n_init {
        params = params.n_init(v);
    }
    if let Some(v) = o.max_iter {
        params = params.max_iter(v);
    }
    if let Some(v) = o.tol {
        params = params.tol(v);
    }
    if let Some(v) = o.random_state {
        params = params.random_state(v);
    }
    if let Some(m) = o.init_centers {
        params = params.init_centers(m.into_array("KMeans", "initCenters")?);
    }
    let x = view("KMeans", data, rows, cols)?;
    observed(
        "KMeans",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawKMeans)
}

#[wasm_bindgen]
impl RawKMeans {
    pub fn stopped_early(&self) -> bool {
        self.0.stopped_early()
    }
    pub fn predict(&self, data: &[f64], rows: usize, cols: usize) -> Result<Int32Array, JsValue> {
        let y = self
            .0
            .predict(view("KMeans", data, rows, cols)?)
            .map_err(|e| e.to_js("KMeans"))?;
        Ok(labels(y.as_slice().expect("labels are contiguous")))
    }
    pub fn transform(&self, data: &[f64], rows: usize, cols: usize) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .transform(view("KMeans", data, rows, cols)?)
            .map_err(|e| e.to_js("KMeans"))?;
        Ok(matrix(&y))
    }
    pub fn labels(&self) -> Int32Array {
        labels(self.0.labels().as_slice().expect("labels are contiguous"))
    }
    pub fn cluster_centers(&self) -> JsValue {
        matrix(self.0.cluster_centers())
    }
    pub fn inertia(&self) -> f64 {
        self.0.inertia()
    }
    pub fn n_iter(&self) -> usize {
        self.0.n_iter()
    }
}

// ------------------------------------------------------------------- DBSCAN

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DbscanOptions {
    eps: Option<f64>,
    min_samples: Option<usize>,
    metric: Option<String>,
}

#[wasm_bindgen]
pub struct RawDbscan(DbscanModel);

#[wasm_bindgen]
pub fn dbscan_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawDbscan, JsValue> {
    let o: DbscanOptions = options("Dbscan", opts)?;
    let mut params = Dbscan::new();
    if let Some(v) = o.eps {
        params = params.eps(v);
    }
    if let Some(v) = o.min_samples {
        params = params.min_samples(v);
    }
    if let Some(m) = metric("Dbscan", o.metric.as_deref())? {
        params = params.metric(m);
    }
    let x = view("Dbscan", data, rows, cols)?;
    observed(
        "Dbscan",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawDbscan)
}

#[wasm_bindgen]
impl RawDbscan {
    pub fn labels(&self) -> Int32Array {
        labels(self.0.labels().as_slice().expect("labels are contiguous"))
    }
    pub fn core_sample_indices(&self) -> Vec<u32> {
        self.0
            .core_sample_indices()
            .iter()
            .map(|&i| index(i))
            .collect()
    }
}

// ------------------------------------------------------------ Agglomerative

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AgglomerativeOptions {
    n_clusters: Option<usize>,
    linkage: Option<String>,
    metric: Option<String>,
}

#[wasm_bindgen]
pub struct RawAgglomerative(AgglomerativeModel);

#[wasm_bindgen]
pub fn agglomerative_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawAgglomerative, JsValue> {
    let o: AgglomerativeOptions = options("Agglomerative", opts)?;
    let mut params = Agglomerative::new();
    if let Some(v) = o.n_clusters {
        params = params.n_clusters(v);
    }
    match o.linkage.as_deref() {
        None | Some("ward") => {}
        Some("complete") => params = params.linkage(Linkage::Complete),
        Some("average") => params = params.linkage(Linkage::Average),
        Some("single") => params = params.linkage(Linkage::Single),
        Some(other) => {
            return Err(invalid_option(
                "Agglomerative",
                "linkage",
                other,
                "\"ward\", \"complete\", \"average\", \"single\"",
            ));
        }
    }
    if let Some(m) = metric("Agglomerative", o.metric.as_deref())? {
        params = params.metric(m);
    }
    let x = view("Agglomerative", data, rows, cols)?;
    observed(
        "Agglomerative",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawAgglomerative)
}

#[wasm_bindgen]
impl RawAgglomerative {
    pub fn labels(&self) -> Int32Array {
        labels(self.0.labels().as_slice().expect("labels are contiguous"))
    }
    pub fn children(&self) -> JsValue {
        let children = self.0.children();
        let data = children.iter().map(|&i| index(i)).collect();
        index_matrix(children.nrows(), children.ncols(), data)
    }
    pub fn distances(&self) -> Vec<f64> {
        vector(self.0.distances())
    }
}

// -------------------------------------------------------- Gaussian mixture

/// GMM precisions, sent as `{ type, data: number[], shape: number[] }`.
#[derive(Deserialize)]
struct TaggedOption {
    #[serde(rename = "type")]
    kind: String,
    data: Vec<f64>,
    shape: Vec<usize>,
}

impl TaggedOption {
    fn into_precisions(self) -> Result<Precisions, JsValue> {
        let bad = |e: &dyn std::fmt::Display| {
            error(
                "GaussianMixture",
                "InvalidOption",
                &format!("precisionsInit: {e}"),
                None,
            )
        };
        Ok(match (self.kind.as_str(), self.shape.as_slice()) {
            ("full", &[k, d, e]) => {
                Precisions::Full(Array3::from_shape_vec((k, d, e), self.data).map_err(|e| bad(&e))?)
            }
            ("tied", &[d, e]) => {
                Precisions::Tied(Array2::from_shape_vec((d, e), self.data).map_err(|e| bad(&e))?)
            }
            ("diag", &[k, d]) => {
                Precisions::Diag(Array2::from_shape_vec((k, d), self.data).map_err(|e| bad(&e))?)
            }
            ("spherical", &[k]) => {
                Precisions::Spherical(Array1::from_shape_vec(k, self.data).map_err(|e| bad(&e))?)
            }
            (kind, shape) => {
                return Err(bad(&format!(
                    "type {kind:?} with shape {shape:?} (expected full [k, d, d], tied [d, d], \
                     diag [k, d] or spherical [k])"
                )));
            }
        })
    }
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GmmOptions {
    n_components: Option<usize>,
    covariance_type: Option<String>,
    reg_covar: Option<f64>,
    max_iter: Option<usize>,
    tol: Option<f64>,
    n_init: Option<usize>,
    random_state: Option<u64>,
    weights_init: Option<Vec<f64>>,
    means_init: Option<MatrixOption>,
    precisions_init: Option<TaggedOption>,
}

#[wasm_bindgen]
pub struct RawGaussianMixture(GaussianMixtureModel);

#[wasm_bindgen]
pub fn gaussian_mixture_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawGaussianMixture, JsValue> {
    let o: GmmOptions = options("GaussianMixture", opts)?;
    let mut params = GaussianMixture::new();
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    match o.covariance_type.as_deref() {
        None | Some("full") => {}
        Some("tied") => params = params.covariance_type(CovarianceType::Tied),
        Some("diag") => params = params.covariance_type(CovarianceType::Diag),
        Some("spherical") => params = params.covariance_type(CovarianceType::Spherical),
        Some(other) => {
            return Err(invalid_option(
                "GaussianMixture",
                "covarianceType",
                other,
                "\"full\", \"tied\", \"diag\", \"spherical\"",
            ));
        }
    }
    if let Some(v) = o.reg_covar {
        params = params.reg_covar(v);
    }
    if let Some(v) = o.max_iter {
        params = params.max_iter(v);
    }
    if let Some(v) = o.tol {
        params = params.tol(v);
    }
    if let Some(v) = o.n_init {
        params = params.n_init(v);
    }
    if let Some(v) = o.random_state {
        params = params.random_state(v);
    }
    if let Some(v) = o.weights_init {
        params = params.weights_init(Array1::from_vec(v));
    }
    if let Some(m) = o.means_init {
        params = params.means_init(m.into_array("GaussianMixture", "meansInit")?);
    }
    if let Some(p) = o.precisions_init {
        params = params.precisions_init(p.into_precisions()?);
    }
    let x = view("GaussianMixture", data, rows, cols)?;
    observed(
        "GaussianMixture",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawGaussianMixture)
}

#[wasm_bindgen]
impl RawGaussianMixture {
    pub fn stopped_early(&self) -> bool {
        self.0.stopped_early()
    }
    pub fn predict(&self, data: &[f64], rows: usize, cols: usize) -> Result<Int32Array, JsValue> {
        let y = self
            .0
            .predict(view("GaussianMixture", data, rows, cols)?)
            .map_err(|e| e.to_js("GaussianMixture"))?;
        Ok(labels(y.as_slice().expect("labels are contiguous")))
    }
    pub fn predict_proba(
        &self,
        data: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .predict_proba(view("GaussianMixture", data, rows, cols)?)
            .map_err(|e| e.to_js("GaussianMixture"))?;
        Ok(matrix(&y))
    }
    pub fn score_samples(
        &self,
        data: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, JsValue> {
        let y = self
            .0
            .score_samples(view("GaussianMixture", data, rows, cols)?)
            .map_err(|e| e.to_js("GaussianMixture"))?;
        Ok(vector(&y))
    }
    pub fn aic(&self, data: &[f64], rows: usize, cols: usize) -> Result<f64, JsValue> {
        self.0
            .aic(view("GaussianMixture", data, rows, cols)?)
            .map_err(|e| e.to_js("GaussianMixture"))
    }
    pub fn bic(&self, data: &[f64], rows: usize, cols: usize) -> Result<f64, JsValue> {
        self.0
            .bic(view("GaussianMixture", data, rows, cols)?)
            .map_err(|e| e.to_js("GaussianMixture"))
    }
    pub fn weights(&self) -> Vec<f64> {
        vector(self.0.weights())
    }
    pub fn means(&self) -> JsValue {
        matrix(self.0.means())
    }
    pub fn covariances(&self) -> JsValue {
        match self.0.covariances() {
            Covariances::Full(a) => tagged("full", a.iter().copied().collect(), a.shape()),
            Covariances::Tied(a) => tagged("tied", a.iter().copied().collect(), a.shape()),
            Covariances::Diag(a) => tagged("diag", a.iter().copied().collect(), a.shape()),
            Covariances::Spherical(a) => tagged("spherical", a.to_vec(), a.shape()),
        }
    }
    pub fn converged(&self) -> bool {
        self.0.converged()
    }
    pub fn n_iter(&self) -> usize {
        self.0.n_iter()
    }
    pub fn lower_bound(&self) -> f64 {
        self.0.lower_bound()
    }
}
