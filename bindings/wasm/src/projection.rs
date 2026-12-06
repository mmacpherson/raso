//! The ten projections: one fit function and one model class each.

use crate::codes::Coded;
use crate::{
    MatrixOption, index, index_matrix, invalid_option, matrix, observed, options, vector, view,
};
use raso::DistanceMetric;
use raso::projection::pacmap::PacmapInit;
use raso::projection::{
    Isomap, IsomapModel, Kernel, KernelPca, KernelPcaModel, Mds, MdsModel, Pacmap, PacmapModel,
    Pca, PcaModel, Ppca, PpcaModel, PpcaSolver, PpcaStop, SpectralEmbedding,
    SpectralEmbeddingModel, TruncatedSvd, TruncatedSvdModel, Tsne, TsneModel, Umap, UmapInit,
    UmapModel,
};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

/// A distance metric option.
pub(crate) fn metric(
    estimator: &str,
    value: Option<&str>,
) -> Result<Option<DistanceMetric>, JsValue> {
    match value {
        None => Ok(None),
        Some("euclidean") => Ok(Some(DistanceMetric::Euclidean)),
        Some("cosine") => Ok(Some(DistanceMetric::Cosine)),
        Some("manhattan") => Ok(Some(DistanceMetric::Manhattan)),
        Some(other) => Err(invalid_option(
            estimator,
            "metric",
            other,
            "\"euclidean\", \"cosine\", \"manhattan\"",
        )),
    }
}

// ---------------------------------------------------------------------- PCA

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PcaOptions {
    n_components: Option<usize>,
}

#[wasm_bindgen]
pub struct RawPca(PcaModel);

#[wasm_bindgen]
pub fn pca_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawPca, JsValue> {
    let o: PcaOptions = options("Pca", opts)?;
    let mut params = Pca::new();
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    let x = view("Pca", data, rows, cols)?;
    observed(
        "Pca",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawPca)
}

#[wasm_bindgen]
impl RawPca {
    pub fn transform(&self, data: &[f64], rows: usize, cols: usize) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .transform(view("Pca", data, rows, cols)?)
            .map_err(|e| e.to_js("Pca"))?;
        Ok(matrix(&y))
    }
    pub fn inverse_transform(
        &self,
        data: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .inverse_transform(view("Pca", data, rows, cols)?)
            .map_err(|e| e.to_js("Pca"))?;
        Ok(matrix(&y))
    }
    pub fn components(&self) -> JsValue {
        matrix(self.0.components())
    }
    pub fn mean(&self) -> Vec<f64> {
        vector(self.0.mean())
    }
    pub fn explained_variance(&self) -> Vec<f64> {
        vector(self.0.explained_variance())
    }
    pub fn explained_variance_ratio(&self) -> Vec<f64> {
        vector(self.0.explained_variance_ratio())
    }
}

// ------------------------------------------------------------ Truncated SVD

#[wasm_bindgen]
pub struct RawTruncatedSvd(TruncatedSvdModel);

#[wasm_bindgen]
pub fn truncated_svd_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawTruncatedSvd, JsValue> {
    let o: PcaOptions = options("TruncatedSvd", opts)?;
    let mut params = TruncatedSvd::new();
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    let x = view("TruncatedSvd", data, rows, cols)?;
    observed(
        "TruncatedSvd",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawTruncatedSvd)
}

#[wasm_bindgen]
impl RawTruncatedSvd {
    pub fn transform(&self, data: &[f64], rows: usize, cols: usize) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .transform(view("TruncatedSvd", data, rows, cols)?)
            .map_err(|e| e.to_js("TruncatedSvd"))?;
        Ok(matrix(&y))
    }
    pub fn inverse_transform(
        &self,
        data: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .inverse_transform(view("TruncatedSvd", data, rows, cols)?)
            .map_err(|e| e.to_js("TruncatedSvd"))?;
        Ok(matrix(&y))
    }
    pub fn components(&self) -> JsValue {
        matrix(self.0.components())
    }
    pub fn singular_values(&self) -> Vec<f64> {
        vector(self.0.singular_values())
    }
    pub fn explained_variance(&self) -> Vec<f64> {
        vector(self.0.explained_variance())
    }
    pub fn explained_variance_ratio(&self) -> Vec<f64> {
        vector(self.0.explained_variance_ratio())
    }
}

// --------------------------------------------------------------- Kernel PCA

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct KernelPcaOptions {
    n_components: Option<usize>,
    kernel: Option<String>,
    gamma: Option<f64>,
    degree: Option<u32>,
    coef0: Option<f64>,
}

#[wasm_bindgen]
pub struct RawKernelPca(KernelPcaModel);

#[wasm_bindgen]
pub fn kernel_pca_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawKernelPca, JsValue> {
    let o: KernelPcaOptions = options("KernelPca", opts)?;
    let gamma = o.gamma.unwrap_or(1.0);
    let kernel = match o.kernel.as_deref() {
        None | Some("rbf") => Kernel::Rbf { gamma },
        Some("poly") => Kernel::Polynomial {
            gamma,
            degree: o.degree.unwrap_or(3),
            coef0: o.coef0.unwrap_or(1.0),
        },
        Some("cosine") => Kernel::Cosine,
        Some(other) => {
            return Err(invalid_option(
                "KernelPca",
                "kernel",
                other,
                "\"rbf\", \"poly\", \"cosine\"",
            ));
        }
    };
    let mut params = KernelPca::new().kernel(kernel);
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    let x = view("KernelPca", data, rows, cols)?;
    observed(
        "KernelPca",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawKernelPca)
}

#[wasm_bindgen]
impl RawKernelPca {
    pub fn transform(&self, data: &[f64], rows: usize, cols: usize) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .transform(view("KernelPca", data, rows, cols)?)
            .map_err(|e| e.to_js("KernelPca"))?;
        Ok(matrix(&y))
    }
    pub fn embedding(&self) -> JsValue {
        matrix(self.0.embedding())
    }
    pub fn eigenvalues(&self) -> Vec<f64> {
        vector(self.0.eigenvalues())
    }
}

// --------------------------------------------------------------------- PPCA

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PpcaOptions {
    n_components: Option<usize>,
    max_iter: Option<usize>,
    tol: Option<f64>,
    random_state: Option<u64>,
    solver: Option<String>,
}

#[wasm_bindgen]
pub struct RawPpca(PpcaModel);

#[wasm_bindgen]
pub fn ppca_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawPpca, JsValue> {
    let o: PpcaOptions = options("Ppca", opts)?;
    let mut params = Ppca::new();
    if let Some(v) = o.n_components {
        params = params.n_components(v);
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
    match o.solver.as_deref() {
        None | Some("closed_form") => {}
        Some("em") => params = params.solver(PpcaSolver::Em),
        Some(other) => {
            return Err(invalid_option(
                "Ppca",
                "solver",
                other,
                "\"closed_form\", \"em\"",
            ));
        }
    }
    let x = view("Ppca", data, rows, cols)?;
    observed(
        "Ppca",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawPpca)
}

#[wasm_bindgen]
impl RawPpca {
    pub fn transform(&self, data: &[f64], rows: usize, cols: usize) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .transform(view("Ppca", data, rows, cols)?)
            .map_err(|e| e.to_js("Ppca"))?;
        Ok(matrix(&y))
    }
    pub fn inverse_transform(
        &self,
        data: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .inverse_transform(view("Ppca", data, rows, cols)?)
            .map_err(|e| e.to_js("Ppca"))?;
        Ok(matrix(&y))
    }
    pub fn observation_mean(
        &self,
        data: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .observation_mean(view("Ppca", data, rows, cols)?)
            .map_err(|e| e.to_js("Ppca"))?;
        Ok(matrix(&y))
    }
    pub fn components(&self) -> JsValue {
        matrix(self.0.components())
    }
    pub fn mean(&self) -> Vec<f64> {
        vector(self.0.mean())
    }
    pub fn noise_variance(&self) -> f64 {
        self.0.noise_variance()
    }
    pub fn log_likelihood_history(&self) -> Vec<f64> {
        self.0.log_likelihood_history().to_vec()
    }
    pub fn solver_used(&self) -> String {
        match self.0.solver_used() {
            PpcaSolver::Em => "em",
            _ => "closed_form",
        }
        .to_owned()
    }
    pub fn stop_reason(&self) -> String {
        match self.0.stop_reason() {
            PpcaStop::Stalled => "stalled",
            PpcaStop::MaxIter => "max_iter",
            PpcaStop::Stopped => "stopped",
            _ => "converged",
        }
        .to_owned()
    }
    pub fn stopped_early(&self) -> bool {
        self.0.stopped_early()
    }
    pub fn converged(&self) -> bool {
        self.0.converged()
    }
    pub fn n_iter(&self) -> usize {
        self.0.n_iter()
    }
}

// ---------------------------------------------------------------------- MDS

#[wasm_bindgen]
pub struct RawMds(MdsModel);

fn mds_params(opts: JsValue) -> Result<Mds, JsValue> {
    let o: PcaOptions = options("Mds", opts)?;
    let mut params = Mds::new();
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    Ok(params)
}

#[wasm_bindgen]
pub fn mds_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawMds, JsValue> {
    let params = mds_params(opts)?;
    let x = view("Mds", data, rows, cols)?;
    observed(
        "Mds",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawMds)
}

#[wasm_bindgen]
pub fn mds_fit_distances(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawMds, JsValue> {
    let params = mds_params(opts)?;
    let x = view("Mds", data, rows, cols)?;
    observed(
        "Mds",
        progress,
        || params.fit_distances(x),
        |watch| params.fit_distances_with(x, watch),
    )
    .map(RawMds)
}

#[wasm_bindgen]
impl RawMds {
    pub fn embedding(&self) -> JsValue {
        matrix(self.0.embedding())
    }
    pub fn eigenvalues(&self) -> Vec<f64> {
        vector(self.0.eigenvalues())
    }
}

// ------------------------------------------------------- Spectral embedding

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GraphOptions {
    n_components: Option<usize>,
    n_neighbors: Option<usize>,
}

#[wasm_bindgen]
pub struct RawSpectralEmbedding(SpectralEmbeddingModel);

fn spectral_params(opts: JsValue) -> Result<SpectralEmbedding, JsValue> {
    let o: GraphOptions = options("SpectralEmbedding", opts)?;
    let mut params = SpectralEmbedding::new();
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    if let Some(v) = o.n_neighbors {
        params = params.n_neighbors(v);
    }
    Ok(params)
}

#[wasm_bindgen]
pub fn spectral_embedding_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawSpectralEmbedding, JsValue> {
    let params = spectral_params(opts)?;
    let x = view("SpectralEmbedding", data, rows, cols)?;
    observed(
        "SpectralEmbedding",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawSpectralEmbedding)
}

#[wasm_bindgen]
pub fn spectral_embedding_fit_affinity(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawSpectralEmbedding, JsValue> {
    let params = spectral_params(opts)?;
    let x = view("SpectralEmbedding", data, rows, cols)?;
    observed(
        "SpectralEmbedding",
        progress,
        || params.fit_affinity(x),
        |watch| params.fit_affinity_with(x, watch),
    )
    .map(RawSpectralEmbedding)
}

#[wasm_bindgen]
impl RawSpectralEmbedding {
    pub fn embedding(&self) -> JsValue {
        matrix(self.0.embedding())
    }
    pub fn eigenvalues(&self) -> Vec<f64> {
        vector(self.0.eigenvalues())
    }
    pub fn affinity(&self) -> JsValue {
        matrix(self.0.affinity())
    }
    pub fn normalized_laplacian(&self) -> JsValue {
        matrix(self.0.normalized_laplacian())
    }
}

// ------------------------------------------------------------------- Isomap

#[wasm_bindgen]
pub struct RawIsomap(IsomapModel);

#[wasm_bindgen]
pub fn isomap_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawIsomap, JsValue> {
    let o: GraphOptions = options("Isomap", opts)?;
    let mut params = Isomap::new();
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    if let Some(v) = o.n_neighbors {
        params = params.n_neighbors(v);
    }
    let x = view("Isomap", data, rows, cols)?;
    observed(
        "Isomap",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawIsomap)
}

#[wasm_bindgen]
impl RawIsomap {
    pub fn transform(&self, data: &[f64], rows: usize, cols: usize) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .transform(view("Isomap", data, rows, cols)?)
            .map_err(|e| e.to_js("Isomap"))?;
        Ok(matrix(&y))
    }
    pub fn embedding(&self) -> JsValue {
        matrix(self.0.embedding())
    }
    pub fn eigenvalues(&self) -> Vec<f64> {
        vector(self.0.eigenvalues())
    }
    pub fn geodesic_distances(&self) -> JsValue {
        matrix(self.0.geodesic_distances())
    }
}

// ------------------------------------------------------------------- PaCMAP

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PacmapOptions {
    n_components: Option<usize>,
    n_neighbors: Option<usize>,
    mn_ratio: Option<f64>,
    fp_ratio: Option<f64>,
    learning_rate: Option<f64>,
    num_iters: Option<[usize; 3]>,
    random_state: Option<u64>,
    apply_pca: Option<bool>,
    init: Option<String>,
}

#[wasm_bindgen]
pub struct RawPacmap(PacmapModel);

#[wasm_bindgen]
pub fn pacmap_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawPacmap, JsValue> {
    let o: PacmapOptions = options("Pacmap", opts)?;
    let mut params = Pacmap::new();
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    if let Some(v) = o.n_neighbors {
        params = params.n_neighbors(v);
    }
    if let Some(v) = o.mn_ratio {
        params = params.mn_ratio(v);
    }
    if let Some(v) = o.fp_ratio {
        params = params.fp_ratio(v);
    }
    if let Some(v) = o.learning_rate {
        params = params.learning_rate(v);
    }
    if let Some(v) = o.num_iters {
        params = params.num_iters(v);
    }
    if let Some(v) = o.random_state {
        params = params.random_state(v);
    }
    if let Some(v) = o.apply_pca {
        params = params.apply_pca(v);
    }
    match o.init.as_deref() {
        None | Some("pca") => {}
        Some("random") => params = params.init(PacmapInit::Random),
        Some(other) => {
            return Err(invalid_option(
                "Pacmap",
                "init",
                other,
                "\"pca\", \"random\"",
            ));
        }
    }
    let x = view("Pacmap", data, rows, cols)?;
    observed(
        "Pacmap",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawPacmap)
}

/// `[i, j]` pairs as an `(m, 2)` index matrix.
fn pairs(list: &ndarray::Array2<usize>) -> JsValue {
    let data = list.iter().map(|&v| index(v)).collect();
    index_matrix(list.nrows(), list.ncols(), data)
}

#[wasm_bindgen]
impl RawPacmap {
    pub fn stopped_early(&self) -> bool {
        self.0.stopped_early()
    }
    pub fn n_iter(&self) -> usize {
        self.0.n_iter()
    }
    pub fn embedding(&self) -> JsValue {
        matrix(self.0.embedding())
    }
    pub fn pair_neighbors(&self) -> JsValue {
        pairs(self.0.pairs().neighbors())
    }
    pub fn pair_mid_near(&self) -> JsValue {
        pairs(self.0.pairs().mid_near())
    }
    pub fn pair_further(&self) -> JsValue {
        pairs(self.0.pairs().further())
    }
}

// -------------------------------------------------------------------- t-SNE

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TsneOptions {
    n_components: Option<usize>,
    perplexity: Option<f64>,
    learning_rate: Option<f64>,
    n_iter: Option<usize>,
    early_exaggeration: Option<f64>,
    early_exaggeration_iter: Option<usize>,
    metric: Option<String>,
    random_state: Option<u64>,
    initial_embedding: Option<MatrixOption>,
}

#[wasm_bindgen]
pub struct RawTsne(TsneModel);

#[wasm_bindgen]
pub fn tsne_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawTsne, JsValue> {
    let o: TsneOptions = options("Tsne", opts)?;
    let mut params = Tsne::new();
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    if let Some(v) = o.perplexity {
        params = params.perplexity(v);
    }
    if let Some(v) = o.learning_rate {
        params = params.learning_rate(v);
    }
    if let Some(v) = o.n_iter {
        params = params.n_iter(v);
    }
    if let Some(v) = o.early_exaggeration {
        params = params.early_exaggeration(v);
    }
    if let Some(v) = o.early_exaggeration_iter {
        params = params.early_exaggeration_iter(v);
    }
    if let Some(m) = metric("Tsne", o.metric.as_deref())? {
        params = params.metric(m);
    }
    if let Some(v) = o.random_state {
        params = params.random_state(v);
    }
    if let Some(m) = o.initial_embedding {
        params = params.initial_embedding(m.into_array("Tsne", "initialEmbedding")?);
    }
    let x = view("Tsne", data, rows, cols)?;
    observed(
        "Tsne",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawTsne)
}

#[wasm_bindgen]
impl RawTsne {
    pub fn stopped_early(&self) -> bool {
        self.0.stopped_early()
    }
    pub fn n_iter(&self) -> usize {
        self.0.n_iter()
    }
    pub fn embedding(&self) -> JsValue {
        matrix(self.0.embedding())
    }
    pub fn kl_divergence(&self) -> f64 {
        self.0.kl_divergence()
    }
}

// --------------------------------------------------------------------- UMAP

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UmapOptions {
    n_neighbors: Option<usize>,
    n_components: Option<usize>,
    min_dist: Option<f64>,
    spread: Option<f64>,
    metric: Option<String>,
    n_epochs: Option<usize>,
    learning_rate: Option<f64>,
    negative_sample_rate: Option<usize>,
    random_state: Option<u64>,
    init: Option<String>,
}

#[wasm_bindgen]
pub struct RawUmap(UmapModel);

#[wasm_bindgen]
pub fn umap_fit(
    data: &[f64],
    rows: usize,
    cols: usize,
    opts: JsValue,
    progress: Option<js_sys::Function>,
) -> Result<RawUmap, JsValue> {
    let o: UmapOptions = options("Umap", opts)?;
    let mut params = Umap::new();
    if let Some(v) = o.n_neighbors {
        params = params.n_neighbors(v);
    }
    if let Some(v) = o.n_components {
        params = params.n_components(v);
    }
    if let Some(v) = o.min_dist {
        params = params.min_dist(v);
    }
    if let Some(v) = o.spread {
        params = params.spread(v);
    }
    if let Some(m) = metric("Umap", o.metric.as_deref())? {
        params = params.metric(m);
    }
    if let Some(v) = o.n_epochs {
        params = params.n_epochs(v);
    }
    if let Some(v) = o.learning_rate {
        params = params.learning_rate(v);
    }
    if let Some(v) = o.negative_sample_rate {
        params = params.negative_sample_rate(v);
    }
    if let Some(v) = o.random_state {
        params = params.random_state(v);
    }
    match o.init.as_deref() {
        None | Some("spectral") => {}
        Some("random") => params = params.init(UmapInit::Random),
        Some(other) => {
            return Err(invalid_option(
                "Umap",
                "init",
                other,
                "\"spectral\", \"random\"",
            ));
        }
    }
    let x = view("Umap", data, rows, cols)?;
    observed(
        "Umap",
        progress,
        || params.fit(x),
        |watch| params.fit_with(x, watch),
    )
    .map(RawUmap)
}

#[wasm_bindgen]
impl RawUmap {
    pub fn stopped_early(&self) -> bool {
        self.0.stopped_early()
    }
    pub fn n_epochs_run(&self) -> usize {
        self.0.n_epochs_run()
    }
    pub fn transform(&self, data: &[f64], rows: usize, cols: usize) -> Result<JsValue, JsValue> {
        let y = self
            .0
            .transform(view("Umap", data, rows, cols)?)
            .map_err(|e| e.to_js("Umap"))?;
        Ok(matrix(&y))
    }
    pub fn embedding(&self) -> JsValue {
        matrix(self.0.embedding())
    }
    pub fn init_used(&self) -> String {
        match self.0.init_used() {
            UmapInit::Random => "random",
            _ => "spectral",
        }
        .to_owned()
    }
}
