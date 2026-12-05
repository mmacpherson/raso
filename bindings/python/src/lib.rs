mod cluster;
mod dr_suite;
mod progress;
use progress::observed;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raso::cluster::hdbscan::{
    ClusterSelectionMethod, DistanceMetric as HdbscanMetric, Hdbscan as RustHdbscan,
};
use raso::projection::mds::Mds as RustMds;
use raso::projection::pca::{
    Pca as RustPca, PcaModel as RustPcaModel, Ppca as RustPpca, PpcaModel as RustPpcaModel,
    PpcaSolver, PpcaStop,
};

/// The message of the `NotFitted` errors that the Rust crate no longer has;
/// stateful wrappers raise it themselves, so Python sees the same error.
pub(crate) const NOT_FITTED: &str = "model has not been fitted";
use raso::projection::tsne::{DistanceMetric as TsneMetric, Tsne as RustTsne};
use raso::projection::umap::{
    DistanceMetric as UmapMetric, Umap as RustUmap, UmapInit, UmapModel as RustUmapModel,
};

fn parse_umap_metric(metric: &str) -> PyResult<UmapMetric> {
    match metric {
        "euclidean" => Ok(UmapMetric::Euclidean),
        "cosine" => Ok(UmapMetric::Cosine),
        "manhattan" => Ok(UmapMetric::Manhattan),
        other => Err(PyValueError::new_err(format!(
            "unknown metric '{other}' (expected 'euclidean', 'cosine', or 'manhattan')"
        ))),
    }
}

fn parse_tsne_metric(metric: &str) -> PyResult<TsneMetric> {
    match metric {
        "euclidean" => Ok(TsneMetric::Euclidean),
        "cosine" => Ok(TsneMetric::Cosine),
        "manhattan" => Ok(TsneMetric::Manhattan),
        other => Err(PyValueError::new_err(format!(
            "unknown metric '{other}' (expected 'euclidean', 'cosine', or 'manhattan')"
        ))),
    }
}

fn parse_hdbscan_metric(metric: &str) -> PyResult<HdbscanMetric> {
    match metric {
        "euclidean" => Ok(HdbscanMetric::Euclidean),
        "cosine" => Ok(HdbscanMetric::Cosine),
        "manhattan" => Ok(HdbscanMetric::Manhattan),
        other => Err(PyValueError::new_err(format!(
            "unknown metric '{other}' (expected 'euclidean', 'cosine', or 'manhattan')"
        ))),
    }
}

fn parse_selection_method(method: &str) -> PyResult<ClusterSelectionMethod> {
    match method {
        "eom" => Ok(ClusterSelectionMethod::Eom),
        "leaf" => Ok(ClusterSelectionMethod::Leaf),
        other => Err(PyValueError::new_err(format!(
            "unknown cluster_selection_method '{other}' (expected 'eom' or 'leaf')"
        ))),
    }
}

#[pyclass(name = "_UmapModel")]
struct PyUmapModel {
    params: RustUmap,
    model: Option<RustUmapModel>,
}

impl PyUmapModel {
    fn fitted(&self) -> PyResult<&RustUmapModel> {
        self.model
            .as_ref()
            .ok_or_else(|| PyValueError::new_err(NOT_FITTED))
    }
}

#[pymethods]
impl PyUmapModel {
    #[new]
    #[pyo3(signature = (n_neighbors=15, n_components=2, min_dist=0.1, spread=1.0, metric="euclidean", n_epochs=None, learning_rate=1.0, negative_sample_rate=5, random_state=None, init="spectral"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_neighbors: usize,
        n_components: usize,
        min_dist: f64,
        spread: f64,
        metric: &str,
        n_epochs: Option<usize>,
        learning_rate: f64,
        negative_sample_rate: usize,
        random_state: Option<u64>,
        init: &str,
    ) -> PyResult<Self> {
        let metric = parse_umap_metric(metric)?;
        let init = match init {
            "spectral" => UmapInit::Spectral,
            "random" => UmapInit::Random,
            other => {
                return Err(PyValueError::new_err(format!(
                    "init must be 'spectral' or 'random', got {other:?}"
                )));
            }
        };
        let mut model = RustUmap::new()
            .n_neighbors(n_neighbors)
            .n_components(n_components)
            .min_dist(min_dist)
            .spread(spread)
            .metric(metric)
            .learning_rate(learning_rate)
            .negative_sample_rate(negative_sample_rate)
            .init(init);
        if let Some(epochs) = n_epochs {
            model = model.n_epochs(epochs);
        }
        if let Some(seed) = random_state {
            model = model.random_state(seed);
        }
        Ok(Self {
            params: model,
            model: None,
        })
    }

    #[pyo3(signature = (data, callback=None))]
    fn fit(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f64>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let owned = data.as_array().to_owned();
        let params = &self.params;
        let model = observed(py, callback, |watch| params.fit_with(owned.view(), watch))?;
        self.model = Some(model);
        Ok(())
    }

    /// Whether a callback stopped the last fit early.
    fn stopped_early(&self) -> Option<bool> {
        self.model.as_ref().map(RustUmapModel::stopped_early)
    }

    /// Epochs of SGD run: n_epochs, fewer if stopped, 0 with no edges.
    fn n_epochs_run(&self) -> Option<usize> {
        self.model.as_ref().map(RustUmapModel::n_epochs_run)
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = data.as_array().to_owned();
        let embedding = py
            .detach(|| model.transform(owned.view()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(embedding.into_pyarray(py))
    }

    fn embedding<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.embedding().to_owned().into_pyarray(py))
    }

    /// "spectral" or "random": the initialisation the last fit actually used.
    fn init_used(&self) -> Option<&'static str> {
        self.model.as_ref().map(|m| match m.init_used() {
            UmapInit::Random => "random",
            _ => "spectral",
        })
    }
}

#[pyclass(name = "_PcaModel")]
struct PyPcaModel {
    params: RustPca,
    model: Option<RustPcaModel>,
}

impl PyPcaModel {
    fn fitted(&self) -> PyResult<&RustPcaModel> {
        self.model
            .as_ref()
            .ok_or_else(|| PyValueError::new_err(NOT_FITTED))
    }
}

#[pymethods]
impl PyPcaModel {
    #[new]
    #[pyo3(signature = (n_components=2))]
    fn new(n_components: usize) -> Self {
        Self {
            params: RustPca::new().n_components(n_components),
            model: None,
        }
    }

    #[pyo3(signature = (data, callback=None))]
    fn fit(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f64>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let owned = data.as_array().to_owned();
        let params = &self.params;
        let model = observed(py, callback, |watch| params.fit_with(owned.view(), watch))?;
        self.model = Some(model);
        Ok(())
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = data.as_array().to_owned();
        let scores = py
            .detach(|| model.transform(owned.view()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(scores.into_pyarray(py))
    }

    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        scores: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = scores.as_array().to_owned();
        let recon = py
            .detach(|| model.inverse_transform(owned.view()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(recon.into_pyarray(py))
    }

    fn components<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.components().to_owned().into_pyarray(py))
    }

    fn mean<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.mean().to_owned().into_pyarray(py))
    }

    fn explained_variance<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.explained_variance().to_owned().into_pyarray(py))
    }

    fn explained_variance_ratio<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.explained_variance_ratio().to_owned().into_pyarray(py))
    }
}

#[pyclass(name = "_PpcaModel")]
struct PyPpcaModel {
    params: RustPpca,
    model: Option<RustPpcaModel>,
}

impl PyPpcaModel {
    fn fitted(&self) -> PyResult<&RustPpcaModel> {
        self.model
            .as_ref()
            .ok_or_else(|| PyValueError::new_err(NOT_FITTED))
    }
}

#[pymethods]
impl PyPpcaModel {
    #[new]
    #[pyo3(signature = (n_components=2, max_iter=500, tol=1e-6, random_state=0, solver="closed_form"))]
    fn new(
        n_components: usize,
        max_iter: usize,
        tol: f64,
        random_state: u64,
        solver: &str,
    ) -> PyResult<Self> {
        let solver = match solver {
            "closed_form" => PpcaSolver::ClosedForm,
            "em" => PpcaSolver::Em,
            other => {
                return Err(PyValueError::new_err(format!(
                    "solver must be 'closed_form' or 'em', got {other:?}"
                )));
            }
        };
        Ok(Self {
            params: RustPpca::new()
                .n_components(n_components)
                .max_iter(max_iter)
                .tol(tol)
                .random_state(random_state)
                .solver(solver),
            model: None,
        })
    }

    #[pyo3(signature = (data, callback=None))]
    fn fit(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f64>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let owned = data.as_array().to_owned();
        let params = &self.params;
        let model = observed(py, callback, |watch| params.fit_with(owned.view(), watch))?;
        self.model = Some(model);
        Ok(())
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = data.as_array().to_owned();
        let latent = py
            .detach(|| model.transform(owned.view()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(latent.into_pyarray(py))
    }

    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        latent: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = latent.as_array().to_owned();
        let recon = py
            .detach(|| model.inverse_transform(owned.view()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(recon.into_pyarray(py))
    }

    fn observation_mean<'py>(
        &self,
        py: Python<'py>,
        latent: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = latent.as_array().to_owned();
        let generated = py
            .detach(|| model.observation_mean(owned.view()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(generated.into_pyarray(py))
    }

    fn components<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.components().to_owned().into_pyarray(py))
    }

    fn mean<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.mean().to_owned().into_pyarray(py))
    }

    fn noise_variance(&self) -> Option<f64> {
        self.model.as_ref().map(RustPpcaModel::noise_variance)
    }

    /// "closed_form" or "em": the solver that produced the fitted model.
    fn solver_used(&self) -> Option<&'static str> {
        self.model.as_ref().map(|m| match m.solver_used() {
            PpcaSolver::Em => "em",
            _ => "closed_form",
        })
    }

    /// "converged", "stalled", "max_iter" or "stopped": why the fit ended.
    fn stop_reason(&self) -> Option<&'static str> {
        self.model.as_ref().map(|m| match m.stop_reason() {
            PpcaStop::Stalled => "stalled",
            PpcaStop::MaxIter => "max_iter",
            PpcaStop::Stopped => "stopped",
            _ => "converged",
        })
    }

    /// Whether a callback stopped the last fit early.
    fn stopped_early(&self) -> Option<bool> {
        self.model.as_ref().map(RustPpcaModel::stopped_early)
    }

    fn converged(&self) -> Option<bool> {
        self.model.as_ref().map(RustPpcaModel::converged)
    }

    fn n_iter(&self) -> Option<usize> {
        self.model.as_ref().map(RustPpcaModel::n_iter)
    }

    fn log_likelihood_history<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.log_likelihood_history().to_owned().into_pyarray(py))
    }
}

type HdbscanFitTuple<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[pyfunction]
#[pyo3(signature = (data, min_cluster_size=5, min_samples=None, metric="euclidean", cluster_selection_epsilon=0.0, cluster_selection_method="eom", allow_single_cluster=false, callback=None))]
#[allow(clippy::too_many_arguments)]
fn _hdbscan_fit<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    min_cluster_size: usize,
    min_samples: Option<usize>,
    metric: &str,
    cluster_selection_epsilon: f64,
    cluster_selection_method: &str,
    allow_single_cluster: bool,
    callback: Option<Py<PyAny>>,
) -> PyResult<HdbscanFitTuple<'py>> {
    let metric = parse_hdbscan_metric(metric)?;
    let method = parse_selection_method(cluster_selection_method)?;
    let mut model = RustHdbscan::new()
        .min_cluster_size(min_cluster_size)
        .metric(metric)
        .cluster_selection_epsilon(cluster_selection_epsilon)
        .cluster_selection_method(method)
        .allow_single_cluster(allow_single_cluster);
    if let Some(ms) = min_samples {
        model = model.min_samples(ms);
    }

    let owned = data.as_array().to_owned();
    let result = observed(py, callback, |watch| model.fit_with(owned.view(), watch))?;

    let probabilities = result.probabilities().to_owned().into_pyarray(py);
    let cluster_persistence = result.cluster_persistence().to_owned().into_pyarray(py);
    Ok((
        result.into_labels().into_pyarray(py),
        probabilities,
        cluster_persistence,
    ))
}

type MdsFitTuple<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);

#[pyfunction]
#[pyo3(signature = (data, n_components=2, precomputed=false, callback=None))]
fn _mds_fit_transform<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    n_components: usize,
    precomputed: bool,
    callback: Option<Py<PyAny>>,
) -> PyResult<MdsFitTuple<'py>> {
    let owned = data.as_array().to_owned();
    let params = RustMds::new().n_components(n_components);
    let model = observed(py, callback, |watch| {
        if precomputed {
            params.fit_distances_with(owned.view(), watch)
        } else {
            params.fit_with(owned.view(), watch)
        }
    })?;
    let eigenvalues = model.eigenvalues().clone();
    let embedding = model.into_embedding();
    Ok((embedding.into_pyarray(py), eigenvalues.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (data, n_components=2, perplexity=30.0, learning_rate=200.0, n_iter=1000, early_exaggeration=12.0, early_exaggeration_iter=250, metric="euclidean", random_state=None, init=None, callback=None))]
#[allow(clippy::too_many_arguments)]
fn _tsne_fit_transform<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    n_components: usize,
    perplexity: f64,
    learning_rate: f64,
    n_iter: usize,
    early_exaggeration: f64,
    early_exaggeration_iter: usize,
    metric: &str,
    random_state: Option<u64>,
    init: Option<PyReadonlyArray2<'py, f64>>,
    callback: Option<Py<PyAny>>,
) -> PyResult<TsneFitTuple<'py>> {
    let metric = parse_tsne_metric(metric)?;
    let mut model = RustTsne::new()
        .n_components(n_components)
        .perplexity(perplexity)
        .learning_rate(learning_rate)
        .n_iter(n_iter)
        .early_exaggeration(early_exaggeration)
        .early_exaggeration_iter(early_exaggeration_iter)
        .metric(metric);
    if let Some(seed) = random_state {
        model = model.random_state(seed);
    }
    if let Some(init) = init {
        model = model.initial_embedding(init.as_array().to_owned());
    }
    let owned = data.as_array().to_owned();
    let fitted = observed(py, callback, |watch| model.fit_with(owned.view(), watch))?;
    let kl = fitted.kl_divergence();
    let n_iter = fitted.n_iter();
    let stopped_early = fitted.stopped_early();
    Ok((
        fitted.into_embedding().into_pyarray(py),
        kl,
        n_iter,
        stopped_early,
    ))
}

/// Embedding, KL divergence, iterations run and whether a callback stopped
/// the fit early.
type TsneFitTuple<'py> = (Bound<'py, PyArray2<f64>>, f64, usize, bool);

/// Fill the numpy crate's lazily initialised caches now, at import, so no
/// fit ever does it. The first use of its array API runs Python code (a
/// NumPy version check), and the crate unwraps that step's error with
/// `expect`: a signal there would surface from a fit as a `PanicException`.
/// Here the one step that runs Python code goes through
/// `get_array_module`, which returns its error: a signal during it makes the
/// import raise `KeyboardInterrupt`, and a later import tries again. The
/// remaining steps (the array API capsule, the borrow-checking capsule) run
/// no Python code once that cache is filled.
fn warm_numpy(py: Python<'_>) -> PyResult<()> {
    numpy::get_array_module(py)?;
    let warm = numpy::PyArray1::<f64>::zeros(py, 1, false);
    drop(numpy::PyArrayMethods::readonly(&warm));
    Ok(())
}

#[pymodule]
fn _raso(m: &Bound<'_, PyModule>) -> PyResult<()> {
    warm_numpy(m.py())?;
    progress::register(m)?;
    dr_suite::register(m)?;
    cluster::register(m)?;
    m.add_class::<PyUmapModel>()?;
    m.add_class::<PyPcaModel>()?;
    m.add_class::<PyPpcaModel>()?;
    m.add_function(wrap_pyfunction!(_hdbscan_fit, m)?)?;
    m.add_function(wrap_pyfunction!(_mds_fit_transform, m)?)?;
    m.add_function(wrap_pyfunction!(_tsne_fit_transform, m)?)?;
    Ok(())
}
