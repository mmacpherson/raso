use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raso::hdbscan::{
    ClusterSelectionMethod, DistanceMetric as HdbscanMetric, Hdbscan as RustHdbscan,
};
use raso::umap::{DistanceMetric as UmapMetric, Umap as RustUmap};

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
    inner: RustUmap,
}

#[pymethods]
impl PyUmapModel {
    #[new]
    #[pyo3(signature = (n_neighbors=15, n_components=2, min_dist=0.1, spread=1.0, metric="euclidean", n_epochs=None, learning_rate=1.0, negative_sample_rate=5, random_state=None))]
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
    ) -> PyResult<Self> {
        let metric = parse_umap_metric(metric)?;
        let mut model = RustUmap::new()
            .n_neighbors(n_neighbors)
            .n_components(n_components)
            .min_dist(min_dist)
            .spread(spread)
            .metric(metric)
            .learning_rate(learning_rate)
            .negative_sample_rate(negative_sample_rate);
        if let Some(epochs) = n_epochs {
            model = model.n_epochs(epochs);
        }
        if let Some(seed) = random_state {
            model = model.random_state(seed);
        }
        Ok(Self { inner: model })
    }

    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let owned = data.as_array().to_owned();
        let embedding = py
            .allow_threads(|| self.inner.fit_transform(owned.view()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(embedding.into_pyarray(py))
    }

    fn fit(&mut self, py: Python<'_>, data: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let owned = data.as_array().to_owned();
        py.allow_threads(|| self.inner.fit(owned.view()).map(|_| ()))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let owned = data.as_array().to_owned();
        let embedding = py
            .allow_threads(|| self.inner.transform(owned.view()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(embedding.into_pyarray(py))
    }

    fn embedding<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .embedding()
            .map(|e| e.to_owned().into_pyarray(py))
    }
}

type HdbscanFitTuple<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[pyfunction]
#[pyo3(signature = (data, min_cluster_size=5, min_samples=None, metric="euclidean", cluster_selection_epsilon=0.0, cluster_selection_method="eom", allow_single_cluster=false))]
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
    let result = py
        .allow_threads(|| model.fit(owned.view()))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok((
        result.labels.into_pyarray(py),
        result.probabilities.into_pyarray(py),
        result.cluster_persistence.into_pyarray(py),
    ))
}

#[pymodule]
fn _raso(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyUmapModel>()?;
    m.add_function(wrap_pyfunction!(_hdbscan_fit, m)?)?;
    Ok(())
}
