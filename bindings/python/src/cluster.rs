use numpy::ndarray::{Ix1, Ix2, Ix3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn,
};
use crate::progress::observed;
use pyo3::{exceptions::PyValueError, prelude::*};
use raso::cluster::{
    Agglomerative, AgglomerativeModel, CovarianceType, Covariances, Dbscan, DbscanModel,
    DistanceMetric, GaussianMixture, GaussianMixtureModel, KMeans, KMeansModel, Linkage,
    Precisions,
};
/// The message of `ClusterError::NotFitted`, which the Rust crate no longer
/// has; stateful wrappers raise it themselves, so Python sees the same error.
const CLUSTER_NOT_FITTED: &str = "estimator is not fitted";

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn metric(s: &str) -> PyResult<DistanceMetric> {
    match s {
        "euclidean" => Ok(DistanceMetric::Euclidean),
        "cosine" => Ok(DistanceMetric::Cosine),
        "manhattan" => Ok(DistanceMetric::Manhattan),
        _ => Err(err("unknown metric")),
    }
}
fn linkage(s: &str) -> PyResult<Linkage> {
    match s {
        "ward" => Ok(Linkage::Ward),
        "single" => Ok(Linkage::Single),
        "average" => Ok(Linkage::Average),
        "complete" => Ok(Linkage::Complete),
        _ => Err(err("unknown linkage")),
    }
}
fn covariance(s: &str) -> PyResult<CovarianceType> {
    match s {
        "full" => Ok(CovarianceType::Full),
        "diag" => Ok(CovarianceType::Diag),
        "spherical" => Ok(CovarianceType::Spherical),
        "tied" => Ok(CovarianceType::Tied),
        _ => Err(err("unknown covariance type")),
    }
}

fn precisions(kind: CovarianceType, p: PyReadonlyArrayDyn<'_, f64>) -> PyResult<Precisions> {
    let a = p.as_array().to_owned();
    let shape = || err("precisions_init has the wrong number of dimensions for covariance_type");
    Ok(match kind {
        CovarianceType::Full => {
            Precisions::Full(a.into_dimensionality::<Ix3>().map_err(|_| shape())?)
        }
        CovarianceType::Tied => {
            Precisions::Tied(a.into_dimensionality::<Ix2>().map_err(|_| shape())?)
        }
        CovarianceType::Diag => {
            Precisions::Diag(a.into_dimensionality::<Ix2>().map_err(|_| shape())?)
        }
        CovarianceType::Spherical => {
            Precisions::Spherical(a.into_dimensionality::<Ix1>().map_err(|_| shape())?)
        }
    })
}

#[pyclass(name = "_KMeansModel")]
struct PyKMeans {
    params: KMeans,
    model: Option<KMeansModel>,
}
impl PyKMeans {
    fn fitted(&self) -> PyResult<&KMeansModel> {
        self.model.as_ref().ok_or_else(|| err(CLUSTER_NOT_FITTED))
    }
}
#[pymethods]
impl PyKMeans {
    #[new]
    #[pyo3(signature=(n_clusters, n_init, max_iter, tol, random_state, init_centers=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_clusters: usize,
        n_init: usize,
        max_iter: usize,
        tol: f64,
        random_state: Option<u64>,
        init_centers: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let mut inner = KMeans::new()
            .n_clusters(n_clusters)
            .n_init(n_init)
            .max_iter(max_iter)
            .tol(tol)
            .random_state(random_state.unwrap_or(42));
        if let Some(c) = init_centers {
            inner = inner.init_centers(c.as_array().to_owned());
        }
        Ok(Self {
            params: inner,
            model: None,
        })
    }
    #[pyo3(signature=(data, callback=None))]
    fn fit(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f64>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let x = data.as_array().to_owned();
        let params = &self.params;
        let model = observed(py, callback, |watch| params.fit_with(x.view(), watch))?;
        self.model = Some(model);
        Ok(())
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let model = self.fitted()?;
        let x = data.as_array().to_owned();
        Ok(py
            .detach(|| model.predict(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let x = data.as_array().to_owned();
        Ok(py
            .detach(|| model.transform(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn labels<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i32>>> {
        self.model
            .as_ref()
            .map(|m| m.labels().to_owned().into_pyarray(py))
    }
    fn cluster_centers<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.cluster_centers().to_owned().into_pyarray(py))
    }
    fn inertia(&self) -> Option<f64> {
        self.model.as_ref().map(KMeansModel::inertia)
    }
    /// Whether a callback stopped the last fit early.
    fn stopped_early(&self) -> Option<bool> {
        self.model.as_ref().map(|m| m.stopped_early())
    }
    fn n_iter(&self) -> Option<usize> {
        self.model.as_ref().map(KMeansModel::n_iter)
    }
}

#[pyclass(name = "_DbscanModel")]
struct PyDbscan {
    params: Dbscan,
    model: Option<DbscanModel>,
}
#[pymethods]
impl PyDbscan {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(eps: f64, min_samples: usize, metric_name: &str) -> PyResult<Self> {
        Ok(Self {
            params: Dbscan::new()
                .eps(eps)
                .min_samples(min_samples)
                .metric(metric(metric_name)?),
            model: None,
        })
    }
    #[pyo3(signature=(data, callback=None))]
    fn fit(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f64>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let x = data.as_array().to_owned();
        let params = &self.params;
        let model = observed(py, callback, |watch| params.fit_with(x.view(), watch))?;
        self.model = Some(model);
        Ok(())
    }
    fn labels<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i32>>> {
        self.model
            .as_ref()
            .map(|m| m.labels().to_owned().into_pyarray(py))
    }
    fn core_sample_indices<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<usize>>> {
        self.model
            .as_ref()
            .map(|m| m.core_sample_indices().to_owned().into_pyarray(py))
    }
}

#[pyclass(name = "_AgglomerativeModel")]
struct PyAgglomerative {
    params: Agglomerative,
    model: Option<AgglomerativeModel>,
}
#[pymethods]
impl PyAgglomerative {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(n_clusters: usize, linkage_name: &str, metric_name: &str) -> PyResult<Self> {
        Ok(Self {
            params: Agglomerative::new()
                .n_clusters(n_clusters)
                .linkage(linkage(linkage_name)?)
                .metric(metric(metric_name)?),
            model: None,
        })
    }
    #[pyo3(signature=(data, callback=None))]
    fn fit(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f64>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let x = data.as_array().to_owned();
        let params = &self.params;
        let model = observed(py, callback, |watch| params.fit_with(x.view(), watch))?;
        self.model = Some(model);
        Ok(())
    }
    fn labels<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i32>>> {
        self.model
            .as_ref()
            .map(|m| m.labels().to_owned().into_pyarray(py))
    }
    fn children<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<usize>>> {
        self.model
            .as_ref()
            .map(|m| m.children().to_owned().into_pyarray(py))
    }
    fn distances<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.distances().to_owned().into_pyarray(py))
    }
}

#[pyclass(name = "_GaussianMixtureModel")]
struct PyGaussianMixture {
    params: GaussianMixture,
    model: Option<GaussianMixtureModel>,
}
impl PyGaussianMixture {
    fn fitted(&self) -> PyResult<&GaussianMixtureModel> {
        self.model.as_ref().ok_or_else(|| err(CLUSTER_NOT_FITTED))
    }
}
#[pymethods]
impl PyGaussianMixture {
    #[new]
    #[pyo3(signature=(
        n_components, covariance_type, reg_covar, max_iter, tol, n_init, random_state,
        weights_init=None, means_init=None, precisions_init=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_components: usize,
        covariance_type: &str,
        reg_covar: f64,
        max_iter: usize,
        tol: f64,
        n_init: usize,
        random_state: Option<u64>,
        weights_init: Option<PyReadonlyArray1<'_, f64>>,
        means_init: Option<PyReadonlyArray2<'_, f64>>,
        precisions_init: Option<PyReadonlyArrayDyn<'_, f64>>,
    ) -> PyResult<Self> {
        let kind = covariance(covariance_type)?;
        let mut inner = GaussianMixture::new()
            .n_components(n_components)
            .covariance_type(kind)
            .reg_covar(reg_covar)
            .max_iter(max_iter)
            .tol(tol)
            .n_init(n_init)
            .random_state(random_state.unwrap_or(0));
        if let Some(w) = weights_init {
            inner = inner.weights_init(w.as_array().to_owned());
        }
        if let Some(m) = means_init {
            inner = inner.means_init(m.as_array().to_owned());
        }
        if let Some(p) = precisions_init {
            inner = inner.precisions_init(precisions(kind, p)?);
        }
        Ok(Self {
            params: inner,
            model: None,
        })
    }
    #[pyo3(signature=(data, callback=None))]
    fn fit(
        &mut self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f64>,
        callback: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        let x = data.as_array().to_owned();
        let params = &self.params;
        let model = observed(py, callback, |watch| params.fit_with(x.view(), watch))?;
        self.model = Some(model);
        Ok(())
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let model = self.fitted()?;
        let x = data.as_array().to_owned();
        Ok(py
            .detach(|| model.predict(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let x = data.as_array().to_owned();
        Ok(py
            .detach(|| model.predict_proba(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn score_samples<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let model = self.fitted()?;
        let x = data.as_array().to_owned();
        Ok(py
            .detach(|| model.score_samples(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.weights().to_owned().into_pyarray(py))
    }
    fn means<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.means().to_owned().into_pyarray(py))
    }
    /// Whether a callback stopped the last fit early.
    fn stopped_early(&self) -> Option<bool> {
        self.model.as_ref().map(|m| m.stopped_early())
    }
    fn n_iter(&self) -> Option<usize> {
        self.model.as_ref().map(GaussianMixtureModel::n_iter)
    }
    fn lower_bound(&self) -> Option<f64> {
        self.model.as_ref().map(GaussianMixtureModel::lower_bound)
    }
    fn converged(&self) -> bool {
        self.model
            .as_ref()
            .is_some_and(GaussianMixtureModel::converged)
    }
    fn covariances<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<f64>>> {
        self.model.as_ref().map(|m| match m.covariances() {
            Covariances::Full(a) => a.clone().into_dyn().into_pyarray(py),
            Covariances::Diag(a) => a.clone().into_dyn().into_pyarray(py),
            Covariances::Spherical(a) => a.clone().into_dyn().into_pyarray(py),
            Covariances::Tied(a) => a.clone().into_dyn().into_pyarray(py),
        })
    }
    fn aic(&self, py: Python<'_>, data: PyReadonlyArray2<'_, f64>) -> PyResult<f64> {
        let model = self.fitted()?;
        let x = data.as_array().to_owned();
        py.detach(|| model.aic(x.view())).map_err(err)
    }
    fn bic(&self, py: Python<'_>, data: PyReadonlyArray2<'_, f64>) -> PyResult<f64> {
        let model = self.fitted()?;
        let x = data.as_array().to_owned();
        py.detach(|| model.bic(x.view())).map_err(err)
    }
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyKMeans>()?;
    m.add_class::<PyDbscan>()?;
    m.add_class::<PyAgglomerative>()?;
    m.add_class::<PyGaussianMixture>()?;
    Ok(())
}
