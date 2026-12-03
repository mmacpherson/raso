use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use raso::cluster::{
    Agglomerative, CovarianceType, Covariances, Dbscan, DistanceMetric, GaussianMixture, KMeans,
    Linkage,
};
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

#[pyclass(name = "_KMeansModel")]
struct PyKMeans {
    inner: KMeans,
}
#[pymethods]
impl PyKMeans {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_clusters: usize,
        n_init: usize,
        max_iter: usize,
        tol: f64,
        random_state: Option<u64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: KMeans::new()
                .n_clusters(n_clusters)
                .n_init(n_init)
                .max_iter(max_iter)
                .tol(tol)
                .random_state(random_state.unwrap_or(42)),
        })
    }
    fn fit(&mut self, py: Python<'_>, data: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let x = data.as_array().to_owned();
        py.allow_threads(|| self.inner.fit(x.view()).map(|_| ()))
            .map_err(err)
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let x = data.as_array().to_owned();
        Ok(py
            .allow_threads(|| self.inner.predict(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = data.as_array().to_owned();
        Ok(py
            .allow_threads(|| self.inner.transform(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn labels<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i32>>> {
        self.inner.labels().map(|x| x.to_owned().into_pyarray(py))
    }
    fn cluster_centers<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner
            .cluster_centers()
            .map(|x| x.to_owned().into_pyarray(py))
    }
    fn inertia(&self) -> Option<f64> {
        self.inner.inertia()
    }
    fn n_iter(&self) -> Option<usize> {
        self.inner.n_iter()
    }
}

#[pyclass(name = "_DbscanModel")]
struct PyDbscan {
    inner: Dbscan,
}
#[pymethods]
impl PyDbscan {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(eps: f64, min_samples: usize, metric_name: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Dbscan::new()
                .eps(eps)
                .min_samples(min_samples)
                .metric(metric(metric_name)?),
        })
    }
    fn fit(&mut self, py: Python<'_>, data: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let x = data.as_array().to_owned();
        py.allow_threads(|| self.inner.fit(x.view()).map(|_| ()))
            .map_err(err)
    }
    fn labels<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i32>>> {
        self.inner.labels().map(|x| x.to_owned().into_pyarray(py))
    }
    fn core_sample_indices<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<usize>>> {
        self.inner
            .core_sample_indices()
            .map(|x| x.to_owned().into_pyarray(py))
    }
}

#[pyclass(name = "_AgglomerativeModel")]
struct PyAgglomerative {
    inner: Agglomerative,
}
#[pymethods]
impl PyAgglomerative {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(n_clusters: usize, linkage_name: &str, metric_name: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Agglomerative::new()
                .n_clusters(n_clusters)
                .linkage(linkage(linkage_name)?)
                .metric(metric(metric_name)?),
        })
    }
    fn fit(&mut self, py: Python<'_>, data: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let x = data.as_array().to_owned();
        py.allow_threads(|| self.inner.fit(x.view()).map(|_| ()))
            .map_err(err)
    }
    fn labels<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<i32>>> {
        self.inner.labels().map(|x| x.to_owned().into_pyarray(py))
    }
    fn children<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<usize>>> {
        self.inner.children().map(|x| x.to_owned().into_pyarray(py))
    }
    fn distances<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .distances()
            .map(|x| x.to_owned().into_pyarray(py))
    }
}

#[pyclass(name = "_GaussianMixtureModel")]
struct PyGaussianMixture {
    inner: GaussianMixture,
}
#[pymethods]
impl PyGaussianMixture {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_components: usize,
        covariance_type: &str,
        reg_covar: f64,
        max_iter: usize,
        tol: f64,
        n_init: usize,
        random_state: Option<u64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: GaussianMixture::new()
                .n_components(n_components)
                .covariance_type(covariance(covariance_type)?)
                .reg_covar(reg_covar)
                .max_iter(max_iter)
                .tol(tol)
                .n_init(n_init)
                .random_state(random_state.unwrap_or(42)),
        })
    }
    fn fit(&mut self, py: Python<'_>, data: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let x = data.as_array().to_owned();
        py.allow_threads(|| self.inner.fit(x.view()).map(|_| ()))
            .map_err(err)
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let x = data.as_array().to_owned();
        Ok(py
            .allow_threads(|| self.inner.predict(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = data.as_array().to_owned();
        Ok(py
            .allow_threads(|| self.inner.predict_proba(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn score_samples<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = data.as_array().to_owned();
        Ok(py
            .allow_threads(|| self.inner.score_samples(x.view()))
            .map_err(err)?
            .into_pyarray(py))
    }
    fn weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.weights().map(|x| x.to_owned().into_pyarray(py))
    }
    fn means<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.inner.means().map(|x| x.to_owned().into_pyarray(py))
    }
    fn n_iter(&self) -> Option<usize> {
        self.inner.n_iter()
    }
    fn lower_bound(&self) -> Option<f64> {
        self.inner.lower_bound()
    }
    fn converged(&self) -> bool {
        self.inner.converged()
    }
    fn covariances<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<f64>>> {
        self.inner.covariances().map(|c| match c {
            Covariances::Full(a) => a.clone().into_dyn().into_pyarray(py),
            Covariances::Diag(a) => a.clone().into_dyn().into_pyarray(py),
            Covariances::Spherical(a) => a.clone().into_dyn().into_pyarray(py),
            Covariances::Tied(a) => a.clone().into_dyn().into_pyarray(py),
        })
    }
    fn aic(&self, py: Python<'_>, data: PyReadonlyArray2<'_, f64>) -> PyResult<f64> {
        let x = data.as_array().to_owned();
        py.allow_threads(|| self.inner.aic(x.view())).map_err(err)
    }
    fn bic(&self, py: Python<'_>, data: PyReadonlyArray2<'_, f64>) -> PyResult<f64> {
        let x = data.as_array().to_owned();
        py.allow_threads(|| self.inner.bic(x.view())).map_err(err)
    }
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyKMeans>()?;
    m.add_class::<PyDbscan>()?;
    m.add_class::<PyAgglomerative>()?;
    m.add_class::<PyGaussianMixture>()?;
    Ok(())
}
