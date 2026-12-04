use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use raso::projection::manifold::{Isomap, IsomapModel};
use raso::projection::pca::{Kernel, KernelPca, KernelPcaModel};
use raso::projection::pca::{TruncatedSvd, TruncatedSvdModel};

fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass(name = "_SvdModel")]
struct PySvdModel {
    params: TruncatedSvd,
    model: Option<TruncatedSvdModel>,
}
impl PySvdModel {
    fn fitted(&self) -> PyResult<&TruncatedSvdModel> {
        self.model
            .as_ref()
            .ok_or_else(|| value_error(crate::NOT_FITTED))
    }
}
#[pymethods]
impl PySvdModel {
    #[new]
    #[pyo3(signature=(n_components=2))]
    fn new(n_components: usize) -> Self {
        Self {
            params: TruncatedSvd::new().n_components(n_components),
            model: None,
        }
    }
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let owned = data.as_array().to_owned();
        let params = &self.params;
        let (model, y) = py
            .detach(|| {
                let model = params.fit(owned.view())?;
                let y = model.transform(owned.view())?;
                Ok::<_, raso::projection::pca::SvdError>((model, y))
            })
            .map_err(value_error)?;
        self.model = Some(model);
        Ok(y.into_pyarray(py))
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = data.as_array().to_owned();
        let y = py
            .detach(|| model.transform(owned.view()))
            .map_err(value_error)?;
        Ok(y.into_pyarray(py))
    }
    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = data.as_array().to_owned();
        let y = py
            .detach(|| model.inverse_transform(owned.view()))
            .map_err(value_error)?;
        Ok(y.into_pyarray(py))
    }
    fn components<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.components().to_owned().into_pyarray(py))
    }
    fn singular_values<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.singular_values().to_owned().into_pyarray(py))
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

#[pyclass(name = "_KernelModel")]
struct PyKernelModel {
    params: KernelPca,
    model: Option<KernelPcaModel>,
}
impl PyKernelModel {
    fn fitted(&self) -> PyResult<&KernelPcaModel> {
        self.model
            .as_ref()
            .ok_or_else(|| value_error(crate::NOT_FITTED))
    }
}
#[pymethods]
impl PyKernelModel {
    #[new]
    #[pyo3(signature=(n_components=2,kernel="rbf",gamma=1.0,degree=3,coef0=1.0))]
    fn new(
        n_components: usize,
        kernel: &str,
        gamma: f64,
        degree: u32,
        coef0: f64,
    ) -> PyResult<Self> {
        let kernel = match kernel {
            "rbf" => Kernel::Rbf { gamma },
            "poly" => Kernel::Polynomial {
                gamma,
                degree,
                coef0,
            },
            "cosine" => Kernel::Cosine,
            _ => return Err(value_error("kernel must be rbf, poly, or cosine")),
        };
        Ok(Self {
            params: KernelPca::new().n_components(n_components).kernel(kernel),
            model: None,
        })
    }
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let owned = data.as_array().to_owned();
        let params = &self.params;
        let model = py
            .detach(|| params.fit(owned.view()))
            .map_err(value_error)?;
        let y = model.embedding().to_owned();
        self.model = Some(model);
        Ok(y.into_pyarray(py))
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = data.as_array().to_owned();
        let y = py
            .detach(|| model.transform(owned.view()))
            .map_err(value_error)?;
        Ok(y.into_pyarray(py))
    }
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.eigenvalues().to_owned().into_pyarray(py))
    }
}

#[pyclass(name = "_IsomapModel")]
struct PyIsomapModel {
    params: Isomap,
    model: Option<IsomapModel>,
}
impl PyIsomapModel {
    fn fitted(&self) -> PyResult<&IsomapModel> {
        self.model
            .as_ref()
            .ok_or_else(|| value_error(crate::NOT_FITTED))
    }
}
#[pymethods]
impl PyIsomapModel {
    #[new]
    #[pyo3(signature=(n_components=2,n_neighbors=5))]
    fn new(n_components: usize, n_neighbors: usize) -> Self {
        Self {
            params: Isomap::new()
                .n_components(n_components)
                .n_neighbors(n_neighbors),
            model: None,
        }
    }
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let owned = data.as_array().to_owned();
        let params = &self.params;
        let model = py
            .detach(|| params.fit(owned.view()))
            .map_err(value_error)?;
        let y = model.embedding().to_owned();
        self.model = Some(model);
        Ok(y.into_pyarray(py))
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = self.fitted()?;
        let owned = data.as_array().to_owned();
        let y = py
            .detach(|| model.transform(owned.view()))
            .map_err(value_error)?;
        Ok(y.into_pyarray(py))
    }
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.eigenvalues().to_owned().into_pyarray(py))
    }
    fn geodesic_distances<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.model
            .as_ref()
            .map(|m| m.geodesic_distances().to_owned().into_pyarray(py))
    }
}

#[pyfunction]
#[pyo3(signature=(data,n_components=2,n_neighbors=5,precomputed=false))]
fn _spectral_fit_transform<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    n_components: usize,
    n_neighbors: usize,
    precomputed: bool,
) -> PyResult<SpectralTuple<'py>> {
    let owned = data.as_array().to_owned();
    let model = py
        .detach(|| {
            let params = raso::projection::manifold::SpectralEmbedding::new()
                .n_components(n_components)
                .n_neighbors(n_neighbors);
            if precomputed {
                params.fit_affinity(owned.view())
            } else {
                params.fit(owned.view())
            }
        })
        .map_err(value_error)?;
    Ok((
        model.embedding().to_owned().into_pyarray(py),
        model.eigenvalues().to_owned().into_pyarray(py),
        model.affinity().to_owned().into_pyarray(py),
        model.normalized_laplacian().to_owned().into_pyarray(py),
    ))
}
/// Embedding, eigenvalues, affinity and normalized Laplacian.
type SpectralTuple<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
);
#[pyfunction]
#[pyo3(signature=(data,n_components=2,n_neighbors=10,n_iter=450,learning_rate=1.0,mn_ratio=0.5,fp_ratio=2.0,random_state=0,apply_pca=true,init="pca",num_iters=None))]
#[allow(clippy::too_many_arguments)]
fn _pacmap_fit_transform<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    n_components: usize,
    n_neighbors: usize,
    n_iter: usize,
    learning_rate: f64,
    mn_ratio: f64,
    fp_ratio: f64,
    random_state: u64,
    apply_pca: bool,
    init: &str,
    num_iters: Option<[usize; 3]>,
) -> PyResult<PacmapTuple<'py>> {
    let init = match init {
        "pca" => raso::projection::pacmap::PacmapInit::Pca,
        "random" => raso::projection::pacmap::PacmapInit::Random,
        _ => return Err(value_error("init must be 'pca' or 'random'")),
    };
    // Explicit phase lengths are passed through; otherwise n_iter is split
    // 100:100:250 with at least one iteration per phase.
    let phases = match num_iters {
        Some(phases) => phases,
        None => {
            if n_iter < 3 {
                return Err(value_error("PaCMAP needs at least three iterations"));
            }
            let first = (n_iter / 9 * 2 + (n_iter % 9) * 2 / 9).max(1);
            [first, first, n_iter - 2 * first]
        }
    };
    let owned = data.as_array().to_owned();
    let model = py
        .detach(|| {
            raso::projection::pacmap::Pacmap::new()
                .n_components(n_components)
                .n_neighbors(n_neighbors)
                .num_iters(phases)
                .learning_rate(learning_rate)
                .mn_ratio(mn_ratio)
                .fp_ratio(fp_ratio)
                .random_state(random_state)
                .apply_pca(apply_pca)
                .init(init)
                .fit(owned.view())
        })
        .map_err(value_error)?;
    let pairs = model.pairs();
    let to_array = |list: &[[usize; 2]]| {
        Array2::from_shape_fn((list.len(), 2), |(i, j)| list[i][j]).into_pyarray(py)
    };
    let neighbors = to_array(&pairs.neighbors);
    let mid_near = to_array(&pairs.mid_near);
    let further = to_array(&pairs.further);
    Ok((
        model.into_embedding().into_pyarray(py),
        neighbors,
        mid_near,
        further,
    ))
}
/// Embedding, then the neighbour, mid-near and further pairs as `(m, 2)` index arrays.
type PacmapTuple<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<usize>>,
    Bound<'py, PyArray2<usize>>,
    Bound<'py, PyArray2<usize>>,
);
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySvdModel>()?;
    m.add_class::<PyKernelModel>()?;
    m.add_class::<PyIsomapModel>()?;
    m.add_function(wrap_pyfunction!(_spectral_fit_transform, m)?)?;
    m.add_function(wrap_pyfunction!(_pacmap_fit_transform, m)?)?;
    Ok(())
}
