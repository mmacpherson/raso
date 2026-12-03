use ndarray::ArrayView2;
use wasm_bindgen::prelude::*;

fn view(data: &[f64], n: usize, d: usize) -> Result<ArrayView2<'_, f64>, JsValue> {
    ArrayView2::from_shape((n, d), data).map_err(|e| JsValue::from_str(&e.to_string()))
}
fn js_error(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
pub fn svd_fit_transform(data: &[f64], n: usize, d: usize, k: usize) -> Result<Vec<f64>, JsValue> {
    let y = raso::projection::pca::TruncatedSvd::new()
        .n_components(k)
        .fit_transform(view(data, n, d)?)
        .map_err(js_error)?;
    Ok(y.iter().copied().collect())
}
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn kernel_pca_fit_transform(
    data: &[f64],
    n: usize,
    d: usize,
    k: usize,
    kernel: &str,
    gamma: f64,
    degree: u32,
    coef0: f64,
) -> Result<Vec<f64>, JsValue> {
    use raso::projection::pca::{Kernel, KernelPca};
    let kernel = match kernel {
        "rbf" => Kernel::Rbf { gamma },
        "poly" => Kernel::Polynomial {
            gamma,
            degree,
            coef0,
        },
        "cosine" => Kernel::Cosine,
        _ => return Err(JsValue::from_str("kernel must be rbf, poly, or cosine")),
    };
    let y = KernelPca::new()
        .n_components(k)
        .kernel(kernel)
        .fit_transform(view(data, n, d)?)
        .map_err(js_error)?;
    Ok(y.iter().copied().collect())
}
#[wasm_bindgen]
pub fn spectral_fit_transform(
    data: &[f64],
    n: usize,
    d: usize,
    k: usize,
    neighbors: usize,
) -> Result<Vec<f64>, JsValue> {
    let y = raso::projection::manifold::SpectralEmbedding::new()
        .n_components(k)
        .n_neighbors(neighbors)
        .fit_transform(view(data, n, d)?)
        .map_err(js_error)?;
    Ok(y.iter().copied().collect())
}
#[wasm_bindgen]
pub fn isomap_fit_transform(
    data: &[f64],
    n: usize,
    d: usize,
    k: usize,
    neighbors: usize,
) -> Result<Vec<f64>, JsValue> {
    let y = raso::projection::manifold::Isomap::new()
        .n_components(k)
        .n_neighbors(neighbors)
        .fit_transform(view(data, n, d)?)
        .map_err(js_error)?;
    Ok(y.iter().copied().collect())
}
#[wasm_bindgen]
pub fn pacmap_fit_transform(
    data: &[f64],
    n: usize,
    d: usize,
    k: usize,
    neighbors: usize,
    iterations: usize,
    seed: u64,
) -> Result<Vec<f64>, JsValue> {
    if iterations < 3 {
        return Err(JsValue::from_str("PaCMAP needs at least three iterations"));
    }
    let first = (iterations / 9 * 2 + (iterations % 9) * 2 / 9).max(1);
    let phases = [first, first, iterations - 2 * first];
    let y = raso::projection::pacmap::Pacmap::new()
        .n_components(k)
        .n_neighbors(neighbors)
        .num_iters(phases)
        .random_state(seed)
        .fit_transform(view(data, n, d)?)
        .map_err(js_error)?;
    Ok(y.iter().copied().collect())
}
