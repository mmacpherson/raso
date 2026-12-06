//! WebAssembly bindings for raso, consumed only by the hand-written TypeScript
//! layer in `bindings/wasm/js`. Nothing here is public API: the generated
//! module is private to the package, and its functions and classes may change
//! in any release. See `js/src` for the published surface.
//!
//! Conventions shared by every estimator:
//! - Data arrives as a row-major `&[f64]` with its row and column counts. The
//!   TypeScript layer has already checked them; they are checked again here.
//! - Options arrive as a plain JS object; absent fields keep the Rust
//!   defaults. Unknown keys are rejected by the TypeScript layer only (its
//!   `normalize`, tested in `js/tests`): `serde_wasm_bindgen` reads the
//!   declared fields of a struct and never sees extra keys, so a check here
//!   could not work through serde, and the raw binding has no other caller.
//!   Wrong types and bad enum values for declared fields are rejected here.
//! - Errors are thrown as plain objects `{ code, estimator, message,
//!   details? }`, which the TypeScript layer turns into `RasoError`. Codes come
//!   from the explicit tables in `codes`, not from Rust variant names.
//! - Results are copied out of WASM memory: `Vec<f64>` becomes a
//!   `Float64Array`, and 2-D results are `{ data, rows, cols }` objects.

mod cluster;
mod codes;
#[cfg(feature = "panic-probe")]
mod probe;
mod projection;

use codes::Coded;
use js_sys::{Array, Float64Array, Function, Int32Array, Object, Reflect, Uint32Array};
use ndarray::{Array1, Array2, ArrayView2};
use serde::de::DeserializeOwned;
use std::ops::ControlFlow;
use wasm_bindgen::prelude::*;

/// A thrown error object for the TypeScript layer.
pub(crate) fn error(
    estimator: &str,
    code: &str,
    message: &str,
    details: Option<Object>,
) -> JsValue {
    let object = Object::new();
    set(&object, "code", &JsValue::from_str(code));
    set(&object, "estimator", &JsValue::from_str(estimator));
    set(&object, "message", &JsValue::from_str(message));
    if let Some(details) = details {
        set(&object, "details", &details);
    }
    object.into()
}

fn set(object: &Object, key: &str, value: &JsValue) {
    // Setting a property on a fresh plain object cannot fail.
    let _ = Reflect::set(object, &JsValue::from_str(key), value);
}

/// `{ expected, got }`, for feature-count mismatches.
pub(crate) fn mismatch(expected: usize, got: usize) -> Object {
    let details = Object::new();
    set(&details, "expected", &JsValue::from(expected));
    set(&details, "got", &JsValue::from(got));
    details
}

/// A row-major view of `data`, or an `InvalidShape` error.
pub(crate) fn view<'a>(
    estimator: &str,
    data: &'a [f64],
    rows: usize,
    cols: usize,
) -> Result<ArrayView2<'a, f64>, JsValue> {
    #[cfg(feature = "panic-probe")]
    probe::on_input(data);
    if rows.checked_mul(cols) != Some(data.len()) {
        return Err(error(
            estimator,
            "InvalidShape",
            &format!(
                "data has {} values, expected rows * cols = {rows} * {cols}",
                data.len()
            ),
            None,
        ));
    }
    ArrayView2::from_shape((rows, cols), data)
        .map_err(|e| error(estimator, "InvalidShape", &e.to_string(), None))
}

/// Options deserialised from a plain object; `undefined` and `null` give the
/// defaults.
pub(crate) fn options<T: DeserializeOwned + Default>(
    estimator: &str,
    value: JsValue,
) -> Result<T, JsValue> {
    if value.is_undefined() || value.is_null() {
        return Ok(T::default());
    }
    serde_wasm_bindgen::from_value(value)
        .map_err(|e| error(estimator, "InvalidOption", &e.to_string(), None))
}

/// An `InvalidOption` error naming the option and the accepted values.
pub(crate) fn invalid_option(estimator: &str, name: &str, value: &str, accepted: &str) -> JsValue {
    error(
        estimator,
        "InvalidOption",
        &format!("{name} must be one of {accepted}, got {value:?}"),
        None,
    )
}

/// `{ data: Float64Array, rows, cols }`, copied.
pub(crate) fn matrix(array: &Array2<f64>) -> JsValue {
    let (rows, cols) = array.dim();
    let data: Vec<f64> = array.iter().copied().collect();
    let object = Object::new();
    set(&object, "data", &Float64Array::from(data.as_slice()));
    set(&object, "rows", &JsValue::from(rows));
    set(&object, "cols", &JsValue::from(cols));
    object.into()
}

/// `{ data: Uint32Array, rows, cols }` for index arrays, copied.
pub(crate) fn index_matrix(rows: usize, cols: usize, data: Vec<u32>) -> JsValue {
    let object = Object::new();
    set(&object, "data", &Uint32Array::from(data.as_slice()));
    set(&object, "rows", &JsValue::from(rows));
    set(&object, "cols", &JsValue::from(cols));
    object.into()
}

/// An index as `u32`; wasm32 indices always fit.
pub(crate) fn index(value: usize) -> u32 {
    u32::try_from(value).expect("wasm32 indices fit u32")
}

/// A copy of a vector result.
pub(crate) fn vector(array: &Array1<f64>) -> Vec<f64> {
    array.to_vec()
}

/// A copy of a label vector.
pub(crate) fn labels(values: &[i32]) -> Int32Array {
    Int32Array::from(values)
}

/// `{ type, data, shape }` for GMM covariances.
pub(crate) fn tagged(kind: &str, data: Vec<f64>, shape: &[usize]) -> JsValue {
    let object = Object::new();
    set(&object, "type", &JsValue::from_str(kind));
    set(&object, "data", &Float64Array::from(data.as_slice()));
    let dims = Array::new();
    for &d in shape {
        dims.push(&JsValue::from(d));
    }
    set(&object, "shape", &dims);
    object.into()
}

/// A 2-D matrix option, sent by the TypeScript layer as
/// `{ data: number[], rows, cols }`.
#[derive(serde::Deserialize)]
pub(crate) struct MatrixOption {
    data: Vec<f64>,
    rows: usize,
    cols: usize,
}

impl MatrixOption {
    pub(crate) fn into_array(self, estimator: &str, name: &str) -> Result<Array2<f64>, JsValue> {
        Array2::from_shape_vec((self.rows, self.cols), self.data)
            .map_err(|e| error(estimator, "InvalidOption", &format!("{name}: {e}"), None))
    }
}

/// The observer's view of a crate fit: `fit_with`'s observer argument.
pub(crate) type Watch<'a> = &'a mut dyn FnMut(&raso::Progress) -> ControlFlow<()>;

/// Run a fit: without `progress`, the plain `fit` (no checkpoints, as
/// before 2D); with it, `fit_with` and an observer that calls `progress`.
///
/// `progress` is the TypeScript adapter, not user code. It takes the event
/// object and returns 0 to continue, 1 to stop, or 2 after a failure it has
/// recorded; anything else stops too. The adapter never throws; if it did,
/// the fit stops and the result is an `Unknown` error, so no exception
/// crosses a Rust frame unaccounted for.
pub(crate) fn observed<T, E: Coded>(
    estimator: &str,
    progress: Option<Function>,
    plain: impl FnOnce() -> Result<T, E>,
    watched: impl FnOnce(Watch<'_>) -> Result<T, E>,
) -> Result<T, JsValue> {
    let Some(adapter) = progress else {
        return plain().map_err(|e| e.to_js(estimator));
    };
    let mut escaped = false;
    let result = watched(&mut |p: &raso::Progress| {
        let answer = adapter.call1(&JsValue::NULL, &progress_object(p));
        #[cfg(feature = "panic-probe")]
        probe::at_checkpoint();
        match answer {
            Ok(answer) if answer.as_f64() == Some(0.0) => ControlFlow::Continue(()),
            Ok(_) => ControlFlow::Break(()),
            Err(_) => {
                escaped = true;
                ControlFlow::Break(())
            }
        }
    });
    if escaped {
        return Err(error(
            estimator,
            "Unknown",
            "the progress adapter threw",
            None,
        ));
    }
    result.map_err(|e| e.to_js(estimator))
}

/// The event as the TypeScript `Progress`: all seven keys, `null` for
/// absence.
fn progress_object(p: &raso::Progress) -> JsValue {
    let (total, kind) = match p.total {
        raso::Total::Exact(n) => (Some(n), "exact"),
        raso::Total::AtMost(n) => (Some(n), "at_most"),
        _ => (None, "unknown"),
    };
    let object = Object::new();
    // Segment counts stay far below 2^53, so the f64 is exact.
    #[allow(clippy::cast_precision_loss)]
    set(&object, "segment", &JsValue::from_f64(p.segment as f64));
    set(&object, "phase", &JsValue::from_str(p.phase.name()));
    set(&object, "step", &JsValue::from(p.step));
    set(
        &object,
        "total",
        &total.map_or(JsValue::NULL, JsValue::from),
    );
    set(&object, "totalKind", &JsValue::from_str(kind));
    let restart = p.restart.map_or(JsValue::NULL, |r| {
        let restart = Object::new();
        set(&restart, "index", &JsValue::from(r.index));
        set(&restart, "of", &JsValue::from(r.of));
        restart.into()
    });
    set(&object, "restart", &restart);
    set(
        &object,
        "objective",
        &p.objective.map_or(JsValue::NULL, JsValue::from_f64),
    );
    object.into()
}

/// The crate version, for the TypeScript `version` export.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}
