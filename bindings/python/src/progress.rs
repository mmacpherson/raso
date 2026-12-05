//! Progress callbacks and cooperative Ctrl-C for every fit.
//!
//! Every fit runs detached from the interpreter through [`observed`], which
//! passes an observer to the crate's `fit_with`. At a checkpoint the observer
//! attaches, polls for signals (at most every [`POLL`] without a callback, at
//! every call with one) and calls the user's callback with a [`PyProgress`].
//! A stop request, a callback exception or a signal exception breaks the fit;
//! an exception is stored and re-raised as itself before any returned model
//! is used, and a stop that leaves no model becomes `raso.Interrupted`.

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyString;
use raso::{Phase, Progress, Total};
use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pyo3::create_exception!(
    raso,
    Interrupted,
    PyRuntimeError,
    "A progress callback returned \"stop\" before the fit had a usable model."
);

/// The signal-polling throttle: a minimum interval between polls, not a
/// latency bound (nothing polls while Rust is between checkpoints).
const POLL: Duration = Duration::from_millis(100);

/// One progress event, as the callback sees it.
#[pyclass(frozen, eq, name = "Progress", module = "raso")]
#[derive(Clone, Debug, PartialEq)]
pub struct PyProgress {
    /// The segment: 0, 1, 2, ... one per phase entry.
    #[pyo3(get)]
    segment: u64,
    /// The phase's name, such as "optimization".
    #[pyo3(get)]
    phase: &'static str,
    /// Units completed in this segment; 0 on entry.
    #[pyo3(get)]
    step: usize,
    /// The segment's extent, or None when unknown.
    #[pyo3(get)]
    total: Option<usize>,
    /// "exact", "at_most" or "unknown".
    #[pyo3(get)]
    total_kind: &'static str,
    /// (index, of) for a restarted fit, index from 0.
    #[pyo3(get)]
    restart: Option<(usize, usize)>,
    /// The loop's own objective value, where it has one.
    #[pyo3(get)]
    objective: Option<f64>,
}

impl From<&Progress> for PyProgress {
    fn from(p: &Progress) -> Self {
        let (total, total_kind) = match p.total {
            Total::Exact(n) => (Some(n), "exact"),
            Total::AtMost(n) => (Some(n), "at_most"),
            _ => (None, "unknown"),
        };
        Self {
            segment: p.segment,
            phase: phase_name(p.phase),
            step: p.step,
            total,
            total_kind,
            restart: p.restart.map(|r| (r.index, r.of)),
            objective: p.objective,
        }
    }
}

/// The phase's shared name; a phase this binding does not know yet keeps
/// the crate's own name.
fn phase_name(phase: Phase) -> &'static str {
    phase.name()
}

#[pymethods]
impl PyProgress {
    fn __repr__(&self) -> String {
        let total = self
            .total
            .map_or_else(|| "None".to_owned(), |t| t.to_string());
        let restart = self
            .restart
            .map_or_else(|| "None".to_owned(), |(i, of)| format!("({i}, {of})"));
        let objective = self
            .objective
            .map_or_else(|| "None".to_owned(), |o| format!("{o:?}"));
        format!(
            "Progress(segment={}, phase={:?}, step={}, total={total}, total_kind={:?}, \
             restart={restart}, objective={objective})",
            self.segment, self.phase, self.step, self.total_kind
        )
    }
}

/// The observer passed to `fit_with`: the callback (if any), the signal-poll
/// clock and the first exception raised.
struct Observer {
    callback: Option<Py<PyAny>>,
    next_poll: Instant,
    error: Option<PyErr>,
}

impl Observer {
    fn new(callback: Option<Py<PyAny>>) -> Self {
        Self {
            callback,
            next_poll: Instant::now() + POLL,
            error: None,
        }
    }

    fn observe(&mut self, progress: &Progress) -> ControlFlow<()> {
        let Some(callback) = &self.callback else {
            let now = Instant::now();
            if now < self.next_poll {
                return ControlFlow::Continue(());
            }
            self.next_poll = now + POLL;
            return match Python::attach(|py| py.check_signals()) {
                Ok(()) => ControlFlow::Continue(()),
                Err(error) => self.halt(error),
            };
        };
        let outcome = Python::attach(|py| {
            py.check_signals()?;
            let returned = callback.call1(py, (PyProgress::from(progress),))?;
            let stop = stop_requested(returned.bind(py))?;
            // A signal that arrived during the callback stops here, before
            // another unit runs.
            py.check_signals()?;
            Ok(stop)
        });
        self.next_poll = Instant::now() + POLL;
        match outcome {
            Ok(false) => ControlFlow::Continue(()),
            Ok(true) => ControlFlow::Break(()),
            Err(error) => self.halt(error),
        }
    }

    fn halt(&mut self, error: PyErr) -> ControlFlow<()> {
        self.error.get_or_insert(error);
        ControlFlow::Break(())
    }
}

/// The strict return contract: `None` continues, exactly `"stop"` stops, and
/// anything else is a `TypeError`. A returned coroutine is closed first, so
/// it does not warn that it was never awaited.
fn stop_requested(returned: &Bound<'_, PyAny>) -> PyResult<bool> {
    if returned.is_none() {
        return Ok(false);
    }
    let is_stop = returned
        .cast_exact::<PyString>()
        .is_ok_and(|text| text.to_str().is_ok_and(|text| text == "stop"));
    if is_stop {
        return Ok(true);
    }
    let py = returned.py();
    let is_coroutine = py
        .import("inspect")?
        .call_method1("iscoroutine", (returned,))?
        .is_truthy()?;
    if is_coroutine {
        returned.call_method0("close")?;
    }
    // A __repr__ that raises must not replace the promised TypeError: fall
    // back to the type's name.
    let shown = returned.repr().map_or_else(
        |_| {
            returned.get_type().name().map_or_else(
                |_| "an object".to_owned(),
                |name| format!("a {name} object"),
            )
        },
        |text| text.to_string(),
    );
    Err(PyTypeError::new_err(format!(
        "a progress callback must return None or \"stop\", got {shown}"
    )))
}

/// Errors of the crate's fits: whether the error is the stop-before-a-model
/// `Interrupted`.
pub trait FitError: std::fmt::Display {
    fn interrupted(&self) -> bool;
}

macro_rules! fit_error {
    ($($ty:path),* $(,)?) => {$(
        impl FitError for $ty {
            fn interrupted(&self) -> bool {
                matches!(self, <$ty>::Interrupted)
            }
        }
    )*};
}

fit_error!(
    raso::cluster::ClusterError,
    raso::cluster::hdbscan::HdbscanError,
    raso::projection::pca::PcaError,
    raso::projection::pca::PpcaError,
    raso::projection::pca::SvdError,
    raso::projection::pca::KernelPcaError,
    raso::projection::manifold::ManifoldError,
    raso::projection::mds::MdsError,
    raso::projection::tsne::TsneError,
    raso::projection::umap::UmapError,
    raso::projection::pacmap::PacmapError,
);

/// A crate error as a Python exception: `Interrupted`, or `ValueError` as
/// before 2D.
pub fn fit_error(error: impl FitError) -> PyErr {
    if error.interrupted() {
        Interrupted::new_err(error.to_string())
    } else {
        PyValueError::new_err(error.to_string())
    }
}

/// The observer, as the crate's `fit_with` takes it.
pub type Watch<'a> = &'a mut dyn FnMut(&Progress) -> ControlFlow<()>;

/// Run `fit` detached, with an observer for `callback` and Ctrl-C. An
/// exception the observer stored wins over whatever `fit` returned, so a
/// model from a fit that raised is never used.
pub fn observed<T, E>(
    py: Python<'_>,
    callback: Option<Py<PyAny>>,
    fit: impl FnOnce(Watch<'_>) -> Result<T, E> + Send,
) -> PyResult<T>
where
    T: Send,
    E: FitError + Send,
{
    let mut observer = Observer::new(callback);
    let result = py.detach(|| fit(&mut |p: &Progress| observer.observe(p)));
    if let Some(error) = observer.error {
        return Err(error);
    }
    result.map_err(fit_error)
}

/// The estimators fitting now, by address. A set behind a mutex that is
/// never held while Python runs, so a signal handler that fits another
/// estimator cannot deadlock on it, and it is safe without the GIL
/// (free-threaded builds).
static FITTING: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

fn fitting_set() -> std::sync::MutexGuard<'static, BTreeSet<usize>> {
    // A poisoned set only means a panic elsewhere; its data stays valid.
    FITTING.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// An estimator's in-progress flag, held for the length of a fit.
///
/// Creating it registers the estimator, or raises `RuntimeError` if a fit of
/// the same estimator is running. Used as a context manager, its native
/// `__exit__` unregisters it however the `with` block ends; `release()` does
/// the same, and so does the guard's destruction, which runs in native code
/// when the last reference goes (a signal between creation and `__enter__`).
/// A retained traceback cannot keep the estimator registered, because
/// `__exit__` has already released it. Only the guard that registered an
/// estimator can release it.
#[pyclass(frozen, name = "_FitGuard", module = "raso")]
pub struct FitGuard {
    key: usize,
    held: AtomicBool,
}

impl FitGuard {
    fn release_once(&self) {
        if self.held.swap(false, Ordering::AcqRel) {
            fitting_set().remove(&self.key);
        }
    }
}

#[pymethods]
impl FitGuard {
    #[new]
    fn new(estimator: &Bound<'_, PyAny>) -> PyResult<Self> {
        let key = estimator.as_ptr() as usize;
        if !fitting_set().insert(key) {
            let name = estimator
                .get_type()
                .name()
                .map_or_else(|_| "estimator".to_owned(), |name| name.to_string());
            return Err(PyRuntimeError::new_err(format!(
                "this {name} is already fitting; it cannot be refitted until that fit returns"
            )));
        }
        Ok(Self {
            key,
            held: AtomicBool::new(true),
        })
    }

    /// Enter a `with` block: the guard is its own context manager, so the
    /// release is the native `__exit__`, which the `with` statement calls on
    /// every exit, however the block ends.
    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (*_exc))]
    fn __exit__(&self, _exc: &Bound<'_, pyo3::types::PyTuple>) {
        self.release_once();
    }

    /// Unregister the estimator; later calls do nothing.
    fn release(&self) {
        self.release_once();
    }
}

impl Drop for FitGuard {
    fn drop(&mut self) {
        self.release_once();
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProgress>()?;
    m.add("Interrupted", m.py().get_type::<Interrupted>())?;
    m.add_class::<FitGuard>()?;
    Ok(())
}
