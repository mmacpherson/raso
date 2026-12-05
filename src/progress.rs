//! Progress reporting and early stop: the values an observer sees, and the
//! crate-internal machinery that delivers them.
//!
//! Every estimator has `fit_with(x, observer)` beside `fit(x)`. The observer
//! is a `FnMut(&Progress) -> ControlFlow<()>`, called on the calling thread at
//! checkpoints between units of work. Returning `ControlFlow::Break(())`
//! asks the fit to stop: before the first usable model the fit returns its
//! error type's `Interrupted` variant; once an iterative main loop has
//! completed a unit, the fit finalizes the candidate from the last completed
//! unit as usual and returns it, with `stopped_early()` true. Finalization
//! may still fail with the estimator's ordinary numerical error; a stop never
//! starts another restart or falls back to another candidate.
//!
//! # The segment contract
//!
//! - Each entry into a phase opens a new segment, numbered 0, 1, 2, ... in
//!   order, even when the phase repeats (a restart, a second eigensolver).
//! - A segment's first event has `step == 0` and comes before its first unit
//!   of work; each completed unit then raises `step` by exactly one.
//! - `total` is fixed for the life of a segment. A segment with no work sends
//!   its entry event only.
//! - There is no "finished" event: the fit returning is the end. An `AtMost`
//!   segment may end below its ceiling, and a fit may send no events at all
//!   (HDBSCAN with fewer rows than `min_cluster_size`, MDS given all-zero
//!   distances).
//!
//! Which phases an estimator reports, their order, and the size of a unit may
//! change in a minor release. Draw progress from a segment's own `step` and
//! `total`, and treat an unknown phase like any other.
//!
//! A `ControlFlow::Continue` observer changes nothing: the result is
//! bit-identical to `fit`.

use std::fmt;
use std::ops::ControlFlow;

/// One progress event, passed by reference to a fit's observer.
///
/// Each entry into a phase opens a segment, numbered 0, 1, 2, ... in order,
/// with a `step == 0` event before its first unit of work; each completed
/// unit then raises `step` by one, and `total` is fixed for the segment. A
/// segment with no work sends its entry event only.
///
/// There is no "finished" event: the return of `fit_with` is completion. An
/// [`Total::AtMost`] segment may end below its ceiling (UMAP's block
/// eigensolver can converge with only its entry event), and a fit may send
/// no events at all, for example HDBSCAN with fewer rows than
/// `min_cluster_size`, or MDS given all-zero distances. Which phases an estimator
/// reports, and how fine its units are, may change in a minor release.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Progress {
    /// The segment this event belongs to: 0, 1, 2, ... one per phase entry.
    pub segment: u64,
    /// What the fit is doing.
    pub phase: Phase,
    /// Units of work completed in this segment; 0 on entry.
    pub step: usize,
    /// The segment's extent, fixed for the life of the segment.
    pub total: Total,
    /// Which run of a restarted fit (k-means, Gaussian mixtures), if any.
    pub restart: Option<Restart>,
    /// A value the loop already computes, where one exists; see each
    /// estimator's documentation for its meaning.
    pub objective: Option<f64>,
}

/// What a fit is doing during a segment.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Nearest neighbours, pairwise distances or a Gram matrix.
    Neighbors,
    /// Affinities, a fuzzy graph, a curve fit, or PaCMAP's pairs.
    Affinities,
    /// A start layout, centroid seeding, or a restart's initialisation.
    Initialization,
    /// The main iterative loop: epochs, gradient, Lloyd or EM iterations.
    Optimization,
    /// An eigensolver sweep or restart.
    Eigensolver,
    /// Isomap's shortest paths.
    ShortestPaths,
    /// A spanning tree, cluster tree or merge sequence.
    Tree,
    /// DBSCAN's neighbourhood expansion.
    Expansion,
}

impl Phase {
    /// The phase's stable snake_case name, the same string Python and
    /// JavaScript report: `"neighbors"`, ..., `"shortest_paths"`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Neighbors => "neighbors",
            Self::Affinities => "affinities",
            Self::Initialization => "initialization",
            Self::Optimization => "optimization",
            Self::Eigensolver => "eigensolver",
            Self::ShortestPaths => "shortest_paths",
            Self::Tree => "tree",
            Self::Expansion => "expansion",
        }
    }
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// How many units a segment has.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Total {
    /// The segment's work budget; reached unless the fit is stopped.
    Exact(usize),
    /// A ceiling, such as `max_iter`; convergence usually ends it earlier.
    AtMost(usize),
    /// Not known in advance.
    Unknown,
}

/// Which run of a restarted fit an event belongs to.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Restart {
    /// The run, from 0.
    pub index: usize,
    /// The number of runs the fit makes (1 when explicit starts are given).
    pub of: usize,
}

/// A stop request, carried out of helpers that can be stopped. It is not an
/// error: recovery code (fallbacks, restart loops) must let it through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Halt;

/// An internal failure or a stop, so that code which recovers from failures
/// cannot swallow a stop. Recovery code matches only `Failed`.
#[derive(Debug)]
pub(crate) enum Inner<E> {
    /// The computation failed with an estimator error.
    Failed(E),
    /// The observer asked to stop.
    Halt,
}

impl<E> From<E> for Inner<E> {
    fn from(error: E) -> Self {
        Self::Failed(error)
    }
}

/// Error types with an `Interrupted` variant.
pub(crate) trait Interruptible {
    fn interrupted() -> Self;
}

/// The public result of an observed computation: a stop that reached the top
/// becomes the estimator's `Interrupted` error.
pub(crate) fn settle<T, E: Interruptible>(result: Result<T, Inner<E>>) -> Result<T, E> {
    result.map_err(|e| match e {
        Inner::Failed(e) => e,
        Inner::Halt => E::interrupted(),
    })
}

/// A checkpoint's stop, as an `Inner` stop.
pub(crate) fn halting<T, E>(result: Result<T, Halt>) -> Result<T, Inner<E>> {
    result.map_err(|Halt| Inner::Halt)
}

/// Whoever receives progress: the user's closure, or nobody.
pub(crate) trait Observe {
    /// Whether anybody listens. `false` lets the compiler remove every
    /// checkpoint and keeps today's unblocked parallel loops.
    const ACTIVE: bool;
    fn observe(&mut self, progress: &Progress) -> ControlFlow<()>;
}

/// No observer: what `fit` uses.
#[derive(Debug)]
pub(crate) struct Silent;

impl Observe for Silent {
    const ACTIVE: bool = false;
    #[inline]
    fn observe(&mut self, _: &Progress) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
}

/// A user's observer: what `fit_with` uses, even for an always-`Continue`
/// closure.
pub(crate) struct Watch<F>(pub(crate) F);

impl<F> fmt::Debug for Watch<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Watch")
    }
}

impl<F: FnMut(&Progress) -> ControlFlow<()>> Observe for Watch<F> {
    const ACTIVE: bool = true;
    #[inline]
    fn observe(&mut self, progress: &Progress) -> ControlFlow<()> {
        (self.0)(progress)
    }
}

/// Delivers segments and steps to an observer and latches a stop: after the
/// first `Break`, the observer is never called again and every checkpoint
/// returns `Err(Halt)`.
#[derive(Debug)]
pub(crate) struct Checkpoints<O> {
    observer: O,
    halted: bool,
    next_segment: u64,
    current: Option<Progress>,
    restart: Option<Restart>,
}

impl<O: Observe> Checkpoints<O> {
    pub(crate) fn new(observer: O) -> Self {
        Self {
            observer,
            halted: false,
            next_segment: 0,
            current: None,
            restart: None,
        }
    }

    /// Set (or clear) the run that later segments belong to.
    pub(crate) fn set_restart(&mut self, restart: Option<Restart>) {
        if O::ACTIVE {
            self.restart = restart;
        }
    }

    /// Open a segment and send its entry event (`step == 0`).
    #[inline]
    pub(crate) fn enter(&mut self, phase: Phase, total: Total) -> Result<(), Halt> {
        if !O::ACTIVE {
            return Ok(());
        }
        if self.halted {
            return Err(Halt);
        }
        let progress = Progress {
            segment: self.next_segment,
            phase,
            step: 0,
            total,
            restart: self.restart,
            objective: None,
        };
        self.next_segment += 1;
        self.current = Some(progress);
        self.send(progress)
    }

    /// Record one completed unit of the current segment.
    #[inline]
    pub(crate) fn step(&mut self) -> Result<(), Halt> {
        self.step_with(None)
    }

    /// Record one completed unit, with the loop's own objective value.
    #[inline]
    pub(crate) fn step_with(&mut self, objective: Option<f64>) -> Result<(), Halt> {
        if !O::ACTIVE {
            return Ok(());
        }
        if self.halted {
            return Err(Halt);
        }
        let current = self
            .current
            .as_mut()
            .expect("a step follows the entry into its segment");
        current.step += 1;
        current.objective = objective;
        let progress = *current;
        self.send(progress)
    }

    fn send(&mut self, progress: Progress) -> Result<(), Halt> {
        match self.observer.observe(&progress) {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(()) => {
                self.halted = true;
                Err(Halt)
            }
        }
    }
}

/// Rows handled between two checkpoints in the observed path's parallel row
/// phases. A constant, so the event sequence does not depend on the thread
/// count. The smallest block measured whose median overhead is within 3% of
/// the unobserved path at n = 10,000 for every row kernel (the 2D design
/// note's rule); cheap two-dimensional pairwise distances set it, at +2-3%
/// against +4% at 2048.
pub(crate) const ROW_BLOCK: usize = 4096;

/// Run `per_block(range)` over `0..n` in blocks of [`ROW_BLOCK`] rows,
/// reporting one unit per block, inside a segment the caller has opened with
/// `Total::Exact(row_blocks(n))`. Without an observer, it is one call over the
/// whole range, as before.
#[inline(always)]
pub(crate) fn in_row_blocks<O: Observe>(
    checkpoints: &mut Checkpoints<O>,
    n: usize,
    mut per_block: impl FnMut(std::ops::Range<usize>),
) -> Result<(), Halt> {
    if !O::ACTIVE {
        per_block(0..n);
        return Ok(());
    }
    let mut start = 0;
    while start < n {
        let end = (start + ROW_BLOCK).min(n);
        per_block(start..end);
        checkpoints.step()?;
        start = end;
    }
    Ok(())
}

/// The number of [`ROW_BLOCK`] blocks covering `n` rows.
pub(crate) fn row_blocks(n: usize) -> usize {
    n.div_ceil(ROW_BLOCK)
}

#[cfg(test)]
mod tests;
