use std::ops::Range;

use hep_rjr::isr::jets_leps_isr::{EventInputRef, JetsLepsIsrSolver, DEFAULT_MAX_TRIALS};
use hep_rjr::isr::leps_isr::LepsIsrSolver;
use hep_rjr::RjrError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::convert::{
    check_same_len, extract_bool_1d, extract_offsets, rjr_err_to_py, rjr_value_err, transverse_met,
    validate_offsets_bound, FloatInput, FourVectorColumns,
};
use crate::outputs::{IsrColumns, JetsLepsIsrColumns, LepsIsrColumns};

/// Parses `on_error`: `true` marks failing events invalid instead of raising.
pub fn parse_on_error(on_error: &str) -> PyResult<bool> {
    match on_error {
        "raise" => Ok(false),
        "invalid" => Ok(true),
        other => Err(rjr_value_err(format!(
            "on_error must be 'raise' or 'invalid', got {other:?}"
        ))),
    }
}

/// Struct-of-arrays output of a batch, filled event by event.
pub trait EventColumns: Send {
    /// Values of one solved event.
    type Row: Default;

    fn push(&mut self, row: &Self::Row);
    /// Appends the row of an event without a solution (`valid = False`).
    fn push_invalid(&mut self);
    /// Appends the rows of the events that follow.
    fn append(&mut self, later: Self);
}

/// Parallel chunking parameters for [`run_batch`].
#[derive(Clone, Copy)]
pub struct BatchSchedule {
    /// Minimum number of events required before dispatching work to Rayon.
    pub min_parallel_events: usize,
    /// Minimum number of events processed per Rayon task.
    pub min_run_len: usize,
    /// Maximum number of events processed per Rayon task.
    pub max_run_len: usize,
}

impl BatchSchedule {
    /// Schedule for the fast ISR columnar solvers (many output columns per run).
    pub const ISR: Self = Self {
        min_parallel_events: 24,
        min_run_len: 10,
        max_run_len: 128,
    };

    /// Schedule for general `LabTree.analyze_batch` calls (potentially heavy per-event solves).
    pub const ENGINE: Self = Self {
        min_parallel_events: 2,
        min_run_len: 1,
        max_run_len: 16,
    };
}

/// Solves events `0..n_events`, using Rayon threads when `parallel` is `true` and
/// `n_events >= schedule.min_parallel_events`.
///
/// `solve(worker, event, row)` fills `row` and returns `true`, or returns `false` for an event
/// without a solution. Failing events become invalid rows when `lenient` is `true`; otherwise
/// the error of the lowest-index failing event is returned, independent of thread scheduling.
pub fn run_batch<W, C: EventColumns>(
    n_events: usize,
    parallel: bool,
    lenient: bool,
    schedule: BatchSchedule,
    new_worker: impl Fn() -> W + Sync,
    new_columns: impl Fn(usize) -> C + Sync,
    solve: impl Fn(&mut W, usize, &mut C::Row) -> Result<bool, RjrError> + Sync,
) -> Result<C, RjrError> {
    let new_state = || (new_worker(), C::Row::default());
    let solve_run = |(worker, row): &mut (W, C::Row), events: Range<usize>| {
        let mut columns = new_columns(events.len());
        for event in events {
            match solve(worker, event, row) {
                Ok(true) => columns.push(row),
                Err(error) if !lenient => return Err(error.in_event(event)),
                Ok(false) | Err(_) => columns.push_invalid(),
            }
        }
        Ok(columns)
    };
    if !parallel || n_events < schedule.min_parallel_events {
        return solve_run(&mut new_state(), 0..n_events);
    }

    // Solve contiguous runs of events in parallel and concatenate them in event order.
    // Each run stops at its first error, so the first failing run holds the lowest-index failure.
    let run_len = (n_events / (2 * rayon::current_num_threads()))
        .clamp(schedule.min_run_len, schedule.max_run_len);
    let runs: Vec<Result<C, RjrError>> = (0..n_events.div_ceil(run_len))
        .into_par_iter()
        .map_init(new_state, |state, run| {
            let first = run * run_len;
            solve_run(state, first..(first + run_len).min(n_events))
        })
        .collect();
    let mut columns = new_columns(n_events);
    for run in runs {
        columns.append(run?);
    }
    Ok(columns)
}

/// The parts of a batch that differ between the two ISR trees.
trait IsrSolver: Send {
    type Columns: IsrColumns;
    /// Events with fewer leptons are invalid.
    const MIN_LEPTONS: usize;

    fn with_max_trials(max_trials: u128) -> Self;

    /// Solves one event into `out`, or returns `false` if it has no solution.
    fn solve_into(
        &mut self,
        event: EventInputRef<'_>,
        out: &mut <Self::Columns as EventColumns>::Row,
    ) -> Result<bool, RjrError>;
}

impl IsrSolver for JetsLepsIsrSolver {
    type Columns = JetsLepsIsrColumns;
    const MIN_LEPTONS: usize = 0;

    fn with_max_trials(max_trials: u128) -> Self {
        Self::with_max_trials(max_trials)
    }

    fn solve_into(
        &mut self,
        event: EventInputRef<'_>,
        out: &mut <Self::Columns as EventColumns>::Row,
    ) -> Result<bool, RjrError> {
        self.solve_ref_into_opt(event, out)
    }
}

impl IsrSolver for LepsIsrSolver {
    type Columns = LepsIsrColumns;
    const MIN_LEPTONS: usize = 2;

    fn with_max_trials(max_trials: u128) -> Self {
        Self::with_max_trials(max_trials)
    }

    fn solve_into(
        &mut self,
        event: EventInputRef<'_>,
        out: &mut <Self::Columns as EventColumns>::Row,
    ) -> Result<bool, RjrError> {
        self.solve_ref_into(event, out)?;
        Ok(true)
    }
}

/// Python arguments shared by the two batch functions.
struct BatchArgs<'a, 'py> {
    /// Offsets followed by the four component columns.
    jets: [&'a Bound<'py, PyAny>; 5],
    leptons: [&'a Bound<'py, PyAny>; 5],
    met: [&'a Bound<'py, PyAny>; 2],
    jet_is_btag: Option<&'a Bound<'py, PyAny>>,
    parallel: bool,
    mask: Option<&'a Bound<'py, PyAny>>,
    cartesian: bool,
    cartesian_met: bool,
    on_error: &'a str,
    max_trials: Option<u128>,
}

const JET_COLUMNS: [&str; 4] = ["jet_pt", "jet_eta", "jet_phi", "jet_m"];
const LEP_COLUMNS: [&str; 4] = ["lep_pt", "lep_eta", "lep_phi", "lep_m"];

/// Checks that all component columns are as long as the first.
fn check_columns(columns: &FourVectorColumns, ctx: &str, names: [&str; 4]) -> PyResult<()> {
    let [first, rest @ ..] = columns.lengths();
    for (len, name) in rest.into_iter().zip(&names[1..]) {
        check_same_len(first, len, ctx, names[0], name)?;
    }
    Ok(())
}

fn solve_isr_batch<'py, S: IsrSolver>(
    py: Python<'py>,
    ctx: &str,
    args: BatchArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let lenient = parse_on_error(args.on_error)?;
    let max_trials = args.max_trials.unwrap_or(DEFAULT_MAX_TRIALS);

    let [offsets, pt, eta, phi, m] = args.jets;
    let jet_offsets = extract_offsets(offsets, "jet_offsets")?;
    let jets = FourVectorColumns::extract([pt, eta, phi, m], JET_COLUMNS)?;
    let [offsets, pt, eta, phi, m] = args.leptons;
    let lep_offsets = extract_offsets(offsets, "lep_offsets")?;
    let leptons = FourVectorColumns::extract([pt, eta, phi, m], LEP_COLUMNS)?;
    let met_pt = FloatInput::extract(args.met[0], "met_pt")?;
    let met_phi = FloatInput::extract(args.met[1], "met_phi")?;
    let jet_is_btag = args
        .jet_is_btag
        .map(|flags| extract_bool_1d(flags, "jet_is_btag"))
        .transpose()?;
    let mask = args
        .mask
        .map(|mask| extract_bool_1d(mask, "mask"))
        .transpose()?;

    let [n_jets, ..] = jets.lengths();
    let [n_leptons, ..] = leptons.lengths();
    check_columns(&jets, ctx, JET_COLUMNS)?;
    if let Some(flags) = &jet_is_btag {
        check_same_len(n_jets, flags.len(), ctx, "jet_pt", "jet_is_btag")?;
    }
    check_columns(&leptons, ctx, LEP_COLUMNS)?;

    let n_events = jet_offsets.len() - 1;
    let check_events = |len, name| check_same_len(n_events, len, ctx, "jet_offsets", name);
    check_events(lep_offsets.len() - 1, "lep_offsets")?;
    check_events(met_pt.len(), "met_pt")?;
    check_events(met_phi.len(), "met_phi")?;
    if let Some(mask) = &mask {
        check_events(mask.len(), "mask")?;
    }

    let jet_offsets = jet_offsets.as_slice();
    let lep_offsets = lep_offsets.as_slice();
    validate_offsets_bound(jet_offsets, n_jets, ctx)?;
    validate_offsets_bound(lep_offsets, n_leptons, ctx)?;

    let jets = jets.as_slices(args.cartesian);
    let leptons = leptons.as_slices(args.cartesian);
    let met_pt = met_pt.as_float_slice();
    let met_phi = met_phi.as_float_slice();
    let jet_is_btag = jet_is_btag.as_ref().map(|flags| flags.as_slice());
    let mask = mask.as_ref().map(|mask| mask.as_slice());

    let new_worker = || (S::with_max_trials(max_trials), Vec::new(), Vec::new());
    let solve =
        |(solver, jet_buf, lep_buf): &mut (S, Vec<_>, Vec<_>), event: usize, out: &mut _| {
            let jet_range = jet_offsets[event]..jet_offsets[event + 1];
            let lep_range = lep_offsets[event]..lep_offsets[event + 1];
            let selected = mask.is_none_or(|mask| mask[event]);
            if !selected || jet_range.is_empty() || lep_range.len() < S::MIN_LEPTONS {
                return Ok(false);
            }

            jet_buf.clear();
            jet_buf.extend(jet_range.clone().map(|i| jets.get(i)));
            lep_buf.clear();
            lep_buf.extend(lep_range.map(|i| leptons.get(i)));
            let btags = jet_is_btag.map_or(&[][..], |flags| &flags[jet_range]);
            let met = transverse_met(met_pt.get(event), met_phi.get(event), args.cartesian_met);
            solver.solve_into(EventInputRef::with_btags(jet_buf, btags, lep_buf, met), out)
        };
    let columns = py
        .detach(|| {
            let new_columns = S::Columns::with_capacity;
            run_batch(
                n_events,
                args.parallel,
                lenient,
                BatchSchedule::ISR,
                new_worker,
                new_columns,
                solve,
            )
        })
        .map_err(rjr_err_to_py)?;
    columns.into_py_dict(py)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    jet_offsets,
    jet_pt,
    jet_eta,
    jet_phi,
    jet_m,
    lep_offsets,
    lep_pt,
    lep_eta,
    lep_phi,
    lep_m,
    met_pt,
    met_phi,
    jet_is_btag = None,
    parallel = true,
    *,
    mask = None,
    cartesian = false,
    cartesian_met = false,
    on_error = "raise",
    max_trials = None
))]
pub fn jets_leps_isr_batch<'py>(
    py: Python<'py>,
    jet_offsets: &Bound<'py, PyAny>,
    jet_pt: &Bound<'py, PyAny>,
    jet_eta: &Bound<'py, PyAny>,
    jet_phi: &Bound<'py, PyAny>,
    jet_m: &Bound<'py, PyAny>,
    lep_offsets: &Bound<'py, PyAny>,
    lep_pt: &Bound<'py, PyAny>,
    lep_eta: &Bound<'py, PyAny>,
    lep_phi: &Bound<'py, PyAny>,
    lep_m: &Bound<'py, PyAny>,
    met_pt: &Bound<'py, PyAny>,
    met_phi: &Bound<'py, PyAny>,
    jet_is_btag: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    mask: Option<&Bound<'py, PyAny>>,
    cartesian: bool,
    cartesian_met: bool,
    on_error: &str,
    max_trials: Option<u128>,
) -> PyResult<Bound<'py, PyDict>> {
    let args = BatchArgs {
        jets: [jet_offsets, jet_pt, jet_eta, jet_phi, jet_m],
        leptons: [lep_offsets, lep_pt, lep_eta, lep_phi, lep_m],
        met: [met_pt, met_phi],
        jet_is_btag,
        parallel,
        mask,
        cartesian,
        cartesian_met,
        on_error,
        max_trials,
    };
    solve_isr_batch::<JetsLepsIsrSolver>(py, "jets_leps_isr_batch", args)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    jet_offsets,
    jet_pt,
    jet_eta,
    jet_phi,
    jet_m,
    lep_offsets,
    lep_pt,
    lep_eta,
    lep_phi,
    lep_m,
    met_pt,
    met_phi,
    parallel = true,
    *,
    mask = None,
    cartesian = false,
    cartesian_met = false,
    on_error = "raise",
    max_trials = None
))]
pub fn leps_isr_batch<'py>(
    py: Python<'py>,
    jet_offsets: &Bound<'py, PyAny>,
    jet_pt: &Bound<'py, PyAny>,
    jet_eta: &Bound<'py, PyAny>,
    jet_phi: &Bound<'py, PyAny>,
    jet_m: &Bound<'py, PyAny>,
    lep_offsets: &Bound<'py, PyAny>,
    lep_pt: &Bound<'py, PyAny>,
    lep_eta: &Bound<'py, PyAny>,
    lep_phi: &Bound<'py, PyAny>,
    lep_m: &Bound<'py, PyAny>,
    met_pt: &Bound<'py, PyAny>,
    met_phi: &Bound<'py, PyAny>,
    parallel: bool,
    mask: Option<&Bound<'py, PyAny>>,
    cartesian: bool,
    cartesian_met: bool,
    on_error: &str,
    max_trials: Option<u128>,
) -> PyResult<Bound<'py, PyDict>> {
    let args = BatchArgs {
        jets: [jet_offsets, jet_pt, jet_eta, jet_phi, jet_m],
        leptons: [lep_offsets, lep_pt, lep_eta, lep_phi, lep_m],
        met: [met_pt, met_phi],
        jet_is_btag: None,
        parallel,
        mask,
        cartesian,
        cartesian_met,
        on_error,
        max_trials,
    };
    solve_isr_batch::<LepsIsrSolver>(py, "leps_isr_batch", args)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(jets_leps_isr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(leps_isr_batch, m)?)?;
    Ok(())
}
