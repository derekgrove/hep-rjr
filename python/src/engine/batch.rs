//! `LabTree.analyze_batch`: observables of many events as NumPy columns.

use hep_rjr::engine::{EventData, FrameId, GroupId, SolvedTree};
use hep_rjr::{RjrError, Vec3};
use numpy::IntoPyArray;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::{PyEventData, PyLabTree};
use crate::batch::{parse_on_error, run_batch, BatchSchedule, EventColumns};
use crate::convert::{
    extract_offsets, is_mapping, iter_mapping_items, rjr_err_to_py, rjr_value_err, transverse_met,
    FloatInput, FloatSlice, FourVectorColumns, FourVectorSlices, Slice1,
};

/// Evaluates one requested column for a solved event.
type Observable = Box<dyn Fn(&SolvedTree) -> Result<f64, RjrError> + Send + Sync>;

/// Looks up observable `kind` of `frame`. Without a `reference` frame, azimuthal angles are
/// measured in the lab; axes are always `z`.
fn observable(
    kind: &str,
    frame: FrameId,
    reference: Option<FrameId>,
    lab: FrameId,
) -> PyResult<Observable> {
    const Z: Vec3 = Vec3::Z_AXIS;
    let f = frame;
    let r = reference.unwrap_or(lab);
    let require = |argument: &str| match reference {
        Some(_) => Ok(()),
        None => Err(rjr_value_err(format!(
            "observable '{kind}' requires (kind, frame, {argument})"
        ))),
    };
    match kind {
        "delta_phi_decay_planes" => require("other")?,
        "energy_in" | "momentum_in" | "transverse_mass" | "transverse_momentum" => {
            require("ref_frame")?;
        }
        _ => {}
    }
    Ok(match kind {
        "mass" => Box::new(move |s| s.mass(f)),
        "pt" => Box::new(move |s| Ok(s.four_vector(f)?.pt())),
        "eta" => Box::new(move |s| Ok(s.four_vector(f)?.eta())),
        "phi" => Box::new(move |s| Ok(s.four_vector(f)?.phi())),
        "p" => Box::new(move |s| Ok(s.four_vector(f)?.p())),
        "e" | "energy" => Box::new(move |s| Ok(s.four_vector(f)?.e)),
        "px" => Box::new(move |s| Ok(s.four_vector(f)?.px)),
        "py" => Box::new(move |s| Ok(s.four_vector(f)?.py)),
        "pz" => Box::new(move |s| Ok(s.four_vector(f)?.pz)),
        "mt" => Box::new(move |s| Ok(s.four_vector(f)?.mt())),
        "rapidity" => Box::new(move |s| Ok(s.four_vector(f)?.rapidity())),
        "beta" => Box::new(move |s| Ok(s.four_vector(f)?.beta())),
        "gamma_in_parent" => Box::new(move |s| s.gamma_in_parent(f)),
        "beta_in_parent" => Box::new(move |s| Ok(s.boost_in_parent(f)?.mag())),
        "cos_decay_angle" => Box::new(move |s| s.cos_decay_angle(f, reference)),
        "delta_phi_decay_angle" => Box::new(move |s| s.delta_phi_decay_angle(f, Z, r)),
        "delta_phi_boost_visible" => Box::new(move |s| s.delta_phi_boost_visible(f, Z, r)),
        "delta_phi_decay_visible" => Box::new(move |s| s.delta_phi_decay_visible(f, Z, r)),
        "delta_phi_visible" => Box::new(move |s| s.delta_phi_visible(f, Z, r)),
        "delta_phi_invisible" => Box::new(move |s| s.delta_phi_invisible(f, Z, r)),
        "delta_phi_decay_planes" => Box::new(move |s| s.delta_phi_decay_planes(f, r, Z)),
        "visible_shape" => Box::new(move |s| s.visible_shape(f)),
        "sum_visible_momentum" => Box::new(move |s| s.sum_visible_momentum(f)),
        "sum_invisible_momentum" => Box::new(move |s| s.sum_invisible_momentum(f)),
        "energy_in" => Box::new(move |s| s.energy_in(f, r)),
        "momentum_in" => Box::new(move |s| s.momentum_in(f, r)),
        "transverse_mass" => Box::new(move |s| s.transverse_mass(f, r, lab, Z)),
        "transverse_momentum" => Box::new(move |s| s.transverse_momentum(f, r, lab, Z)),
        "charge" => Box::new(move |s| Ok(s.charge(f)?.as_f64())),
        other => {
            return Err(rjr_value_err(format!(
                "unknown observable kind {other:?} in analyze_batch"
            )));
        }
    })
}

/// One column per requested observable.
struct ObservableColumns {
    valid: Vec<bool>,
    values: Vec<Vec<f64>>,
}

impl ObservableColumns {
    fn with_capacity(n_observables: usize, n_events: usize) -> Self {
        Self {
            valid: Vec::with_capacity(n_events),
            values: (0..n_observables)
                .map(|_| Vec::with_capacity(n_events))
                .collect(),
        }
    }
}

impl EventColumns for ObservableColumns {
    type Row = Vec<f64>;

    fn push(&mut self, row: &Vec<f64>) {
        self.valid.push(true);
        for (column, &value) in self.values.iter_mut().zip(row) {
            column.push(value);
        }
    }

    fn push_invalid(&mut self) {
        self.valid.push(false);
        for column in &mut self.values {
            column.push(f64::NAN);
        }
    }

    fn append(&mut self, later: Self) {
        self.valid.extend(later.valid);
        for (column, later) in self.values.iter_mut().zip(later.values) {
            column.extend(later);
        }
    }
}

/// Events of a batch, readable without the GIL.
trait EventSource: Sync {
    fn n_events(&self) -> usize;
    /// Returns event `index`, using `buffer` if it has to be assembled.
    fn event<'a>(&'a self, index: usize, buffer: &'a mut EventData) -> &'a EventData;
}

impl EventSource for Vec<EventData> {
    fn n_events(&self) -> usize {
        self.len()
    }

    fn event<'a>(&'a self, index: usize, _buffer: &'a mut EventData) -> &'a EventData {
        &self[index]
    }
}

/// Input columns of a columnar batch, one entry per frame or group.
struct ColumnarEvents<'py> {
    n_events: usize,
    visible: Vec<(FrameId, FourVectorColumns<'py>)>,
    combinatoric: Vec<(GroupId, Slice1<'py, usize>, FourVectorColumns<'py>)>,
    invisible_met: Vec<(GroupId, [FloatInput<'py>; 2])>,
    invisible_four_vector: Vec<(GroupId, FourVectorColumns<'py>)>,
}

/// `Sync` borrow of [`ColumnarEvents`].
struct ColumnarSlices<'a> {
    n_events: usize,
    cartesian: bool,
    visible: Vec<(FrameId, FourVectorSlices<'a>)>,
    combinatoric: Vec<(GroupId, &'a [usize], FourVectorSlices<'a>)>,
    invisible_met: Vec<(GroupId, [FloatSlice<'a>; 2])>,
    invisible_four_vector: Vec<(GroupId, FourVectorSlices<'a>)>,
}

impl EventSource for ColumnarSlices<'_> {
    fn n_events(&self) -> usize {
        self.n_events
    }

    fn event<'a>(&'a self, index: usize, buffer: &'a mut EventData) -> &'a EventData {
        buffer.clear();
        for (frame, vectors) in &self.visible {
            buffer.set_visible(*frame, vectors.get(index));
        }
        for (group, offsets, vectors) in &self.combinatoric {
            for i in offsets[index]..offsets[index + 1] {
                buffer.add_combinatoric(*group, vectors.get(i));
            }
        }
        for (group, [a, b]) in &self.invisible_met {
            let met = transverse_met(a.get(index), b.get(index), self.cartesian);
            buffer.set_invisible_met(*group, met);
        }
        for (group, vectors) in &self.invisible_four_vector {
            buffer.set_invisible_four_vector(*group, vectors.get(index));
        }
        buffer
    }
}

/// A frame or group ID with its four component columns.
type VectorItem<'py> = (
    usize,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

impl<'py> ColumnarEvents<'py> {
    /// Unwraps the containers of a columnar mapping with `hep_rjr._extract_lab_tree_columnar`.
    fn extract(tree: &PyLabTree, events: &Bound<'py, PyAny>, cartesian: bool) -> PyResult<Self> {
        let py = events.py();
        let extract_columns = py
            .import("hep_rjr")?
            .getattr("_extract_lab_tree_columnar")?;
        let (n_events, visible, combinatoric, invisible_met, invisible_four_vector): (
            usize,
            Vec<VectorItem<'py>>,
            Vec<(
                usize,
                Bound<'py, PyAny>,
                Bound<'py, PyAny>,
                Bound<'py, PyAny>,
                Bound<'py, PyAny>,
                Bound<'py, PyAny>,
            )>,
            Vec<(usize, Bound<'py, PyAny>, Bound<'py, PyAny>)>,
            Vec<VectorItem<'py>>,
        ) = extract_columns
            .call1((tree.topology(py)?, events, cartesian))?
            .extract()?;

        let one_per_event = |item: &VectorItem<'py>, names, what: &str| {
            let (id, a, b, c, d) = item;
            let columns = FourVectorColumns::extract([a, b, c, d], names)?;
            if columns.lengths() != [n_events; 4] {
                return Err(rjr_value_err(format!(
                    "{what} length does not match n_events ({n_events})"
                )));
            }
            Ok((*id, columns))
        };
        let mut input = Self {
            n_events,
            visible: Vec::new(),
            combinatoric: Vec::new(),
            invisible_met: Vec::new(),
            invisible_four_vector: Vec::new(),
        };
        for item in &visible {
            let names = ["visible.c0", "visible.c1", "visible.c2", "visible.c3"];
            let what = format!("visible frame {} column", item.0);
            let (id, columns) = one_per_event(item, names, &what)?;
            input.visible.push((FrameId(id), columns));
        }
        for (id, offsets, a, b, c, d) in &combinatoric {
            let offsets = extract_offsets(offsets, "combinatoric.offsets")?;
            let names = [
                "combinatoric.c0",
                "combinatoric.c1",
                "combinatoric.c2",
                "combinatoric.c3",
            ];
            let columns = FourVectorColumns::extract([a, b, c, d], names)?;
            let fail = |what: String| Err(rjr_value_err(format!("combinatoric group {id} {what}")));
            if offsets.len() - 1 != n_events {
                return fail(format!(
                    "event count ({}) does not match n_events ({n_events})",
                    offsets.len() - 1
                ));
            }
            let [n_values, ..] = columns.lengths();
            if columns.lengths() != [n_values; 4] {
                return fail("component lengths mismatch".to_owned());
            }
            let last = offsets.as_slice()[n_events];
            if last > n_values {
                return fail(format!(
                    "final offset ({last}) exceeds values length ({n_values})"
                ));
            }
            input.combinatoric.push((GroupId(*id), offsets, columns));
        }
        for (id, a, b) in &invisible_met {
            let a = FloatInput::extract(a, "invisible_met.c0")?;
            let b = FloatInput::extract(b, "invisible_met.c1")?;
            if a.len() != n_events || b.len() != n_events {
                return Err(rjr_value_err(format!(
                    "invisible group {id} MET length does not match n_events ({n_events})"
                )));
            }
            input.invisible_met.push((GroupId(*id), [a, b]));
        }
        for item in &invisible_four_vector {
            let names = [
                "invisible_fv.c0",
                "invisible_fv.c1",
                "invisible_fv.c2",
                "invisible_fv.c3",
            ];
            let what = format!("invisible group {} 4-vector", item.0);
            let (id, columns) = one_per_event(item, names, &what)?;
            input.invisible_four_vector.push((GroupId(id), columns));
        }
        Ok(input)
    }

    fn as_slices(&self, cartesian: bool) -> ColumnarSlices<'_> {
        ColumnarSlices {
            n_events: self.n_events,
            cartesian,
            visible: self
                .visible
                .iter()
                .map(|(frame, columns)| (*frame, columns.as_slices(cartesian)))
                .collect(),
            combinatoric: self
                .combinatoric
                .iter()
                .map(|(group, offsets, columns)| {
                    (*group, offsets.as_slice(), columns.as_slices(cartesian))
                })
                .collect(),
            invisible_met: self
                .invisible_met
                .iter()
                .map(|(group, [a, b])| (*group, [a.as_float_slice(), b.as_float_slice()]))
                .collect(),
            invisible_four_vector: self
                .invisible_four_vector
                .iter()
                .map(|(group, columns)| (*group, columns.as_slices(cartesian)))
                .collect(),
        }
    }
}

impl PyLabTree {
    /// Parses an observable `(kind, frame[, ref_frame])` and its column name, by default
    /// `{kind}_{frame}[_{ref_frame}]`.
    fn parse_observable(
        &self,
        spec: &Bound<'_, PyAny>,
        column_name: Option<String>,
    ) -> PyResult<(String, Observable)> {
        let parts = spec
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err("observable spec must be a tuple (kind, frame[, ref_frame])")
            })?
            .collect::<PyResult<Vec<_>>>()?;
        let (kind, frame, reference) = match &parts[..] {
            [kind, frame] => (kind, frame, None),
            [kind, frame, reference] => (kind, frame, Some(reference).filter(|r| !r.is_none())),
            _ => {
                return Err(rjr_value_err(format!(
                    "observable spec must have 2 or 3 items (kind, frame[, ref_frame]), got {}",
                    parts.len()
                )));
            }
        };
        let frame_name = |frame| match self.inner.frame(frame) {
            Ok(info) => Ok(info.name().to_owned()),
            Err(e) => Err(rjr_err_to_py(e)),
        };

        let kind = kind
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err("observable kind must be str"))?;
        let frame = self.resolve_frame(frame, "observable frame")?;
        let mut default_name = format!("{kind}_{}", frame_name(frame)?);
        let reference = reference
            .map(|r| self.resolve_frame(r, "observable ref_frame"))
            .transpose()?;
        if let Some(reference) = reference {
            default_name = format!("{default_name}_{}", frame_name(reference)?);
        }
        let observable = observable(&kind, frame, reference, self.inner.lab_frame())?;
        Ok((column_name.unwrap_or(default_name), observable))
    }

    fn parse_observables(
        &self,
        observables: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<(String, Observable)>> {
        if is_mapping(observables) {
            return iter_mapping_items(observables, "observables")?
                .iter()
                .map(|(name, spec)| {
                    let name = name.extract::<String>().map_err(|_| {
                        PyTypeError::new_err("observables mapping keys must be str")
                    })?;
                    self.parse_observable(spec, Some(name))
                })
                .collect();
        }
        observables
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err(
                    "observables must be a sequence of (kind, frame[, ref_frame]) tuples or a dict {col_name: tuple}",
                )
            })?
            .map(|spec| self.parse_observable(&spec?, None))
            .collect()
    }

    /// Resolves a sequence of `EventData` or per-event mappings.
    fn extract_events(
        &self,
        events: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<Vec<EventData>> {
        events
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err(
                    "events must be a sequence of EventData/dicts or a columnar Mapping",
                )
            })?
            .map(|event| {
                let event = event?;
                if let Ok(event) = event.extract::<PyRef<'_, PyEventData>>() {
                    event.resolve_for_tree(&self.inner)
                } else if is_mapping(&event) {
                    self.build_event_from_mapping(&event, cartesian)
                } else {
                    Err(PyTypeError::new_err(
                        "each event in analyze_batch must be an EventData or Mapping",
                    ))
                }
            })
            .collect()
    }

    /// Implements `LabTree.analyze_batch`.
    pub fn evaluate_batch<'py>(
        &self,
        py: Python<'py>,
        events: &Bound<'py, PyAny>,
        observables: &Bound<'py, PyAny>,
        parallel: bool,
        on_error: &str,
        cartesian: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let lenient = parse_on_error(on_error)?;
        let (names, observables): (Vec<_>, Vec<_>) =
            self.parse_observables(observables)?.into_iter().unzip();
        let columns = if is_mapping(events) {
            let columns = ColumnarEvents::extract(self, events, cartesian)?;
            let events = columns.as_slices(cartesian);
            self.solve_batch(py, &events, &observables, parallel, lenient)?
        } else {
            let events = self.extract_events(events, cartesian)?;
            self.solve_batch(py, &events, &observables, parallel, lenient)?
        };

        let result = PyDict::new(py);
        result.set_item("valid", columns.valid.into_pyarray(py))?;
        for (name, values) in names.into_iter().zip(columns.values) {
            result.set_item(name, values.into_pyarray(py))?;
        }
        Ok(result)
    }

    fn solve_batch(
        &self,
        py: Python<'_>,
        events: &impl EventSource,
        observables: &[Observable],
        parallel: bool,
        lenient: bool,
    ) -> PyResult<ObservableColumns> {
        let new_worker = || (self.inner.new_workspace(), EventData::new());
        py.detach(|| {
            run_batch(
                events.n_events(),
                parallel,
                lenient,
                BatchSchedule::ENGINE,
                new_worker,
                |n_events| ObservableColumns::with_capacity(observables.len(), n_events),
                |(workspace, buffer), index, row| {
                    let event = events.event(index, buffer);
                    let solved = self.inner.analyze_with(workspace, event)?;
                    row.clear();
                    for observable in observables {
                        row.push(observable(&solved)?);
                    }
                    Ok(true)
                },
            )
        })
        .map_err(rjr_err_to_py)
    }
}
