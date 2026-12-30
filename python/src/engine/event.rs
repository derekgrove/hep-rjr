//! `CombinatoricObject` and `EventData`: the laboratory inputs of one event.

use hep_rjr::engine::{CombinatoricObject, EventData, FrameId, GroupId, LabTree};
use hep_rjr::{Charge, FourVector, Vec3};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::convert::{
    extract_charge, extract_four_vector, extract_four_vectors, extract_met, rjr_value_err,
    NameOrId, PyCharge, PyFourVector,
};

/// Single visible object supplied to a combinatoric group, carrying its lab
/// four-momentum, rational electric `Charge`, and 64-bit metadata tag bitmask.
#[pyclass(module = "hep_rjr._hep_rjr", name = "CombinatoricObject", frozen)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyCombinatoricObject {
    inner: CombinatoricObject,
}

impl From<CombinatoricObject> for PyCombinatoricObject {
    #[inline]
    fn from(inner: CombinatoricObject) -> Self {
        Self { inner }
    }
}

impl PyCombinatoricObject {
    /// Builds an object from a `CombinatoricObject` or four-vector, replacing its charge and
    /// tags if given.
    fn extract(
        p: &Bound<'_, PyAny>,
        charge: Option<&Bound<'_, PyAny>>,
        tags: u64,
        cartesian: bool,
    ) -> PyResult<CombinatoricObject> {
        let mut object = match p.cast::<Self>() {
            Ok(object) => object.get().inner,
            Err(_) => CombinatoricObject::new(extract_four_vector(p, cartesian, "p")?),
        };
        if let Some(charge) = charge {
            object.charge = extract_charge(charge, "charge")?;
        }
        if tags != 0 {
            object.tags = tags;
        }
        Ok(object)
    }
}

#[pymethods]
impl PyCombinatoricObject {
    #[new]
    #[pyo3(signature = (p, charge = None, tags = 0, *, cartesian = false))]
    fn new(
        p: &Bound<'_, PyAny>,
        charge: Option<&Bound<'_, PyAny>>,
        tags: u64,
        cartesian: bool,
    ) -> PyResult<Self> {
        let p = extract_four_vector(p, cartesian, "p")?;
        let charge = charge.map_or(Ok(Charge::ZERO), |q| extract_charge(q, "charge"))?;
        Ok(CombinatoricObject::with_charge_and_tags(p, charge, tags).into())
    }

    #[getter]
    fn p(&self) -> PyFourVector {
        self.inner.p.into()
    }

    #[getter]
    fn charge(&self) -> PyCharge {
        self.inner.charge.into()
    }

    #[getter]
    fn tags(&self) -> u64 {
        self.inner.tags
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<Self>().is_ok_and(|o| self == o.get())
    }

    fn __repr__(&self) -> String {
        let CombinatoricObject { p, charge, tags } = self.inner;
        format!(
            "CombinatoricObject(p=FourVector(px={:.4}, py={:.4}, pz={:.4}, e={:.4}), charge={charge}, tags={tags:#x})",
            p.px, p.py, p.pz, p.e,
        )
    }
}

/// Extracts a sequence, naming the failing entry `name[i]` in errors.
fn extract_sequence<T>(
    obj: &Bound<'_, PyAny>,
    name: &str,
    expected: &str,
    extract_item: impl Fn(&Bound<'_, PyAny>, &str) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    obj.try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected sequence of {expected}")))?
        .enumerate()
        .map(|(idx, item)| extract_item(&item?, &format!("{name}[{idx}]")))
        .collect()
}

pub fn extract_charges(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Charge>> {
    extract_sequence(obj, name, "int or Charge", extract_charge)
}

pub fn extract_tags(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    extract_sequence(obj, name, "int tags", |item, item_name| {
        item.extract::<u64>().map_err(|_| {
            PyTypeError::new_err(format!("{item_name}: expected unsigned 64-bit integer tag"))
        })
    })
}

/// Combines four-vectors with their optional charges and tags, which must have the same length.
/// `prefix` completes the argument names `charges` and `tags` in errors.
pub fn combinatoric_objects(
    vectors: &[FourVector],
    charges: Option<&[Charge]>,
    tags: Option<&[u64]>,
    prefix: &str,
) -> PyResult<Vec<CombinatoricObject>> {
    let check_len = |name: &str, len: usize| {
        if len == vectors.len() {
            return Ok(());
        }
        Err(rjr_value_err(format!(
            "{prefix}{name} length ({len}) does not match vectors length ({})",
            vectors.len()
        )))
    };
    if let Some(charges) = charges {
        check_len("charges", charges.len())?;
    }
    if let Some(tags) = tags {
        check_len("tags", tags.len())?;
    }
    let object = |(i, &p)| {
        let charge = charges.map_or(Charge::ZERO, |charges| charges[i]);
        let tags = tags.map_or(0, |tags| tags[i]);
        CombinatoricObject::with_charge_and_tags(p, charge, tags)
    };
    Ok(vectors.iter().enumerate().map(object).collect())
}

/// One recorded `EventData` call; names are resolved against the tree at analysis time.
#[derive(Debug, Clone)]
enum EventOp {
    SetVisible(NameOrId, FourVector, Option<Charge>),
    AddCombinatoric(NameOrId, CombinatoricObject),
    SetCombinatoric(NameOrId, Vec<CombinatoricObject>),
    SetInvisibleMet(NameOrId, Vec3),
    SetInvisibleFourVector(NameOrId, FourVector),
    SetInvisibleMass(NameOrId, f64),
}

/// Per-event laboratory inputs supplied to `LabTree.analyze(...)` and related methods.
///
/// Supports both integer frame/group IDs (e.g. from topology handles or `TreeBuilder`)
/// and string names resolved against the target `LabTree`.
#[pyclass(module = "hep_rjr._hep_rjr", name = "EventData")]
#[derive(Debug, Clone, Default)]
pub struct PyEventData {
    ops: Vec<EventOp>,
}

impl From<EventData> for PyEventData {
    fn from(event: EventData) -> Self {
        let visible = event
            .visible_inputs
            .into_iter()
            .map(|(frame, p, charge)| EventOp::SetVisible(NameOrId::Id(frame.0), p, charge));
        let combinatoric = event
            .combinatoric_inputs
            .into_iter()
            .map(|(group, objects)| EventOp::SetCombinatoric(NameOrId::Id(group.0), objects));
        let invisible = event
            .invisible_inputs
            .into_iter()
            .map(|(group, p)| EventOp::SetInvisibleFourVector(NameOrId::Id(group.0), p));
        Self {
            ops: visible.chain(combinatoric).chain(invisible).collect(),
        }
    }
}

impl PyEventData {
    pub fn resolve_for_tree(&self, tree: &LabTree) -> PyResult<EventData> {
        let frame = |key: &NameOrId| key.resolve("frame", FrameId, |name| tree.frame_by_name(name));
        let group = |key: &NameOrId| key.resolve("group", GroupId, |name| tree.group_by_name(name));
        let mut event = EventData::new();
        for op in &self.ops {
            match op {
                EventOp::SetVisible(key, p, None) => event.set_visible(frame(key)?, *p),
                EventOp::SetVisible(key, p, Some(charge)) => {
                    event.set_visible_with_charge(frame(key)?, *p, *charge)
                }
                EventOp::AddCombinatoric(key, object) => {
                    event.add_combinatoric_full(group(key)?, object.p, object.charge, object.tags)
                }
                EventOp::SetCombinatoric(key, objects) => {
                    event.set_combinatoric_objects(group(key)?, objects)
                }
                EventOp::SetInvisibleMet(key, met) => event.set_invisible_met(group(key)?, *met),
                EventOp::SetInvisibleFourVector(key, p) => {
                    event.set_invisible_four_vector(group(key)?, *p)
                }
                EventOp::SetInvisibleMass(key, mass) => {
                    event.set_invisible_mass(group(key)?, *mass)
                }
            };
        }
        Ok(event)
    }

    /// Records `op` and returns the event for chaining.
    fn record(slf: Bound<'_, Self>, op: EventOp) -> PyResult<Bound<'_, Self>> {
        slf.borrow_mut().ops.push(op);
        Ok(slf)
    }
}

#[pymethods]
impl PyEventData {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn clear<'py>(slf: Bound<'py, Self>) -> Bound<'py, Self> {
        slf.borrow_mut().ops.clear();
        slf
    }

    #[pyo3(signature = (frame, p, *, charge = None, cartesian = false))]
    fn set_visible<'py>(
        slf: Bound<'py, Self>,
        frame: &Bound<'_, PyAny>,
        p: &Bound<'_, PyAny>,
        charge: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let frame = NameOrId::extract_arg(frame, "frame", "frame")?;
        let p = extract_four_vector(p, cartesian, "p")?;
        let charge = charge.map(|q| extract_charge(q, "charge")).transpose()?;
        Self::record(slf, EventOp::SetVisible(frame, p, charge))
    }

    #[pyo3(signature = (group, p, *, charge = None, tags = 0, cartesian = false))]
    fn add_combinatoric<'py>(
        slf: Bound<'py, Self>,
        group: &Bound<'_, PyAny>,
        p: &Bound<'_, PyAny>,
        charge: Option<&Bound<'_, PyAny>>,
        tags: u64,
        cartesian: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let group = NameOrId::extract_arg(group, "group", "group")?;
        let object = PyCombinatoricObject::extract(p, charge, tags, cartesian)?;
        Self::record(slf, EventOp::AddCombinatoric(group, object))
    }

    #[pyo3(signature = (group, vectors, *, charges = None, tags = None, cartesian = false))]
    fn set_combinatoric<'py>(
        slf: Bound<'py, Self>,
        group: &Bound<'_, PyAny>,
        vectors: &Bound<'_, PyAny>,
        charges: Option<&Bound<'_, PyAny>>,
        tags: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let group = NameOrId::extract_arg(group, "group", "group")?;
        let vectors = extract_four_vectors(vectors, cartesian, "vectors")?;
        let charges = charges.map(|q| extract_charges(q, "charges")).transpose()?;
        let tags = tags.map(|t| extract_tags(t, "tags")).transpose()?;
        let objects = combinatoric_objects(&vectors, charges.as_deref(), tags.as_deref(), "")?;
        Self::record(slf, EventOp::SetCombinatoric(group, objects))
    }

    #[pyo3(signature = (group, met, *, cartesian = false))]
    fn set_invisible_met<'py>(
        slf: Bound<'py, Self>,
        group: &Bound<'_, PyAny>,
        met: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let group = NameOrId::extract_arg(group, "group", "group")?;
        let met = extract_met(met, cartesian, "met")?;
        Self::record(slf, EventOp::SetInvisibleMet(group, met))
    }

    #[pyo3(signature = (group, p, *, cartesian = false))]
    fn set_invisible_four_vector<'py>(
        slf: Bound<'py, Self>,
        group: &Bound<'_, PyAny>,
        p: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let group = NameOrId::extract_arg(group, "group", "group")?;
        let p = extract_four_vector(p, cartesian, "p")?;
        Self::record(slf, EventOp::SetInvisibleFourVector(group, p))
    }

    fn set_invisible_mass<'py>(
        slf: Bound<'py, Self>,
        group: &Bound<'_, PyAny>,
        mass: f64,
    ) -> PyResult<Bound<'py, Self>> {
        let group = NameOrId::extract_arg(group, "group", "group")?;
        Self::record(slf, EventOp::SetInvisibleMass(group, mass))
    }

    fn __repr__(&self) -> String {
        format!("EventData(ops={})", self.ops.len())
    }
}
