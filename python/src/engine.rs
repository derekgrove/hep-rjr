use std::collections::HashMap;
use std::fmt;
use std::sync::{mpsc, Mutex};

use hep_rjr::engine::{
    CombinatoricObject, CombinatoricRule, CombinatoricRuleContext, CombinatoricSearchMode,
    CombinatoricSolveContext, EngineTrace, EngineTraceOptions, EngineWorkspace, EventData, FrameId,
    FrameKind, Group, GroupId, InvisibleRule, InvisibleRuleContext, JigsawId, JigsawKind,
    JigsawOverride, LabTree, SolvedTree, TreeBuilder, TreeSpec,
};
use hep_rjr::lorentz::clamp_nonneg;
use hep_rjr::topologies;
use hep_rjr::{Charge, FourVector, RjrError, Vec3};
use numpy::IntoPyArray;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use crate::convert::{
    extract_charge, extract_four_vector, extract_four_vectors, extract_met, extract_offsets,
    extract_vec3_cartesian, is_mapping, iter_mapping_items, json_str_to_py, rjr_err_to_py,
    rjr_value_err, unknown_id_err, FloatInput, FloatSlice, PyCharge, PyFourVector, PyVec3, Slice1,
};
use crate::topologies::{
    PyDiTopDileptonicHandles, PyDiTopSemileptonicHandles, PyGluinoPairHandles,
    PyHiggsToTauTauHandles, PyJetsLepsIsrHandles, PyLepsIsrHandles, PyPairProductionHandles,
};

fn frame_kind_str(k: FrameKind) -> &'static str {
    match k {
        FrameKind::Lab => "Lab",
        FrameKind::Decay => "Decay",
        FrameKind::Visible => "Visible",
        FrameKind::Invisible => "Invisible",
        FrameKind::SelfAssembling => "SelfAssembling",
        _ => "Unknown",
    }
}

fn jigsaw_kind_str(k: &JigsawKind) -> &'static str {
    match k {
        JigsawKind::SetMassInv => "SetMassInv",
        JigsawKind::SetRapidityInv { .. } => "SetRapidityInv",
        JigsawKind::MinMassesSqInv { .. } => "MinMassesSqInv",
        JigsawKind::ContraBoostInv => "ContraBoostInv",
        JigsawKind::CombinedCBInv { .. } => "CombinedCBInv",
        JigsawKind::MinMassDiffInv { .. } => "MinMassDiffInv",
        JigsawKind::MaxProbBreitWignerInv { .. } => "MaxProbBreitWignerInv",
        JigsawKind::MinMassesSqComb { .. } => "MinMassesSqComb",
        JigsawKind::MinMassesComb { .. } => "MinMassesComb",
        JigsawKind::MinMassChi2Comb { .. } => "MinMassChi2Comb",
        JigsawKind::MinMassDiffComb { .. } => "MinMassDiffComb",
        JigsawKind::MaxProbBreitWignerComb { .. } => "MaxProbBreitWignerComb",
        JigsawKind::CustomInv { .. } => "CustomInv",
        JigsawKind::CustomComb { .. } => "CustomComb",
        _ => "Unknown",
    }
}

fn jigsaw_search_mode_str(mode: CombinatoricSearchMode) -> &'static str {
    match mode {
        CombinatoricSearchMode::Exhaustive => "exhaustive",
        CombinatoricSearchMode::Beam { .. } => "beam",
        _ => "unknown",
    }
}

fn parse_on_error(on_error: &str) -> PyResult<bool> {
    match on_error {
        "raise" => Ok(false),
        "invalid" => Ok(true),
        other => Err(rjr_value_err(format!(
            "on_error must be 'raise' or 'invalid', got {other:?}"
        ))),
    }
}

fn extract_charges_seq(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Charge>> {
    let mut out = Vec::new();
    for (idx, item) in obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected sequence of int or Charge")))?
        .enumerate()
    {
        let item = item?;
        out.push(extract_charge(&item, &format!("{name}[{idx}]"))?);
    }
    Ok(out)
}

fn extract_u64_seq(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    let mut out = Vec::new();
    for (idx, item) in obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err(format!("{name}: expected sequence of int tags")))?
        .enumerate()
    {
        let item = item?;
        let val = item.extract::<u64>().map_err(|_| {
            PyTypeError::new_err(format!(
                "{name}[{idx}]: expected unsigned 64-bit integer tag"
            ))
        })?;
        out.push(val);
    }
    Ok(out)
}

// ============================================================================
// CombinatoricObject and EventData
// ============================================================================

/// Single visible object supplied to a combinatoric group, carrying its lab
/// four-momentum, rational electric `Charge`, and 64-bit metadata tag bitmask.
#[pyclass(module = "hep_rjr._hep_rjr", name = "CombinatoricObject", frozen)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyCombinatoricObject {
    pub inner: CombinatoricObject,
}

impl From<CombinatoricObject> for PyCombinatoricObject {
    #[inline]
    fn from(inner: CombinatoricObject) -> Self {
        Self { inner }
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
        let fv = extract_four_vector(p, cartesian, "p")?;
        let q = match charge {
            Some(c) => extract_charge(c, "charge")?,
            None => Charge::ZERO,
        };
        Ok(Self {
            inner: CombinatoricObject::with_charge_and_tags(fv, q, tags),
        })
    }

    #[getter]
    fn p(&self) -> PyFourVector {
        PyFourVector::from(self.inner.p)
    }

    #[getter]
    fn charge(&self) -> PyCharge {
        PyCharge::from(self.inner.charge)
    }

    #[getter]
    fn tags(&self) -> u64 {
        self.inner.tags
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyCombinatoricObject>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "CombinatoricObject(p=FourVector(px={:.4}, py={:.4}, pz={:.4}, e={:.4}), charge={}, tags={:#x})",
            self.inner.p.px,
            self.inner.p.py,
            self.inner.p.pz,
            self.inner.p.e,
            self.inner.charge,
            self.inner.tags,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PyFrameKey {
    Id(FrameId),
    Name(String),
}

impl PyFrameKey {
    fn extract(obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<Self> {
        if let Ok(name) = obj.extract::<String>() {
            Ok(Self::Name(name))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(Self::Id(FrameId(id)))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int frame ID or str frame name"
            )))
        }
    }

    fn resolve(&self, tree: &LabTree) -> PyResult<FrameId> {
        match self {
            Self::Id(fid) => Ok(*fid),
            Self::Name(name) => tree
                .frame_by_name(name)
                .ok_or_else(|| unknown_id_err(format!("unknown frame name {name:?}"))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PyGroupKey {
    Id(GroupId),
    Name(String),
}

impl PyGroupKey {
    fn extract(obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<Self> {
        if let Ok(name) = obj.extract::<String>() {
            Ok(Self::Name(name))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(Self::Id(GroupId(id)))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int group ID or str group name"
            )))
        }
    }

    fn resolve(&self, tree: &LabTree) -> PyResult<GroupId> {
        match self {
            Self::Id(gid) => Ok(*gid),
            Self::Name(name) => tree
                .group_by_name(name)
                .ok_or_else(|| unknown_id_err(format!("unknown group name {name:?}"))),
        }
    }
}

#[derive(Debug, Clone)]
enum EventOp {
    SetVisible(PyFrameKey, FourVector, Option<Charge>),
    AddCombinatoric(PyGroupKey, CombinatoricObject),
    SetCombinatoric(PyGroupKey, Vec<CombinatoricObject>),
    SetInvisibleMet(PyGroupKey, Vec3),
    SetInvisibleFourVector(PyGroupKey, FourVector),
    SetInvisibleMass(PyGroupKey, f64),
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

impl PyEventData {
    pub(crate) fn from_rust(ev: EventData) -> Self {
        let mut ops = Vec::with_capacity(
            ev.visible_inputs.len() + ev.combinatoric_inputs.len() + ev.invisible_inputs.len(),
        );
        for (fid, p, q) in ev.visible_inputs {
            ops.push(EventOp::SetVisible(PyFrameKey::Id(fid), p, q));
        }
        for (gid, items) in ev.combinatoric_inputs {
            ops.push(EventOp::SetCombinatoric(PyGroupKey::Id(gid), items));
        }
        for (gid, p) in ev.invisible_inputs {
            ops.push(EventOp::SetInvisibleFourVector(PyGroupKey::Id(gid), p));
        }
        Self { ops }
    }

    pub(crate) fn resolve_for_tree(&self, tree: &LabTree) -> PyResult<EventData> {
        let mut ev = EventData::new();
        for op in &self.ops {
            match op {
                EventOp::SetVisible(k, p, q) => {
                    let fid = k.resolve(tree)?;
                    if let Some(charge) = q {
                        ev.set_visible_with_charge(fid, *p, *charge);
                    } else {
                        ev.set_visible(fid, *p);
                    }
                }
                EventOp::AddCombinatoric(k, obj) => {
                    let gid = k.resolve(tree)?;
                    ev.add_combinatoric_full(gid, obj.p, obj.charge, obj.tags);
                }
                EventOp::SetCombinatoric(k, items) => {
                    let gid = k.resolve(tree)?;
                    ev.set_combinatoric_objects(gid, items);
                }
                EventOp::SetInvisibleMet(k, met) => {
                    let gid = k.resolve(tree)?;
                    ev.set_invisible_met(gid, *met);
                }
                EventOp::SetInvisibleFourVector(k, p) => {
                    let gid = k.resolve(tree)?;
                    ev.set_invisible_four_vector(gid, *p);
                }
                EventOp::SetInvisibleMass(k, mass) => {
                    let gid = k.resolve(tree)?;
                    ev.set_invisible_mass(gid, *mass);
                }
            }
        }
        Ok(ev)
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
        let key = PyFrameKey::extract(frame, "frame")?;
        let fv = extract_four_vector(p, cartesian, "p")?;
        let q = charge.map(|c| extract_charge(c, "charge")).transpose()?;
        slf.borrow_mut().ops.push(EventOp::SetVisible(key, fv, q));
        Ok(slf)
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
        let key = PyGroupKey::extract(group, "group")?;
        let obj = if let Ok(co) = p.extract::<PyRef<'_, PyCombinatoricObject>>() {
            let mut inner = co.inner;
            if let Some(c) = charge {
                inner.charge = extract_charge(c, "charge")?;
            }
            if tags != 0 {
                inner.tags = tags;
            }
            inner
        } else {
            let fv = extract_four_vector(p, cartesian, "p")?;
            let q = match charge {
                Some(c) => extract_charge(c, "charge")?,
                None => Charge::ZERO,
            };
            CombinatoricObject::with_charge_and_tags(fv, q, tags)
        };
        slf.borrow_mut()
            .ops
            .push(EventOp::AddCombinatoric(key, obj));
        Ok(slf)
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
        let key = PyGroupKey::extract(group, "group")?;
        let vecs = extract_four_vectors(vectors, cartesian, "vectors")?;
        let qs = charges
            .map(|c| extract_charges_seq(c, "charges"))
            .transpose()?;
        let ts = tags.map(|t| extract_u64_seq(t, "tags")).transpose()?;
        if let Some(ref qv) = qs {
            if qv.len() != vecs.len() {
                return Err(rjr_value_err(format!(
                    "charges length ({}) does not match vectors length ({})",
                    qv.len(),
                    vecs.len()
                )));
            }
        }
        if let Some(ref tv) = ts {
            if tv.len() != vecs.len() {
                return Err(rjr_value_err(format!(
                    "tags length ({}) does not match vectors length ({})",
                    tv.len(),
                    vecs.len()
                )));
            }
        }
        let mut items = Vec::with_capacity(vecs.len());
        for (i, fv) in vecs.into_iter().enumerate() {
            let q = qs.as_ref().map_or(Charge::ZERO, |v| v[i]);
            let t = ts.as_ref().map_or(0, |v| v[i]);
            items.push(CombinatoricObject::with_charge_and_tags(fv, q, t));
        }
        slf.borrow_mut()
            .ops
            .push(EventOp::SetCombinatoric(key, items));
        Ok(slf)
    }

    #[pyo3(signature = (group, met, *, cartesian = false))]
    fn set_invisible_met<'py>(
        slf: Bound<'py, Self>,
        group: &Bound<'_, PyAny>,
        met: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let key = PyGroupKey::extract(group, "group")?;
        let v = extract_met(met, cartesian, "met")?;
        slf.borrow_mut().ops.push(EventOp::SetInvisibleMet(key, v));
        Ok(slf)
    }

    #[pyo3(signature = (group, p, *, cartesian = false))]
    fn set_invisible_four_vector<'py>(
        slf: Bound<'py, Self>,
        group: &Bound<'_, PyAny>,
        p: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<Bound<'py, Self>> {
        let key = PyGroupKey::extract(group, "group")?;
        let fv = extract_four_vector(p, cartesian, "p")?;
        slf.borrow_mut()
            .ops
            .push(EventOp::SetInvisibleFourVector(key, fv));
        Ok(slf)
    }

    fn set_invisible_mass<'py>(
        slf: Bound<'py, Self>,
        group: &Bound<'_, PyAny>,
        mass: f64,
    ) -> PyResult<Bound<'py, Self>> {
        let key = PyGroupKey::extract(group, "group")?;
        slf.borrow_mut()
            .ops
            .push(EventOp::SetInvisibleMass(key, mass));
        Ok(slf)
    }

    fn __repr__(&self) -> String {
        format!("EventData(ops={})", self.ops.len())
    }
}

/// Reusable per-thread scratch workspace for `LabTree.analyze_with(...)`.
#[pyclass(module = "hep_rjr._hep_rjr", name = "EngineWorkspace")]
#[derive(Debug, Clone)]
pub struct PyEngineWorkspace {
    inner: EngineWorkspace,
}

#[pymethods]
impl PyEngineWorkspace {
    fn __repr__(&self) -> &'static str {
        "EngineWorkspace()"
    }
}

// ============================================================================
// Python custom jigsaw rule contexts & 100% safe adapters
// ============================================================================

/// Read-only, bounds-checked event view passed to Python custom `InvisibleRule` callbacks.
#[pyclass(module = "hep_rjr._hep_rjr", name = "InvisibleRuleContext", frozen)]
#[derive(Debug, Clone)]
pub struct PyInvisibleRuleContext {
    parent: FourVector,
    n_children: usize,
    n_visible: usize,
    visible: Vec<FourVector>,
    visible_parts: Vec<Vec<FourVector>>,
    mass_frames: Vec<FourVector>,
    mass_frame_parts: Vec<Vec<FourVector>>,
    child_min_masses: Vec<f64>,
}

impl PyInvisibleRuleContext {
    fn from_ctx(ctx: &InvisibleRuleContext<'_>) -> Self {
        let n_vis = ctx.n_visible();
        let n_ch = ctx.n_children();
        let mut visible = Vec::with_capacity(n_vis);
        let mut visible_parts = Vec::with_capacity(n_vis);
        let mut mass_frames = Vec::with_capacity(n_vis);
        let mut mass_frame_parts = Vec::with_capacity(n_vis);
        for slot in 0..n_vis {
            visible.push(ctx.visible(slot).unwrap_or(FourVector::ZERO));
            visible_parts.push(
                ctx.visible_parts(slot)
                    .map_or_else(Vec::new, Iterator::collect),
            );
            mass_frames.push(ctx.mass_frames(slot).unwrap_or(FourVector::ZERO));
            mass_frame_parts.push(
                ctx.mass_frame_parts(slot)
                    .map_or_else(Vec::new, Iterator::collect),
            );
        }
        let mut child_min_masses = Vec::with_capacity(n_ch);
        for i in 0..n_ch {
            child_min_masses.push(ctx.child_minimum_mass(i).unwrap_or(0.0));
        }
        Self {
            parent: ctx.parent(),
            n_children: n_ch,
            n_visible: n_vis,
            visible,
            visible_parts,
            mass_frames,
            mass_frame_parts,
            child_min_masses,
        }
    }
}

#[pymethods]
impl PyInvisibleRuleContext {
    fn parent(&self) -> PyFourVector {
        PyFourVector::from(self.parent)
    }

    fn n_children(&self) -> usize {
        self.n_children
    }

    fn n_visible(&self) -> usize {
        self.n_visible
    }

    fn visible(&self, slot: usize) -> Option<PyFourVector> {
        self.visible.get(slot).copied().map(PyFourVector::from)
    }

    fn visible_parts(&self, slot: usize) -> Option<Vec<PyFourVector>> {
        self.visible_parts
            .get(slot)
            .map(|v| v.iter().copied().map(PyFourVector::from).collect())
    }

    fn mass_frames(&self, slot: usize) -> Option<PyFourVector> {
        self.mass_frames.get(slot).copied().map(PyFourVector::from)
    }

    fn mass_frame_parts(&self, slot: usize) -> Option<Vec<PyFourVector>> {
        self.mass_frame_parts
            .get(slot)
            .map(|v| v.iter().copied().map(PyFourVector::from).collect())
    }

    fn child_minimum_mass(&self, i: usize) -> Option<f64> {
        self.child_min_masses.get(i).copied()
    }

    fn __repr__(&self) -> String {
        format!(
            "InvisibleRuleContext(n_children={}, n_visible={})",
            self.n_children, self.n_visible
        )
    }
}

struct PyInvisibleRuleAdapter {
    name: String,
    n_invisible: usize,
    n_visible: usize,
    uses_mass_frames: bool,
    depends_on_child_minimum_masses: bool,
    solve_fn: Py<PyAny>,
    min_mass_fn: Option<Py<PyAny>>,
}

impl fmt::Debug for PyInvisibleRuleAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PyInvisibleRuleAdapter")
            .field("name", &self.name)
            .field("n_invisible", &self.n_invisible)
            .field("n_visible", &self.n_visible)
            .field("uses_mass_frames", &self.uses_mass_frames)
            .field(
                "depends_on_child_minimum_masses",
                &self.depends_on_child_minimum_masses,
            )
            .finish()
    }
}

impl InvisibleRule for PyInvisibleRuleAdapter {
    fn n_invisible(&self) -> usize {
        self.n_invisible
    }

    fn n_visible(&self) -> usize {
        self.n_visible
    }

    fn uses_mass_frames(&self) -> bool {
        self.uses_mass_frames
    }

    fn depends_on_child_minimum_masses(&self) -> bool {
        self.depends_on_child_minimum_masses
    }

    fn minimum_mass(&self, ctx: &InvisibleRuleContext<'_>) -> f64 {
        let Some(ref f) = self.min_mass_fn else {
            return (0..ctx.n_children())
                .filter_map(|i| ctx.child_minimum_mass(i))
                .map(clamp_nonneg)
                .sum();
        };
        let snap = PyInvisibleRuleContext::from_ctx(ctx);
        Python::attach(|py| {
            let Ok(py_ctx) = Py::new(py, snap) else {
                return 0.0;
            };
            match f.bind(py).call1((py_ctx,)) {
                Ok(val) => val.extract::<f64>().unwrap_or(f64::NAN),
                Err(_) => f64::NAN,
            }
        })
    }

    fn solve(
        &self,
        ctx: &InvisibleRuleContext<'_>,
        out: &mut [FourVector],
    ) -> Result<(), RjrError> {
        let snap = PyInvisibleRuleContext::from_ctx(ctx);
        let result =
            Python::attach(|py| -> Result<Vec<FourVector>, RjrError> {
                let py_ctx = Py::new(py, snap).map_err(|e| RjrError::InvalidInput {
                    message: format!("custom invisible rule '{}' context error: {e}", self.name),
                })?;
                let ret = self.solve_fn.bind(py).call1((py_ctx,)).map_err(|e| {
                    RjrError::InvalidInput {
                        message: format!("custom invisible rule '{}' solve failed: {e}", self.name),
                    }
                })?;
                let vecs = extract_four_vectors(&ret, true, "custom invisible rule return")
                    .map_err(|e| RjrError::InvalidInput {
                        message: format!(
                            "custom invisible rule '{}' returned invalid four-vectors: {e}",
                            self.name
                        ),
                    })?;
                Ok(vecs)
            })?;
        if result.len() != out.len() {
            return Err(RjrError::InvalidInput {
                message: format!(
                    "custom invisible rule '{}' returned {} four-vectors, expected {}",
                    self.name,
                    result.len(),
                    out.len()
                ),
            });
        }
        for (idx, v) in result.iter().enumerate() {
            if !v.is_finite() {
                return Err(RjrError::InvalidInput {
                    message: format!(
                        "custom invisible rule '{}' returned non-finite four-vector at index {idx}",
                        self.name
                    ),
                });
            }
        }
        out.copy_from_slice(&result);
        Ok(())
    }
}

/// Read-only, bounds-checked trial view passed to Python custom combinatoric rule callbacks.
#[pyclass(module = "hep_rjr._hep_rjr", name = "CombinatoricRuleContext", frozen)]
#[derive(Debug, Clone)]
pub struct PyCombinatoricRuleContext {
    n_objects: usize,
    n_partitions: usize,
    objects: Vec<FourVector>,
    object_parts: Vec<Vec<FourVector>>,
    partitions: Vec<FourVector>,
    partition_counts: Vec<usize>,
    partition_parts: Vec<Vec<FourVector>>,
    object_charges: Vec<Charge>,
    partition_charges: Vec<Charge>,
    partition_tags: Vec<Vec<u64>>,
    partition_tags_union: Vec<u64>,
    is_transverse: bool,
    transverse_axis: Vec3,
}

impl PyCombinatoricRuleContext {
    fn from_ctx(ctx: &CombinatoricRuleContext<'_>) -> Self {
        let n_obj = ctx.n_objects();
        let n_part = ctx.n_partitions();
        let mut objects = Vec::with_capacity(n_obj);
        let mut object_parts = Vec::with_capacity(n_obj);
        let mut object_charges = Vec::with_capacity(n_obj);
        for slot in 0..n_obj {
            objects.push(ctx.object(slot).unwrap_or(FourVector::ZERO));
            object_parts.push(
                ctx.object_parts(slot)
                    .map_or_else(Vec::new, Iterator::collect),
            );
            object_charges.push(ctx.object_charge(slot).unwrap_or(Charge::ZERO));
        }
        let mut partitions = Vec::with_capacity(n_part);
        let mut partition_counts = Vec::with_capacity(n_part);
        let mut partition_parts = Vec::with_capacity(n_part);
        let mut partition_charges = Vec::with_capacity(n_part);
        let mut partition_tags = Vec::with_capacity(n_part);
        let mut partition_tags_union = Vec::with_capacity(n_part);
        for slot in 0..n_part {
            partitions.push(ctx.partition(slot).unwrap_or(FourVector::ZERO));
            partition_counts.push(ctx.partition_count(slot).unwrap_or(0));
            partition_parts.push(
                ctx.partition_parts(slot)
                    .map_or_else(Vec::new, Iterator::collect),
            );
            partition_charges.push(ctx.partition_charge(slot).unwrap_or(Charge::ZERO));
            partition_tags.push(
                ctx.partition_tags(slot)
                    .map_or_else(Vec::new, Iterator::collect),
            );
            partition_tags_union.push(ctx.partition_tags_union(slot).unwrap_or(0));
        }
        Self {
            n_objects: n_obj,
            n_partitions: n_part,
            objects,
            object_parts,
            partitions,
            partition_counts,
            partition_parts,
            object_charges,
            partition_charges,
            partition_tags,
            partition_tags_union,
            is_transverse: ctx.is_transverse(),
            transverse_axis: ctx.transverse_axis(),
        }
    }
}

#[pymethods]
impl PyCombinatoricRuleContext {
    fn n_objects(&self) -> usize {
        self.n_objects
    }

    fn n_partitions(&self) -> usize {
        self.n_partitions
    }

    fn object(&self, slot: usize) -> Option<PyFourVector> {
        self.objects.get(slot).copied().map(PyFourVector::from)
    }

    fn object_parts(&self, slot: usize) -> Option<Vec<PyFourVector>> {
        self.object_parts
            .get(slot)
            .map(|v| v.iter().copied().map(PyFourVector::from).collect())
    }

    fn partition(&self, slot: usize) -> Option<PyFourVector> {
        self.partitions.get(slot).copied().map(PyFourVector::from)
    }

    fn partition_count(&self, slot: usize) -> Option<usize> {
        self.partition_counts.get(slot).copied()
    }

    fn partition_parts(&self, slot: usize) -> Option<Vec<PyFourVector>> {
        self.partition_parts
            .get(slot)
            .map(|v| v.iter().copied().map(PyFourVector::from).collect())
    }

    fn object_charge(&self, slot: usize) -> Option<PyCharge> {
        self.object_charges.get(slot).copied().map(PyCharge::from)
    }

    fn partition_charge(&self, slot: usize) -> Option<PyCharge> {
        self.partition_charges
            .get(slot)
            .copied()
            .map(PyCharge::from)
    }

    fn partition_tags(&self, slot: usize) -> Option<Vec<u64>> {
        self.partition_tags.get(slot).cloned()
    }

    fn partition_tags_union(&self, slot: usize) -> Option<u64> {
        self.partition_tags_union.get(slot).copied()
    }

    fn is_transverse(&self) -> bool {
        self.is_transverse
    }

    fn transverse_axis(&self) -> PyVec3 {
        PyVec3::from(self.transverse_axis)
    }

    fn __repr__(&self) -> String {
        format!(
            "CombinatoricRuleContext(n_partitions={}, n_objects={}, transverse={})",
            self.n_partitions, self.n_objects, self.is_transverse
        )
    }
}

enum SolveRequest {
    TryAssignment(Vec<usize>),
    Done(Result<Option<Vec<usize>>, RjrError>),
}

type SolveResponse = Result<(bool, Option<PyCombinatoricRuleContext>), RjrError>;

/// Interactive solver context passed to Python custom `CombinatoricRule.solve` callbacks.
///
/// Backed by a safe scoped channel rendezvous so `try_assignment(...)` runs nested
/// dependency jigsaws and validates constraints without any `unsafe` code or dangling lifetimes.
#[pyclass(module = "hep_rjr._hep_rjr", name = "CombinatoricSolveContext")]
pub struct PyCombinatoricSolveContext {
    n_inputs: usize,
    n_partitions: usize,
    n_objects: usize,
    input_elements: Vec<CombinatoricObject>,
    child_constraints: Vec<(usize, bool)>,
    child_charge_constraints: Vec<Option<Charge>>,
    object_charge_constraints: Vec<Option<Charge>>,
    child_required_tags: Vec<u64>,
    child_forbidden_tags: Vec<u64>,
    is_transverse: bool,
    transverse_axis: Vec3,
    req_tx: Mutex<mpsc::Sender<SolveRequest>>,
    resp_rx: Mutex<mpsc::Receiver<SolveResponse>>,
    last_rule_ctx: Mutex<Option<PyCombinatoricRuleContext>>,
}

#[pymethods]
impl PyCombinatoricSolveContext {
    fn n_inputs(&self) -> usize {
        self.n_inputs
    }

    fn n_partitions(&self) -> usize {
        self.n_partitions
    }

    fn n_objects(&self) -> usize {
        self.n_objects
    }

    fn input_elements(&self) -> Vec<PyCombinatoricObject> {
        self.input_elements
            .iter()
            .copied()
            .map(PyCombinatoricObject::from)
            .collect()
    }

    fn input_four_vector(&self, idx: usize) -> Option<PyFourVector> {
        self.input_elements
            .get(idx)
            .map(|o| PyFourVector::from(o.p))
    }

    fn input_charge(&self, idx: usize) -> Option<PyCharge> {
        self.input_elements
            .get(idx)
            .map(|o| PyCharge::from(o.charge))
    }

    fn input_tags(&self, idx: usize) -> Option<u64> {
        self.input_elements.get(idx).map(|o| o.tags)
    }

    fn child_constraints(&self) -> Vec<(usize, bool)> {
        self.child_constraints.clone()
    }

    fn child_charge_constraint(&self, slot: usize) -> Option<PyCharge> {
        self.child_charge_constraints
            .get(slot)
            .copied()
            .flatten()
            .map(PyCharge::from)
    }

    fn object_charge_constraint(&self, slot: usize) -> Option<PyCharge> {
        self.object_charge_constraints
            .get(slot)
            .copied()
            .flatten()
            .map(PyCharge::from)
    }

    fn child_required_tags(&self, slot: usize) -> Option<u64> {
        self.child_required_tags.get(slot).copied()
    }

    fn child_forbidden_tags(&self, slot: usize) -> Option<u64> {
        self.child_forbidden_tags.get(slot).copied()
    }

    fn is_transverse(&self) -> bool {
        self.is_transverse
    }

    fn transverse_axis(&self) -> PyVec3 {
        PyVec3::from(self.transverse_axis)
    }

    fn try_assignment(&self, py: Python<'_>, assignments: Vec<usize>) -> PyResult<bool> {
        // Release the GIL while waiting on the Rust engine thread so nested Python
        // custom rules can acquire the GIL without deadlocking.
        let reply = py.detach(|| -> Result<SolveResponse, String> {
            let tx = self
                .req_tx
                .lock()
                .map_err(|_| "CombinatoricSolveContext lock poisoned".to_owned())?;
            tx.send(SolveRequest::TryAssignment(assignments))
                .map_err(|_| "CombinatoricSolveContext is no longer active".to_owned())?;
            drop(tx);
            let rx = self
                .resp_rx
                .lock()
                .map_err(|_| "CombinatoricSolveContext lock poisoned".to_owned())?;
            rx.recv()
                .map_err(|_| "CombinatoricSolveContext is no longer active".to_owned())
        });
        let resp = reply.map_err(rjr_value_err)?;
        let (ok, snap) = resp.map_err(rjr_err_to_py)?;
        if let Ok(mut guard) = self.last_rule_ctx.lock() {
            *guard = snap;
        }
        Ok(ok)
    }

    fn rule_context(&self) -> Option<PyCombinatoricRuleContext> {
        self.last_rule_ctx
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    fn object(&self, slot: usize) -> Option<PyFourVector> {
        self.last_rule_ctx
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().and_then(|c| c.object(slot)))
    }

    fn partition(&self, slot: usize) -> Option<PyFourVector> {
        self.last_rule_ctx
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().and_then(|c| c.partition(slot)))
    }

    fn __repr__(&self) -> String {
        format!(
            "CombinatoricSolveContext(n_inputs={}, n_partitions={}, n_objects={})",
            self.n_inputs, self.n_partitions, self.n_objects
        )
    }
}

struct PyCombinatoricRuleAdapter {
    name: String,
    n_partitions: usize,
    n_objects: usize,
    evaluate_fn: Option<Py<PyAny>>,
    solve_fn: Option<Py<PyAny>>,
}

impl fmt::Debug for PyCombinatoricRuleAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PyCombinatoricRuleAdapter")
            .field("name", &self.name)
            .field("n_partitions", &self.n_partitions)
            .field("n_objects", &self.n_objects)
            .field("has_evaluate", &self.evaluate_fn.is_some())
            .field("has_solve", &self.solve_fn.is_some())
            .finish()
    }
}

impl CombinatoricRule for PyCombinatoricRuleAdapter {
    fn n_partitions(&self) -> usize {
        self.n_partitions
    }

    fn n_objects(&self) -> usize {
        self.n_objects
    }

    fn evaluate(&self, ctx: &CombinatoricRuleContext<'_>) -> Option<f64> {
        let f = self.evaluate_fn.as_ref()?;
        let snap = PyCombinatoricRuleContext::from_ctx(ctx);
        Python::attach(|py| {
            let py_ctx = Py::new(py, snap).ok()?;
            match f.bind(py).call1((py_ctx,)) {
                Ok(val) => {
                    if val.is_none() {
                        None
                    } else {
                        val.extract::<f64>().ok().filter(|x| x.is_finite())
                    }
                }
                Err(_) => None,
            }
        })
    }

    fn solve(
        &self,
        ctx: &mut CombinatoricSolveContext<'_>,
    ) -> Result<Option<Vec<usize>>, RjrError> {
        let Some(ref solve_fn) = self.solve_fn else {
            return Ok(None);
        };

        let n_inputs = ctx.n_inputs();
        let n_partitions = ctx.n_partitions();
        let n_objects = ctx.n_objects();
        let input_elements: Vec<CombinatoricObject> = ctx.input_elements().collect();
        let child_constraints: Vec<(usize, bool)> = ctx
            .child_constraints()
            .into_iter()
            .map(|c| (c.min_elements, c.exclusive))
            .collect();
        let child_charge_constraints: Vec<Option<Charge>> = (0..n_partitions)
            .map(|s| ctx.child_charge_constraint(s))
            .collect();
        let object_charge_constraints: Vec<Option<Charge>> = (0..n_objects)
            .map(|s| ctx.object_charge_constraint(s))
            .collect();
        let child_required_tags: Vec<u64> = (0..n_partitions)
            .map(|s| ctx.child_required_tags(s).unwrap_or(0))
            .collect();
        let child_forbidden_tags: Vec<u64> = (0..n_partitions)
            .map(|s| ctx.child_forbidden_tags(s).unwrap_or(0))
            .collect();
        let is_transverse = ctx.is_transverse();
        let transverse_axis = ctx.transverse_axis();

        let (req_tx, req_rx) = mpsc::channel::<SolveRequest>();
        let (resp_tx, resp_rx) = mpsc::channel::<SolveResponse>();
        let done_tx = req_tx.clone();
        let rule_name = self.name.clone();

        std::thread::scope(|scope| {
            let py_ctx_data = PyCombinatoricSolveContext {
                n_inputs,
                n_partitions,
                n_objects,
                input_elements,
                child_constraints,
                child_charge_constraints,
                object_charge_constraints,
                child_required_tags,
                child_forbidden_tags,
                is_transverse,
                transverse_axis,
                req_tx: Mutex::new(req_tx),
                resp_rx: Mutex::new(resp_rx),
                last_rule_ctx: Mutex::new(None),
            };

            let worker = scope.spawn(move || {
                let outcome = Python::attach(|py| -> Result<Option<Vec<usize>>, RjrError> {
                    let py_ctx = Py::new(py, py_ctx_data).map_err(|e| RjrError::InvalidInput {
                        message: format!(
                            "custom combinatoric rule '{rule_name}' context error: {e}"
                        ),
                    })?;
                    let ret = solve_fn.bind(py).call1((py_ctx,)).map_err(|e| {
                        RjrError::InvalidInput {
                            message: format!(
                                "custom combinatoric rule '{rule_name}' solve failed: {e}"
                            ),
                        }
                    })?;
                    if ret.is_none() {
                        return Ok(None);
                    }
                    let assignments =
                        ret.extract::<Vec<usize>>()
                            .map_err(|e| RjrError::InvalidInput {
                                message: format!(
                                    "custom combinatoric rule '{rule_name}' solve must return list[int] or None: {e}"
                                ),
                            })?;
                    Ok(Some(assignments))
                });
                let _ = done_tx.send(SolveRequest::Done(outcome));
            });

            let mut final_outcome: Result<Option<Vec<usize>>, RjrError> =
                Err(RjrError::InvalidInput {
                    message: format!(
                        "custom combinatoric rule '{}' solve worker terminated unexpectedly",
                        self.name
                    ),
                });

            while let Ok(req) = req_rx.recv() {
                match req {
                    SolveRequest::TryAssignment(assignments) => {
                        let res = ctx.try_assignment(&assignments).map(|ok| {
                            let snap = if ok {
                                Some(PyCombinatoricRuleContext::from_ctx(&ctx.rule_context()))
                            } else {
                                None
                            };
                            (ok, snap)
                        });
                        let _ = resp_tx.send(res);
                    }
                    SolveRequest::Done(res) => {
                        final_outcome = res;
                        break;
                    }
                }
            }

            drop(resp_tx);
            let _ = worker.join();
            final_outcome
        })
    }
}

// ============================================================================
// TreeBuilder
// ============================================================================

/// Fluent builder for constructing general composable RestFrames / RJR decay trees.
#[pyclass(module = "hep_rjr._hep_rjr", name = "TreeBuilder")]
pub struct PyTreeBuilder {
    inner: TreeBuilder,
    frame_names: Vec<String>,
    group_names: Vec<String>,
    jigsaw_names: Vec<String>,
}

impl PyTreeBuilder {
    fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<FrameId> {
        if let Ok(name) = obj.extract::<String>() {
            self.frame_names
                .iter()
                .position(|n| n == &name)
                .map(FrameId)
                .ok_or_else(|| unknown_id_err(format!("{arg_name}: unknown frame name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(FrameId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int frame ID or str frame name"
            )))
        }
    }

    fn resolve_group(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<GroupId> {
        if let Ok(name) = obj.extract::<String>() {
            self.group_names
                .iter()
                .position(|n| n == &name)
                .map(GroupId)
                .ok_or_else(|| unknown_id_err(format!("{arg_name}: unknown group name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(GroupId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int group ID or str group name"
            )))
        }
    }

    fn resolve_jigsaw(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<JigsawId> {
        if let Ok(name) = obj.extract::<String>() {
            self.jigsaw_names
                .iter()
                .position(|n| n == &name)
                .map(JigsawId)
                .ok_or_else(|| unknown_id_err(format!("{arg_name}: unknown jigsaw name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(JigsawId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int jigsaw ID or str jigsaw name"
            )))
        }
    }
}

#[pymethods]
impl PyTreeBuilder {
    #[new]
    #[pyo3(signature = (lab_name = "LAB"))]
    fn new(lab_name: &str) -> Self {
        Self {
            inner: TreeBuilder::new(lab_name),
            frame_names: vec![lab_name.to_owned()],
            group_names: Vec::new(),
            jigsaw_names: Vec::new(),
        }
    }

    #[getter]
    fn lab_frame(&self) -> usize {
        self.inner.lab_frame().0
    }

    fn set_max_combinatoric_trials(&mut self, max_trials: usize) -> PyResult<()> {
        self.inner
            .set_max_combinatoric_trials(max_trials)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn add_decay_frame(&mut self, name: String, parent: &Bound<'_, PyAny>) -> PyResult<usize> {
        let pid = self.resolve_frame(parent, "parent")?;
        let fid = self
            .inner
            .add_decay_frame(name.clone(), pid)
            .map_err(rjr_err_to_py)?;
        self.frame_names.push(name);
        Ok(fid.0)
    }

    fn add_visible_frame(&mut self, name: String, parent: &Bound<'_, PyAny>) -> PyResult<usize> {
        let pid = self.resolve_frame(parent, "parent")?;
        let fid = self
            .inner
            .add_visible_frame(name.clone(), pid)
            .map_err(rjr_err_to_py)?;
        self.frame_names.push(name);
        Ok(fid.0)
    }

    fn add_invisible_frame(&mut self, name: String, parent: &Bound<'_, PyAny>) -> PyResult<usize> {
        let pid = self.resolve_frame(parent, "parent")?;
        let fid = self
            .inner
            .add_invisible_frame(name.clone(), pid)
            .map_err(rjr_err_to_py)?;
        self.frame_names.push(name);
        Ok(fid.0)
    }

    fn add_self_assembling_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let pid = self.resolve_frame(parent, "parent")?;
        let fid = self
            .inner
            .add_self_assembling_frame(name.clone(), pid)
            .map_err(rjr_err_to_py)?;
        self.frame_names.push(name);
        Ok(fid.0)
    }

    fn set_frame_title(&mut self, frame: &Bound<'_, PyAny>, title: String) -> PyResult<()> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .set_frame_title(fid, title)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn set_invisible_min_mass(&mut self, frame: &Bound<'_, PyAny>, min_mass: f64) -> PyResult<()> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .set_invisible_min_mass(fid, min_mass)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn set_visible_charge(
        &mut self,
        frame: &Bound<'_, PyAny>,
        charge: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let fid = self.resolve_frame(frame, "frame")?;
        let q = extract_charge(charge, "charge")?;
        self.inner
            .set_visible_charge(fid, q)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn visible_descendants(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let fid = self.resolve_frame(frame, "frame")?;
        let desc = self.inner.visible_descendants(fid).map_err(rjr_err_to_py)?;
        Ok(desc.into_iter().map(|f| f.0).collect())
    }

    fn invisible_descendants(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let fid = self.resolve_frame(frame, "frame")?;
        let desc = self
            .inner
            .invisible_descendants(fid)
            .map_err(rjr_err_to_py)?;
        Ok(desc.into_iter().map(|f| f.0).collect())
    }

    fn add_combinatoric_group(&mut self, name: String) -> usize {
        let gid = self.inner.add_combinatoric_group(name.clone());
        self.group_names.push(name);
        gid.0
    }

    fn add_invisible_group(&mut self, name: String) -> usize {
        let gid = self.inner.add_invisible_group(name.clone());
        self.group_names.push(name);
        gid.0
    }

    fn add_frame_to_group(
        &mut self,
        group: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let gid = self.resolve_group(group, "group")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .add_frame_to_group(gid, fid)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    #[pyo3(signature = (group, frame, min_elements, exclusive = false))]
    fn set_min_elements(
        &mut self,
        group: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        min_elements: usize,
        exclusive: bool,
    ) -> PyResult<()> {
        let gid = self.resolve_group(group, "group")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .set_min_elements(gid, fid, min_elements, exclusive)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn add_set_mass_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_set_mass_inv_jigsaw(name.clone(), gid)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    fn add_set_rapidity_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_set_rapidity_inv_jigsaw(name.clone(), gid)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    fn set_rapidity_axis(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        axis: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let ax = extract_vec3_cartesian(axis, "axis")?;
        self.inner
            .set_rapidity_axis(jid, ax)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    #[pyo3(signature = (name, group, n_pairs = 2))]
    fn add_min_masses_sq_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_pairs: usize,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_min_masses_sq_inv_jigsaw(name.clone(), gid, n_pairs)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    fn add_contra_boost_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_contra_boost_inv_jigsaw(name.clone(), gid)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    #[pyo3(signature = (name, group, n_cb = 2))]
    fn add_combined_cb_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_cb: usize,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_combined_cb_inv_jigsaw(name.clone(), gid, n_cb)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    #[pyo3(signature = (name, group, n_pairs = 2))]
    fn add_min_mass_diff_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_pairs: usize,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_min_mass_diff_inv_jigsaw(name.clone(), gid, n_pairs)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    fn add_max_prob_bw_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        pole_masses: Vec<f64>,
        widths: Vec<f64>,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_max_prob_bw_inv_jigsaw(name.clone(), gid, pole_masses, widths)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    #[pyo3(signature = (name, group, n_comb = 2, n_mass = 2))]
    fn add_min_masses_sq_comb_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_comb: usize,
        n_mass: usize,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_min_masses_sq_comb_jigsaw(name.clone(), gid, n_comb, n_mass)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    fn add_min_masses_comb_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_min_masses_comb_jigsaw(name.clone(), gid)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    fn add_min_mass_chi2_comb_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_comb: usize,
        n_mass: usize,
        pole_masses: Vec<f64>,
        sigmas: Vec<f64>,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_min_mass_chi2_comb_jigsaw(name.clone(), gid, n_comb, n_mass, pole_masses, sigmas)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    #[pyo3(signature = (name, group, n_comb = 2, n_mass = 2))]
    fn add_min_mass_diff_comb_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_comb: usize,
        n_mass: usize,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_min_mass_diff_comb_jigsaw(name.clone(), gid, n_comb, n_mass)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    fn add_max_prob_bw_comb_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_comb: usize,
        n_mass: usize,
        pole_masses: Vec<f64>,
        widths: Vec<f64>,
    ) -> PyResult<usize> {
        let gid = self.resolve_group(group, "group")?;
        let jid = self
            .inner
            .add_max_prob_bw_comb_jigsaw(name.clone(), gid, n_comb, n_mass, pole_masses, widths)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        name,
        group,
        n_invisible,
        n_visible,
        solve,
        *,
        minimum_mass = None,
        uses_mass_frames = false,
        depends_on_child_minimum_masses = false
    ))]
    fn add_invisible_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_invisible: usize,
        n_visible: usize,
        solve: &Bound<'_, PyAny>,
        minimum_mass: Option<&Bound<'_, PyAny>>,
        uses_mass_frames: bool,
        depends_on_child_minimum_masses: bool,
    ) -> PyResult<usize> {
        if !solve.is_callable() {
            return Err(PyTypeError::new_err("solve must be callable"));
        }
        if let Some(mm) = minimum_mass {
            if !mm.is_callable() {
                return Err(PyTypeError::new_err("minimum_mass must be callable"));
            }
        }
        let gid = self.resolve_group(group, "group")?;
        let adapter = PyInvisibleRuleAdapter {
            name: name.clone(),
            n_invisible,
            n_visible,
            uses_mass_frames,
            depends_on_child_minimum_masses,
            solve_fn: solve.clone().unbind(),
            min_mass_fn: minimum_mass.map(|m| m.clone().unbind()),
        };
        let jid = self
            .inner
            .add_invisible_jigsaw(name.clone(), gid, adapter)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (name, group, n_partitions, n_objects, evaluate = None, *, solve = None))]
    fn add_combinatoric_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_partitions: usize,
        n_objects: usize,
        evaluate: Option<&Bound<'_, PyAny>>,
        solve: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        if evaluate.is_none() && solve.is_none() {
            return Err(rjr_value_err(
                "add_combinatoric_jigsaw requires at least one of `evaluate` or `solve`",
            ));
        }
        if let Some(ev) = evaluate {
            if !ev.is_callable() {
                return Err(PyTypeError::new_err("evaluate must be callable"));
            }
        }
        if let Some(sv) = solve {
            if !sv.is_callable() {
                return Err(PyTypeError::new_err("solve must be callable"));
            }
        }
        let gid = self.resolve_group(group, "group")?;
        let adapter = PyCombinatoricRuleAdapter {
            name: name.clone(),
            n_partitions,
            n_objects,
            evaluate_fn: evaluate.map(|e| e.clone().unbind()),
            solve_fn: solve.map(|s| s.clone().unbind()),
        };
        let jid = self
            .inner
            .add_combinatoric_jigsaw(name.clone(), gid, adapter)
            .map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jid.0)
    }

    fn add_inv_visible_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .add_inv_visible_frame(jid, fid, slot)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn add_inv_dependency_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .add_inv_dependency_frame(jid, fid, slot)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn add_inv_mass_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .add_inv_mass_frame(jid, fid, slot)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn add_inv_invisible_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .add_inv_invisible_frame(jid, fid, slot)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn add_comb_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .add_comb_frame(jid, fid, slot)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn add_object_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .add_object_frame(jid, fid, slot)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn add_min_masses_comb_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .add_min_masses_comb_frame(jid, fid, slot)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    #[pyo3(signature = (jigsaw, transverse = true, axis = None))]
    fn set_jigsaw_transverse(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        transverse: bool,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let ax = match axis {
            Some(a) => extract_vec3_cartesian(a, "axis")?,
            None => Vec3::Z_AXIS,
        };
        self.inner
            .set_jigsaw_transverse(jid, transverse, ax)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn set_comb_charge(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        slot: usize,
        charge: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let q = extract_charge(charge, "charge")?;
        self.inner
            .set_comb_charge(jid, slot, q)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn set_object_charge(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        slot: usize,
        charge: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let q = extract_charge(charge, "charge")?;
        self.inner
            .set_object_charge(jid, slot, q)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn set_comb_required_tags(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        slot: usize,
        required_tags: u64,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        self.inner
            .set_comb_required_tags(jid, slot, required_tags)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn set_comb_forbidden_tags(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        slot: usize,
        forbidden_tags: u64,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        self.inner
            .set_comb_forbidden_tags(jid, slot, forbidden_tags)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    #[pyo3(signature = (jigsaw, mode, *, beam_width = 64))]
    fn set_comb_search_mode(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        mode: &str,
        beam_width: usize,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let sm = match mode {
            "exhaustive" => CombinatoricSearchMode::Exhaustive,
            "beam" => CombinatoricSearchMode::Beam { width: beam_width },
            other => {
                return Err(rjr_value_err(format!(
                    "mode must be 'exhaustive' or 'beam', got {other:?}"
                )));
            }
        };
        self.inner
            .set_comb_search_mode(jid, sm)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn build(&self) -> PyResult<PyLabTree> {
        let tree = self.inner.clone().build().map_err(rjr_err_to_py)?;
        Ok(PyLabTree { inner: tree })
    }

    fn __repr__(&self) -> String {
        format!(
            "TreeBuilder(frames={}, groups={}, jigsaws={})",
            self.frame_names.len(),
            self.group_names.len(),
            self.jigsaw_names.len(),
        )
    }
}

// ============================================================================
// EngineTrace
// ============================================================================

/// Complete execution trace of a general [`LabTree`] solve.
#[pyclass(module = "hep_rjr._hep_rjr", name = "EngineTrace", frozen)]
#[derive(Debug, Clone)]
pub struct PyEngineTrace {
    inner: EngineTrace,
}

#[pymethods]
impl PyEngineTrace {
    #[getter]
    fn execution_order(&self) -> Vec<usize> {
        self.inner.execution_order.iter().map(|j| j.0).collect()
    }

    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.frames.len()
    }

    #[getter]
    fn n_combinatoric_jigsaws(&self) -> usize {
        self.inner.combinatoric_jigsaws.len()
    }

    #[getter]
    fn n_invisible_jigsaws(&self) -> usize {
        self.inner.invisible_jigsaws.len()
    }

    #[pyo3(signature = (pretty = false))]
    fn to_json(&self, pretty: bool) -> PyResult<String> {
        let res = if pretty {
            self.inner.to_json_pretty()
        } else {
            self.inner.to_json_string()
        };
        res.map_err(rjr_err_to_py)
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let s = self.inner.to_json_string().map_err(rjr_err_to_py)?;
        json_str_to_py(py, &s)
    }

    fn __repr__(&self) -> String {
        format!(
            "EngineTrace(frames={}, comb_jigsaws={}, inv_jigsaws={})",
            self.inner.frames.len(),
            self.inner.combinatoric_jigsaws.len(),
            self.inner.invisible_jigsaws.len(),
        )
    }
}

// ============================================================================
// SolvedTree
// ============================================================================

/// Result of analyzing one event with a [`LabTree`], supporting arbitrary-frame LCA
/// four-vector queries, transverse projections, decay angles, edge boosts, and assignments.
#[pyclass(module = "hep_rjr._hep_rjr", name = "SolvedTree", frozen)]
#[derive(Debug, Clone)]
pub struct PySolvedTree {
    inner: SolvedTree,
    group_names: Vec<String>,
}

impl PySolvedTree {
    #[inline]
    pub(crate) fn inner(&self) -> &SolvedTree {
        &self.inner
    }

    pub(crate) fn resolve_frame(
        &self,
        obj: &Bound<'_, PyAny>,
        arg_name: &str,
    ) -> PyResult<FrameId> {
        if let Ok(name) = obj.extract::<String>() {
            self.inner
                .frame_by_name(&name)
                .ok_or_else(|| unknown_id_err(format!("{arg_name}: unknown frame name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(FrameId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int frame ID or str frame name"
            )))
        }
    }

    pub(crate) fn resolve_group(
        &self,
        obj: &Bound<'_, PyAny>,
        arg_name: &str,
    ) -> PyResult<GroupId> {
        if let Ok(name) = obj.extract::<String>() {
            self.group_names
                .iter()
                .position(|n| n == &name)
                .map(GroupId)
                .ok_or_else(|| unknown_id_err(format!("{arg_name}: unknown group name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(GroupId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int group ID or str group name"
            )))
        }
    }
}

#[pymethods]
impl PySolvedTree {
    #[getter]
    fn lab_frame(&self) -> usize {
        self.inner.lab_frame().0
    }

    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.frames().len()
    }

    fn frame_names(&self) -> Vec<String> {
        self.inner.frames().iter().map(|f| f.name.clone()).collect()
    }

    fn frame_by_name(&self, name: &str) -> Option<usize> {
        self.inner.frame_by_name(name).map(|f| f.0)
    }

    fn to_dot(&self) -> String {
        self.inner.to_dot()
    }

    fn four_vector(&self, frame: &Bound<'_, PyAny>) -> PyResult<PyFourVector> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .four_vector(fid)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
    }

    fn four_vector_in(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
    ) -> PyResult<PyFourVector> {
        let fid = self.resolve_frame(frame, "frame")?;
        let rfid = self.resolve_frame(ref_frame, "ref_frame")?;
        self.inner
            .four_vector_in(fid, rfid)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (p, from_frame, to_frame, *, cartesian = true))]
    fn boost_four_vector(
        &self,
        p: &Bound<'_, PyAny>,
        from_frame: &Bound<'_, PyAny>,
        to_frame: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<PyFourVector> {
        let fv = extract_four_vector(p, cartesian, "p")?;
        let ff = self.resolve_frame(from_frame, "from_frame")?;
        let tf = self.resolve_frame(to_frame, "to_frame")?;
        self.inner
            .boost_four_vector(fv, ff, tf)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, ref_frame = None))]
    fn visible_four_vector(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyFourVector> {
        let fid = self.resolve_frame(frame, "frame")?;
        let res = match ref_frame {
            Some(rf) => {
                let rfid = self.resolve_frame(rf, "ref_frame")?;
                self.inner.visible_four_vector_in(fid, rfid)
            }
            None => self.inner.visible_four_vector(fid),
        };
        res.map(PyFourVector::from).map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, ref_frame = None))]
    fn invisible_four_vector(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyFourVector> {
        let fid = self.resolve_frame(frame, "frame")?;
        let res = match ref_frame {
            Some(rf) => {
                let rfid = self.resolve_frame(rf, "ref_frame")?;
                self.inner.invisible_four_vector_in(fid, rfid)
            }
            None => self.inner.invisible_four_vector(fid),
        };
        res.map(PyFourVector::from).map_err(rjr_err_to_py)
    }

    fn mass(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner.mass(fid).map_err(rjr_err_to_py)
    }

    fn charge(&self, frame: &Bound<'_, PyAny>) -> PyResult<PyCharge> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .charge(fid)
            .map(PyCharge::from)
            .map_err(rjr_err_to_py)
    }

    fn energy_in(&self, frame: &Bound<'_, PyAny>, ref_frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let rfid = self.resolve_frame(ref_frame, "ref_frame")?;
        self.inner.energy_in(fid, rfid).map_err(rjr_err_to_py)
    }

    fn momentum_in(&self, frame: &Bound<'_, PyAny>, ref_frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let rfid = self.resolve_frame(ref_frame, "ref_frame")?;
        self.inner.momentum_in(fid, rfid).map_err(rjr_err_to_py)
    }

    fn boost_in_parent(&self, frame: &Bound<'_, PyAny>) -> PyResult<PyVec3> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .boost_in_parent(fid)
            .map(PyVec3::from)
            .map_err(rjr_err_to_py)
    }

    fn gamma_in_parent(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner.gamma_in_parent(fid).map_err(rjr_err_to_py)
    }

    fn edge_boost(&self, frame: &Bound<'_, PyAny>) -> PyResult<(PyVec3, f64)> {
        let fid = self.resolve_frame(frame, "frame")?;
        let (b, g) = self.inner.edge_boost(fid).map_err(rjr_err_to_py)?;
        Ok((PyVec3::from(b), g))
    }

    #[pyo3(signature = (frame, ref_frame, axis_frame = None, axis = None))]
    fn transverse_four_vector(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
        axis_frame: Option<&Bound<'_, PyAny>>,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyFourVector> {
        let fid = self.resolve_frame(frame, "frame")?;
        let rfid = self.resolve_frame(ref_frame, "ref_frame")?;
        let afid = match axis_frame {
            Some(af) => self.resolve_frame(af, "axis_frame")?,
            None => self.inner.lab_frame(),
        };
        let ax = match axis {
            Some(a) => extract_vec3_cartesian(a, "axis")?,
            None => Vec3::Z_AXIS,
        };
        self.inner
            .transverse_four_vector(fid, rfid, afid, ax)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, ref_frame, axis_frame = None, axis = None))]
    fn transverse_mass(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
        axis_frame: Option<&Bound<'_, PyAny>>,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let rfid = self.resolve_frame(ref_frame, "ref_frame")?;
        let afid = match axis_frame {
            Some(af) => self.resolve_frame(af, "axis_frame")?,
            None => self.inner.lab_frame(),
        };
        let ax = match axis {
            Some(a) => extract_vec3_cartesian(a, "axis")?,
            None => Vec3::Z_AXIS,
        };
        self.inner
            .transverse_mass(fid, rfid, afid, ax)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, ref_frame, axis_frame = None, axis = None))]
    fn transverse_momentum(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
        axis_frame: Option<&Bound<'_, PyAny>>,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let rfid = self.resolve_frame(ref_frame, "ref_frame")?;
        let afid = match axis_frame {
            Some(af) => self.resolve_frame(af, "axis_frame")?,
            None => self.inner.lab_frame(),
        };
        let ax = match axis {
            Some(a) => extract_vec3_cartesian(a, "axis")?,
            None => Vec3::Z_AXIS,
        };
        self.inner
            .transverse_momentum(fid, rfid, afid, ax)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, child = None, lab_axis = None))]
    fn cos_decay_angle(
        &self,
        frame: &Bound<'_, PyAny>,
        child: Option<&Bound<'_, PyAny>>,
        lab_axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let cid = match child {
            Some(c) => Some(self.resolve_frame(c, "child")?),
            None => None,
        };
        let res = match lab_axis {
            Some(ax) => {
                let v = extract_vec3_cartesian(ax, "lab_axis")?;
                self.inner.cos_decay_angle_with_axis(fid, cid, v)
            }
            None => self.inner.cos_decay_angle(fid, cid),
        };
        res.map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, child = None, lab_axis = None))]
    fn decay_plane_normal(
        &self,
        frame: &Bound<'_, PyAny>,
        child: Option<&Bound<'_, PyAny>>,
        lab_axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVec3> {
        let fid = self.resolve_frame(frame, "frame")?;
        let cid = match child {
            Some(c) => Some(self.resolve_frame(c, "child")?),
            None => None,
        };
        let ax = match lab_axis {
            Some(a) => extract_vec3_cartesian(a, "lab_axis")?,
            None => Vec3::Z_AXIS,
        };
        self.inner
            .decay_plane_normal(fid, cid, ax)
            .map(PyVec3::from)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, other, lab_axis = None))]
    fn delta_phi_decay_planes(
        &self,
        frame: &Bound<'_, PyAny>,
        other: &Bound<'_, PyAny>,
        lab_axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let oid = self.resolve_frame(other, "other")?;
        let ax = match lab_axis {
            Some(a) => extract_vec3_cartesian(a, "lab_axis")?,
            None => Vec3::Z_AXIS,
        };
        self.inner
            .delta_phi_decay_planes(fid, oid, ax)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_decay_angle(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let ax = match axis {
            Some(a) => extract_vec3_cartesian(a, "axis")?,
            None => Vec3::Z_AXIS,
        };
        let rfid = match ref_frame {
            Some(rf) => self.resolve_frame(rf, "ref_frame")?,
            None => self.inner.lab_frame(),
        };
        self.inner
            .delta_phi_decay_angle(fid, ax, rfid)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_boost_visible(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let ax = match axis {
            Some(a) => extract_vec3_cartesian(a, "axis")?,
            None => Vec3::Z_AXIS,
        };
        let rfid = match ref_frame {
            Some(rf) => self.resolve_frame(rf, "ref_frame")?,
            None => self.inner.lab_frame(),
        };
        self.inner
            .delta_phi_boost_visible(fid, ax, rfid)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_decay_visible(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let ax = match axis {
            Some(a) => extract_vec3_cartesian(a, "axis")?,
            None => Vec3::Z_AXIS,
        };
        let rfid = match ref_frame {
            Some(rf) => self.resolve_frame(rf, "ref_frame")?,
            None => self.inner.lab_frame(),
        };
        self.inner
            .delta_phi_decay_visible(fid, ax, rfid)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_visible(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let ax = match axis {
            Some(a) => extract_vec3_cartesian(a, "axis")?,
            None => Vec3::Z_AXIS,
        };
        let rfid = match ref_frame {
            Some(rf) => self.resolve_frame(rf, "ref_frame")?,
            None => self.inner.lab_frame(),
        };
        self.inner
            .delta_phi_visible(fid, ax, rfid)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_invisible(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        let ax = match axis {
            Some(a) => extract_vec3_cartesian(a, "axis")?,
            None => Vec3::Z_AXIS,
        };
        let rfid = match ref_frame {
            Some(rf) => self.resolve_frame(rf, "ref_frame")?,
            None => self.inner.lab_frame(),
        };
        self.inner
            .delta_phi_invisible(fid, ax, rfid)
            .map_err(rjr_err_to_py)
    }

    fn visible_shape(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner.visible_shape(fid).map_err(rjr_err_to_py)
    }

    fn sum_visible_momentum(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner.sum_visible_momentum(fid).map_err(rjr_err_to_py)
    }

    fn sum_invisible_momentum(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .sum_invisible_momentum(fid)
            .map_err(rjr_err_to_py)
    }

    fn depth(&self, frame: &Bound<'_, PyAny>) -> PyResult<usize> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner.depth(fid).map_err(rjr_err_to_py)
    }

    fn frame_depth(
        &self,
        ancestor: &Bound<'_, PyAny>,
        descendant: &Bound<'_, PyAny>,
    ) -> PyResult<Option<usize>> {
        let aid = self.resolve_frame(ancestor, "ancestor")?;
        let did = self.resolve_frame(descendant, "descendant")?;
        self.inner.frame_depth(aid, did).map_err(rjr_err_to_py)
    }

    fn frame_at_depth(
        &self,
        ancestor: &Bound<'_, PyAny>,
        depth: usize,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Option<usize>> {
        let aid = self.resolve_frame(ancestor, "ancestor")?;
        let tid = self.resolve_frame(target, "target")?;
        self.inner
            .frame_at_depth(aid, depth, tid)
            .map(|o| o.map(|f| f.0))
            .map_err(rjr_err_to_py)
    }

    fn sibling_frame(&self, frame: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .sibling_frame(fid)
            .map(|o| o.map(|f| f.0))
            .map_err(rjr_err_to_py)
    }

    fn descendant_frames(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .descendant_frames(fid)
            .map(|v| v.into_iter().map(|f| f.0).collect())
            .map_err(rjr_err_to_py)
    }

    fn visible_descendants(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .visible_descendants(fid)
            .map(|v| v.into_iter().map(|f| f.0).collect())
            .map_err(rjr_err_to_py)
    }

    fn invisible_descendants(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .invisible_descendants(fid)
            .map(|v| v.into_iter().map(|f| f.0).collect())
            .map_err(rjr_err_to_py)
    }

    fn frame_elements(
        &self,
        group: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let gid = self.resolve_group(group, "group")?;
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner.frame_elements(gid, fid).map_err(rjr_err_to_py)
    }

    fn element_frame(
        &self,
        group: &Bound<'_, PyAny>,
        element_index: usize,
    ) -> PyResult<Option<usize>> {
        let gid = self.resolve_group(group, "group")?;
        self.inner
            .element_frame(gid, element_index)
            .map(|o| o.map(|f| f.0))
            .map_err(rjr_err_to_py)
    }

    fn assembled_element_frame(
        &self,
        sa_frame: &Bound<'_, PyAny>,
        group: &Bound<'_, PyAny>,
        element_index: usize,
    ) -> PyResult<Option<usize>> {
        let sid = self.resolve_frame(sa_frame, "sa_frame")?;
        let gid = self.resolve_group(group, "group")?;
        self.inner
            .assembled_element_frame(sid, gid, element_index)
            .map(|o| o.map(|f| f.0))
            .map_err(rjr_err_to_py)
    }

    fn frame_info<'py>(
        &self,
        py: Python<'py>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fid = self.resolve_frame(frame, "frame")?;
        let sf = self.inner.frame(fid).map_err(rjr_err_to_py)?;
        let p_in_lab = self.inner.four_vector(fid).map_err(rjr_err_to_py)?;
        let (boost, gamma) = self.inner.edge_boost(fid).map_err(rjr_err_to_py)?;
        let d = PyDict::new(py);
        d.set_item("id", sf.id.0)?;
        d.set_item("name", &sf.name)?;
        d.set_item("title", &sf.title)?;
        d.set_item("kind", frame_kind_str(sf.kind))?;
        d.set_item("parent", sf.parent.map(|p| p.0))?;
        let children: Vec<usize> = sf.children.iter().map(|c| c.0).collect();
        d.set_item("children", children)?;
        d.set_item("is_generated", sf.is_generated)?;
        d.set_item("charge", PyCharge::from(sf.charge))?;
        d.set_item("mass", sf.p_in_prod.m())?;
        d.set_item("p_in_prod", PyFourVector::from(sf.p_in_prod))?;
        d.set_item("p_in_lab", PyFourVector::from(p_in_lab))?;
        d.set_item("boost_from_parent", PyVec3::from(boost))?;
        d.set_item("gamma_from_parent", gamma)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!("SolvedTree(n_frames={})", self.inner.frames().len())
    }
}

// ============================================================================
// Batch observable specifications for LabTree.analyze_batch
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum BatchObs {
    Mass(FrameId),
    Pt(FrameId),
    Eta(FrameId),
    Phi(FrameId),
    P(FrameId),
    Energy(FrameId),
    Px(FrameId),
    Py(FrameId),
    Pz(FrameId),
    Mt(FrameId),
    Rapidity(FrameId),
    Beta(FrameId),
    GammaInParent(FrameId),
    BetaInParent(FrameId),
    CosDecayAngle(FrameId, Option<FrameId>),
    DeltaPhiDecayAngle(FrameId, FrameId),
    DeltaPhiBoostVisible(FrameId, FrameId),
    DeltaPhiDecayVisible(FrameId, FrameId),
    DeltaPhiVisible(FrameId, FrameId),
    DeltaPhiInvisible(FrameId, FrameId),
    DeltaPhiDecayPlanes(FrameId, FrameId),
    VisibleShape(FrameId),
    SumVisibleMomentum(FrameId),
    SumInvisibleMomentum(FrameId),
    EnergyIn(FrameId, FrameId),
    MomentumIn(FrameId, FrameId),
    TransverseMass(FrameId, FrameId),
    TransverseMomentum(FrameId, FrameId),
    Charge(FrameId),
}

impl BatchObs {
    #[inline]
    fn eval(self, solved: &SolvedTree) -> Result<f64, RjrError> {
        let lab = solved.lab_frame();
        match self {
            Self::Mass(f) => solved.mass(f),
            Self::Pt(f) => Ok(solved.four_vector(f)?.pt()),
            Self::Eta(f) => Ok(solved.four_vector(f)?.eta()),
            Self::Phi(f) => Ok(solved.four_vector(f)?.phi()),
            Self::P(f) => Ok(solved.four_vector(f)?.p()),
            Self::Energy(f) => Ok(solved.four_vector(f)?.e),
            Self::Px(f) => Ok(solved.four_vector(f)?.px),
            Self::Py(f) => Ok(solved.four_vector(f)?.py),
            Self::Pz(f) => Ok(solved.four_vector(f)?.pz),
            Self::Mt(f) => Ok(solved.four_vector(f)?.mt()),
            Self::Rapidity(f) => Ok(solved.four_vector(f)?.rapidity()),
            Self::Beta(f) => Ok(solved.four_vector(f)?.beta()),
            Self::GammaInParent(f) => solved.gamma_in_parent(f),
            Self::BetaInParent(f) => Ok(solved.boost_in_parent(f)?.mag()),
            Self::CosDecayAngle(f, c) => solved.cos_decay_angle(f, c),
            Self::DeltaPhiDecayAngle(f, r) => solved.delta_phi_decay_angle(f, Vec3::Z_AXIS, r),
            Self::DeltaPhiBoostVisible(f, r) => solved.delta_phi_boost_visible(f, Vec3::Z_AXIS, r),
            Self::DeltaPhiDecayVisible(f, r) => solved.delta_phi_decay_visible(f, Vec3::Z_AXIS, r),
            Self::DeltaPhiVisible(f, r) => solved.delta_phi_visible(f, Vec3::Z_AXIS, r),
            Self::DeltaPhiInvisible(f, r) => solved.delta_phi_invisible(f, Vec3::Z_AXIS, r),
            Self::DeltaPhiDecayPlanes(f, o) => solved.delta_phi_decay_planes(f, o, Vec3::Z_AXIS),
            Self::VisibleShape(f) => solved.visible_shape(f),
            Self::SumVisibleMomentum(f) => solved.sum_visible_momentum(f),
            Self::SumInvisibleMomentum(f) => solved.sum_invisible_momentum(f),
            Self::EnergyIn(f, r) => solved.energy_in(f, r),
            Self::MomentumIn(f, r) => solved.momentum_in(f, r),
            Self::TransverseMass(f, r) => solved.transverse_mass(f, r, lab, Vec3::Z_AXIS),
            Self::TransverseMomentum(f, r) => solved.transverse_momentum(f, r, lab, Vec3::Z_AXIS),
            Self::Charge(f) => Ok(solved.charge(f)?.as_f64()),
        }
    }
}

struct VisColInput<'py> {
    fid: FrameId,
    c0: FloatInput<'py>,
    c1: FloatInput<'py>,
    c2: FloatInput<'py>,
    c3: FloatInput<'py>,
}

#[derive(Clone, Copy)]
struct VisColSlice<'a> {
    fid: FrameId,
    c0: FloatSlice<'a>,
    c1: FloatSlice<'a>,
    c2: FloatSlice<'a>,
    c3: FloatSlice<'a>,
}

struct CombColInput<'py> {
    gid: GroupId,
    off: Slice1<'py, usize>,
    c0: FloatInput<'py>,
    c1: FloatInput<'py>,
    c2: FloatInput<'py>,
    c3: FloatInput<'py>,
}

#[derive(Clone, Copy)]
struct CombColSlice<'a> {
    gid: GroupId,
    off: &'a [usize],
    c0: FloatSlice<'a>,
    c1: FloatSlice<'a>,
    c2: FloatSlice<'a>,
    c3: FloatSlice<'a>,
}

struct InvMetColInput<'py> {
    gid: GroupId,
    m0: FloatInput<'py>,
    m1: FloatInput<'py>,
}

#[derive(Clone, Copy)]
struct InvMetColSlice<'a> {
    gid: GroupId,
    m0: FloatSlice<'a>,
    m1: FloatSlice<'a>,
}

struct InvFvColInput<'py> {
    gid: GroupId,
    c0: FloatInput<'py>,
    c1: FloatInput<'py>,
    c2: FloatInput<'py>,
    c3: FloatInput<'py>,
}

#[derive(Clone, Copy)]
struct InvFvColSlice<'a> {
    gid: GroupId,
    c0: FloatSlice<'a>,
    c1: FloatSlice<'a>,
    c2: FloatSlice<'a>,
    c3: FloatSlice<'a>,
}

// ============================================================================
// LabTree
// ============================================================================

/// Validated, immutable general RJR decay tree ready to analyze arbitrary events.
#[pyclass(module = "hep_rjr._hep_rjr", name = "LabTree", frozen)]
#[derive(Debug, Clone)]
pub struct PyLabTree {
    inner: LabTree,
}

impl PyLabTree {
    pub(crate) fn resolve_frame(
        &self,
        obj: &Bound<'_, PyAny>,
        arg_name: &str,
    ) -> PyResult<FrameId> {
        if let Ok(name) = obj.extract::<String>() {
            self.inner
                .frame_by_name(&name)
                .ok_or_else(|| unknown_id_err(format!("{arg_name}: unknown frame name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(FrameId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int frame ID or str frame name"
            )))
        }
    }

    pub(crate) fn resolve_group(
        &self,
        obj: &Bound<'_, PyAny>,
        arg_name: &str,
    ) -> PyResult<GroupId> {
        if let Ok(name) = obj.extract::<String>() {
            self.inner
                .group_by_name(&name)
                .ok_or_else(|| unknown_id_err(format!("{arg_name}: unknown group name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(GroupId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int group ID or str group name"
            )))
        }
    }

    fn resolve_jigsaw(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<JigsawId> {
        if let Ok(name) = obj.extract::<String>() {
            self.inner
                .jigsaw_by_name(&name)
                .ok_or_else(|| unknown_id_err(format!("{arg_name}: unknown jigsaw name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(JigsawId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int jigsaw ID or str jigsaw name"
            )))
        }
    }

    fn group_names_vec(&self) -> Vec<String> {
        self.inner
            .groups()
            .iter()
            .map(|g| g.name().to_owned())
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_event_arg(
        &self,
        visible: Option<&Bound<'_, PyAny>>,
        combinatoric: Option<&Bound<'_, PyAny>>,
        invisible_met: Option<&Bound<'_, PyAny>>,
        invisible_four_vector: Option<&Bound<'_, PyAny>>,
        invisible_mass: Option<&Bound<'_, PyAny>>,
        combinatoric_charges: Option<&Bound<'_, PyAny>>,
        combinatoric_tags: Option<&Bound<'_, PyAny>>,
        visible_charges: Option<&Bound<'_, PyAny>>,
        event: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
    ) -> PyResult<EventData> {
        // Support `tree.analyze(event_data)` positionally OR `tree.analyze(event=event_data)`.
        let ev_obj = if let Some(ev) = event {
            if visible.is_some()
                || combinatoric.is_some()
                || invisible_met.is_some()
                || invisible_four_vector.is_some()
                || invisible_mass.is_some()
                || combinatoric_charges.is_some()
                || combinatoric_tags.is_some()
                || visible_charges.is_some()
            {
                return Err(rjr_value_err(
                    "cannot pass both `event` and individual mapping arguments",
                ));
            }
            Some(ev)
        } else if let Some(vis) = visible {
            if vis.is_instance_of::<PyEventData>() {
                if combinatoric.is_some()
                    || invisible_met.is_some()
                    || invisible_four_vector.is_some()
                    || invisible_mass.is_some()
                    || combinatoric_charges.is_some()
                    || combinatoric_tags.is_some()
                    || visible_charges.is_some()
                {
                    return Err(rjr_value_err(
                        "cannot combine positional EventData with mapping arguments",
                    ));
                }
                Some(vis)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(ev) = ev_obj {
            let py_ev = ev.extract::<PyRef<'_, PyEventData>>()?;
            return py_ev.resolve_for_tree(&self.inner);
        }

        self.build_event_data(
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            invisible_mass,
            combinatoric_charges,
            combinatoric_tags,
            visible_charges,
            cartesian,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_event_data(
        &self,
        visible: Option<&Bound<'_, PyAny>>,
        combinatoric: Option<&Bound<'_, PyAny>>,
        invisible_met: Option<&Bound<'_, PyAny>>,
        invisible_four_vector: Option<&Bound<'_, PyAny>>,
        invisible_mass: Option<&Bound<'_, PyAny>>,
        combinatoric_charges: Option<&Bound<'_, PyAny>>,
        combinatoric_tags: Option<&Bound<'_, PyAny>>,
        visible_charges: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
    ) -> PyResult<EventData> {
        let mut ev = EventData::new();

        // Resolve ALL visible_charges keys to FrameId up front so name/ID mismatches
        // never silently drop charges and orphan charges raise RjrValueError.
        let mut v_charges: HashMap<FrameId, Charge> = HashMap::new();
        if let Some(vc_obj) = visible_charges {
            for (k, v) in iter_mapping_items(vc_obj, "visible_charges")? {
                let fid = self.resolve_frame(&k, "visible_charges key")?;
                let q = extract_charge(&v, "visible_charges value")?;
                v_charges.insert(fid, q);
            }
        }

        if let Some(vis_obj) = visible {
            for (k, v) in iter_mapping_items(vis_obj, "visible")? {
                let fid = self.resolve_frame(&k, "visible key")?;
                let fv = extract_four_vector(&v, cartesian, "visible value")?;
                if let Some(q) = v_charges.remove(&fid) {
                    ev.set_visible_with_charge(fid, fv, q);
                } else {
                    ev.set_visible(fid, fv);
                }
            }
        }

        if let Some((&fid, _)) = v_charges.iter().min_by_key(|(f, _)| f.0) {
            let fname = self
                .inner
                .frame(fid)
                .map_or_else(|_| fid.to_string(), |f| f.name().to_owned());
            return Err(rjr_value_err(format!(
                "charge given for frame {fid} ({fname:?}) with no visible input"
            )));
        }

        // Resolve ALL combinatoric_charges & combinatoric_tags keys to GroupId up front.
        let mut c_charges: HashMap<GroupId, Vec<Charge>> = HashMap::new();
        if let Some(cc_obj) = combinatoric_charges {
            for (k, v) in iter_mapping_items(cc_obj, "combinatoric_charges")? {
                let gid = self.resolve_group(&k, "combinatoric_charges key")?;
                let qs = extract_charges_seq(&v, "combinatoric_charges value")?;
                c_charges.insert(gid, qs);
            }
        }

        let mut c_tags: HashMap<GroupId, Vec<u64>> = HashMap::new();
        if let Some(ct_obj) = combinatoric_tags {
            for (k, v) in iter_mapping_items(ct_obj, "combinatoric_tags")? {
                let gid = self.resolve_group(&k, "combinatoric_tags key")?;
                let ts = extract_u64_seq(&v, "combinatoric_tags value")?;
                c_tags.insert(gid, ts);
            }
        }

        if let Some(comb_obj) = combinatoric {
            for (k, v) in iter_mapping_items(comb_obj, "combinatoric")? {
                let gid = self.resolve_group(&k, "combinatoric key")?;
                let vecs = extract_four_vectors(&v, cartesian, "combinatoric value")?;
                let qs = c_charges.remove(&gid);
                let ts = c_tags.remove(&gid);
                if let Some(ref qv) = qs {
                    if qv.len() != vecs.len() {
                        return Err(rjr_value_err(format!(
                            "combinatoric_charges length ({}) does not match vectors length ({})",
                            qv.len(),
                            vecs.len()
                        )));
                    }
                }
                if let Some(ref tv) = ts {
                    if tv.len() != vecs.len() {
                        return Err(rjr_value_err(format!(
                            "combinatoric_tags length ({}) does not match vectors length ({})",
                            tv.len(),
                            vecs.len()
                        )));
                    }
                }
                if qs.is_some() || ts.is_some() {
                    let mut objs = Vec::with_capacity(vecs.len());
                    for (i, fv) in vecs.into_iter().enumerate() {
                        let q = qs.as_ref().map_or(Charge::ZERO, |v| v[i]);
                        let t = ts.as_ref().map_or(0, |v| v[i]);
                        objs.push(CombinatoricObject::with_charge_and_tags(fv, q, t));
                    }
                    ev.set_combinatoric_objects(gid, &objs);
                } else {
                    ev.set_combinatoric(gid, &vecs);
                }
            }
        }

        if let Some((&gid, _)) = c_charges.iter().min_by_key(|(g, _)| g.0) {
            return Err(rjr_value_err(format!(
                "combinatoric_charges given for group {gid} with no combinatoric input"
            )));
        }
        if let Some((&gid, _)) = c_tags.iter().min_by_key(|(g, _)| g.0) {
            return Err(rjr_value_err(format!(
                "combinatoric_tags given for group {gid} with no combinatoric input"
            )));
        }

        if let Some(inv_met_obj) = invisible_met {
            for (k, v) in iter_mapping_items(inv_met_obj, "invisible_met")? {
                let gid = self.resolve_group(&k, "invisible_met key")?;
                let met = extract_met(&v, cartesian, "invisible_met value")?;
                ev.set_invisible_met(gid, met);
            }
        }

        if let Some(inv_fv_obj) = invisible_four_vector {
            for (k, v) in iter_mapping_items(inv_fv_obj, "invisible_four_vector")? {
                let gid = self.resolve_group(&k, "invisible_four_vector key")?;
                let fv = extract_four_vector(&v, cartesian, "invisible_four_vector value")?;
                ev.set_invisible_four_vector(gid, fv);
            }
        }

        if let Some(inv_m_obj) = invisible_mass {
            for (k, v) in iter_mapping_items(inv_m_obj, "invisible_mass")? {
                let gid = self.resolve_group(&k, "invisible_mass key")?;
                let mass = v.extract::<f64>()?;
                ev.set_invisible_mass(gid, mass);
            }
        }

        Ok(ev)
    }

    fn build_event_from_mapping(
        &self,
        obj: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<EventData> {
        let items = iter_mapping_items(obj, "event")?;
        const STRUCTURED_KEYS: &[&str] = &[
            "visible",
            "combinatoric",
            "invisible_met",
            "invisible_four_vector",
            "invisible_mass",
            "visible_charges",
            "combinatoric_charges",
            "combinatoric_tags",
        ];
        let is_structured = items.iter().any(|(k, _)| {
            k.extract::<String>()
                .is_ok_and(|s| STRUCTURED_KEYS.contains(&s.as_str()))
        });
        if is_structured {
            let mut visible = None;
            let mut combinatoric = None;
            let mut invisible_met = None;
            let mut invisible_four_vector = None;
            let mut invisible_mass = None;
            let mut visible_charges = None;
            let mut combinatoric_charges = None;
            let mut combinatoric_tags = None;
            for (k, v) in items {
                let ks = k.extract::<String>().map_err(|_| {
                    PyTypeError::new_err("structured event mapping keys must be str")
                })?;
                match ks.as_str() {
                    "visible" => visible = Some(v),
                    "combinatoric" => combinatoric = Some(v),
                    "invisible_met" => invisible_met = Some(v),
                    "invisible_four_vector" => invisible_four_vector = Some(v),
                    "invisible_mass" => invisible_mass = Some(v),
                    "visible_charges" => visible_charges = Some(v),
                    "combinatoric_charges" => combinatoric_charges = Some(v),
                    "combinatoric_tags" => combinatoric_tags = Some(v),
                    other => {
                        return Err(rjr_value_err(format!(
                            "unknown structured event mapping key {other:?}"
                        )));
                    }
                }
            }
            return self.build_event_data(
                visible.as_ref(),
                combinatoric.as_ref(),
                invisible_met.as_ref(),
                invisible_four_vector.as_ref(),
                invisible_mass.as_ref(),
                combinatoric_charges.as_ref(),
                combinatoric_tags.as_ref(),
                visible_charges.as_ref(),
                cartesian,
            );
        }

        // Direct frame/group mapping: {frame_name: 4vec, comb_group: [4vecs], inv_group: met}
        let mut ev = EventData::new();
        for (k, v) in items {
            if let Ok(name) = k.extract::<String>() {
                if let Some(gid) = self.inner.group_by_name(&name) {
                    let grp = self.inner.group(gid).map_err(rjr_err_to_py)?;
                    match grp {
                        Group::Combinatoric(_) => {
                            let vecs = extract_four_vectors(&v, cartesian, &name)?;
                            ev.set_combinatoric(gid, &vecs);
                        }
                        Group::Invisible(_) => {
                            if let Ok(met) = extract_met(&v, cartesian, &name) {
                                ev.set_invisible_met(gid, met);
                            } else {
                                let fv = extract_four_vector(&v, cartesian, &name)?;
                                ev.set_invisible_four_vector(gid, fv);
                            }
                        }
                    }
                    continue;
                }
                if let Some(fid) = self.inner.frame_by_name(&name) {
                    let fv = extract_four_vector(&v, cartesian, &name)?;
                    ev.set_visible(fid, fv);
                    continue;
                }
                return Err(unknown_id_err(format!(
                    "unknown frame or group name {name:?} in event mapping"
                )));
            }
            return Err(PyTypeError::new_err(
                "direct event mapping keys must be str frame/group names (or use structured dict {'visible': ..., 'combinatoric': ..., 'invisible_met': ...})",
            ));
        }
        Ok(ev)
    }

    fn extract_overrides(&self, overrides: &Bound<'_, PyAny>) -> PyResult<Vec<JigsawOverride>> {
        let mut out = Vec::new();
        if is_mapping(overrides) {
            for (k, v) in iter_mapping_items(overrides, "overrides")? {
                let jid = self.resolve_jigsaw(&k, "overrides key")?;
                let code = v.extract::<usize>()?;
                out.push(JigsawOverride { jigsaw: jid, code });
            }
            return Ok(out);
        }
        for item in overrides.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "overrides: expected Mapping {jigsaw: code} or iterable of (jigsaw, code) tuples",
            )
        })? {
            let item = item?;
            let (j_obj, code): (Bound<'_, PyAny>, usize) = item.extract()?;
            let jid = self.resolve_jigsaw(&j_obj, "override jigsaw")?;
            out.push(JigsawOverride { jigsaw: jid, code });
        }
        Ok(out)
    }

    fn parse_one_observable(
        &self,
        spec: &Bound<'_, PyAny>,
        explicit_name: Option<String>,
    ) -> PyResult<(String, BatchObs)> {
        let mut parts: Vec<Bound<'_, PyAny>> = Vec::new();
        for item in spec.try_iter().map_err(|_| {
            PyTypeError::new_err("observable spec must be a tuple (kind, frame[, ref_frame])")
        })? {
            parts.push(item?);
        }
        if parts.len() < 2 || parts.len() > 3 {
            return Err(rjr_value_err(format!(
                "observable spec must have 2 or 3 items (kind, frame[, ref_frame]), got {}",
                parts.len()
            )));
        }
        let kind = parts[0]
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err("observable kind must be str"))?;
        let fid = self.resolve_frame(&parts[1], "observable frame")?;
        let f_label = self
            .inner
            .frame(fid)
            .map_err(rjr_err_to_py)?
            .name()
            .to_owned();
        let ref_opt = if parts.len() == 3 {
            if parts[2].is_none() {
                None
            } else {
                Some(self.resolve_frame(&parts[2], "observable ref_frame")?)
            }
        } else {
            None
        };
        let r_label = match ref_opt {
            Some(rfid) => Some(
                self.inner
                    .frame(rfid)
                    .map_err(rjr_err_to_py)?
                    .name()
                    .to_owned(),
            ),
            None => None,
        };
        let lab = self.inner.lab_frame();

        let obs = match kind.as_str() {
            "mass" => BatchObs::Mass(fid),
            "pt" => BatchObs::Pt(fid),
            "eta" => BatchObs::Eta(fid),
            "phi" => BatchObs::Phi(fid),
            "p" => BatchObs::P(fid),
            "e" | "energy" => BatchObs::Energy(fid),
            "px" => BatchObs::Px(fid),
            "py" => BatchObs::Py(fid),
            "pz" => BatchObs::Pz(fid),
            "mt" => BatchObs::Mt(fid),
            "rapidity" => BatchObs::Rapidity(fid),
            "beta" => BatchObs::Beta(fid),
            "gamma_in_parent" => BatchObs::GammaInParent(fid),
            "beta_in_parent" => BatchObs::BetaInParent(fid),
            "cos_decay_angle" => BatchObs::CosDecayAngle(fid, ref_opt),
            "delta_phi_decay_angle" => BatchObs::DeltaPhiDecayAngle(fid, ref_opt.unwrap_or(lab)),
            "delta_phi_boost_visible" => {
                BatchObs::DeltaPhiBoostVisible(fid, ref_opt.unwrap_or(lab))
            }
            "delta_phi_decay_visible" => {
                BatchObs::DeltaPhiDecayVisible(fid, ref_opt.unwrap_or(lab))
            }
            "delta_phi_visible" => BatchObs::DeltaPhiVisible(fid, ref_opt.unwrap_or(lab)),
            "delta_phi_invisible" => BatchObs::DeltaPhiInvisible(fid, ref_opt.unwrap_or(lab)),
            "delta_phi_decay_planes" => {
                let oid = ref_opt.ok_or_else(|| {
                    rjr_value_err(
                        "observable 'delta_phi_decay_planes' requires (kind, frame, other)",
                    )
                })?;
                BatchObs::DeltaPhiDecayPlanes(fid, oid)
            }
            "visible_shape" => BatchObs::VisibleShape(fid),
            "sum_visible_momentum" => BatchObs::SumVisibleMomentum(fid),
            "sum_invisible_momentum" => BatchObs::SumInvisibleMomentum(fid),
            "energy_in" => {
                let rfid = ref_opt.ok_or_else(|| {
                    rjr_value_err("observable 'energy_in' requires (kind, frame, ref_frame)")
                })?;
                BatchObs::EnergyIn(fid, rfid)
            }
            "momentum_in" => {
                let rfid = ref_opt.ok_or_else(|| {
                    rjr_value_err("observable 'momentum_in' requires (kind, frame, ref_frame)")
                })?;
                BatchObs::MomentumIn(fid, rfid)
            }
            "transverse_mass" => {
                let rfid = ref_opt.ok_or_else(|| {
                    rjr_value_err("observable 'transverse_mass' requires (kind, frame, ref_frame)")
                })?;
                BatchObs::TransverseMass(fid, rfid)
            }
            "transverse_momentum" => {
                let rfid = ref_opt.ok_or_else(|| {
                    rjr_value_err(
                        "observable 'transverse_momentum' requires (kind, frame, ref_frame)",
                    )
                })?;
                BatchObs::TransverseMomentum(fid, rfid)
            }
            "charge" => BatchObs::Charge(fid),
            other => {
                return Err(rjr_value_err(format!(
                    "unknown observable kind {other:?} in analyze_batch"
                )));
            }
        };

        let col_name = match explicit_name {
            Some(n) => n,
            None => match r_label {
                Some(rl) => format!("{kind}_{f_label}_{rl}"),
                None => format!("{kind}_{f_label}"),
            },
        };
        Ok((col_name, obs))
    }

    fn parse_observables(
        &self,
        observables: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<(String, BatchObs)>> {
        let mut out = Vec::new();
        if is_mapping(observables) {
            for (k, v) in iter_mapping_items(observables, "observables")? {
                let col_name = k
                    .extract::<String>()
                    .map_err(|_| PyTypeError::new_err("observables mapping keys must be str"))?;
                out.push(self.parse_one_observable(&v, Some(col_name))?);
            }
        } else {
            for item in observables.try_iter().map_err(|_| {
                PyTypeError::new_err(
                    "observables must be a sequence of (kind, frame[, ref_frame]) tuples or a dict {col_name: tuple}",
                )
            })? {
                let item = item?;
                out.push(self.parse_one_observable(&item, None)?);
            }
        }
        Ok(out)
    }

    fn pack_batch_results<'py>(
        py: Python<'py>,
        valid: Vec<bool>,
        col_names: Vec<String>,
        col_vecs: Vec<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("valid", valid.into_pyarray(py))?;
        for (name, vals) in col_names.into_iter().zip(col_vecs) {
            d.set_item(name, vals.into_pyarray(py))?;
        }
        Ok(d)
    }

    fn run_batch_events<'py>(
        &self,
        py: Python<'py>,
        events: Vec<EventData>,
        obs_specs: Vec<(String, BatchObs)>,
        parallel: bool,
        lenient: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n_events = events.len();
        let n_obs = obs_specs.len();
        let col_names: Vec<String> = obs_specs.iter().map(|(n, _)| n.clone()).collect();
        let obs_kinds: Vec<BatchObs> = obs_specs.iter().map(|(_, o)| *o).collect();
        let tree = &self.inner;

        let (valid, col_vecs) = py
            .detach(move || -> Result<(Vec<bool>, Vec<Vec<f64>>), RjrError> {
                let mut valid = Vec::with_capacity(n_events);
                let mut cols: Vec<Vec<f64>> =
                    (0..n_obs).map(|_| Vec::with_capacity(n_events)).collect();

                if parallel {
                    let per_ev: Vec<Result<Vec<f64>, RjrError>> = events
                        .par_iter()
                        .map_init(
                            || tree.new_workspace(),
                            |ws, ev| {
                                let solved = tree.analyze_with(ws, ev)?;
                                let mut row = Vec::with_capacity(n_obs);
                                for &ob in &obs_kinds {
                                    row.push(ob.eval(&solved)?);
                                }
                                Ok(row)
                            },
                        )
                        .collect();

                    for (ev_idx, res) in per_ev.into_iter().enumerate() {
                        match res {
                            Ok(row) => {
                                valid.push(true);
                                for (c, v) in cols.iter_mut().zip(row) {
                                    c.push(v);
                                }
                            }
                            Err(e) => {
                                if lenient {
                                    valid.push(false);
                                    for c in &mut cols {
                                        c.push(f64::NAN);
                                    }
                                } else {
                                    return Err(e.in_event(ev_idx));
                                }
                            }
                        }
                    }
                } else {
                    let mut ws = tree.new_workspace();
                    for (ev_idx, ev) in events.iter().enumerate() {
                        let res = tree.analyze_with(&mut ws, ev).and_then(|solved| {
                            let mut row = Vec::with_capacity(n_obs);
                            for &ob in &obs_kinds {
                                row.push(ob.eval(&solved)?);
                            }
                            Ok(row)
                        });
                        match res {
                            Ok(row) => {
                                valid.push(true);
                                for (c, v) in cols.iter_mut().zip(row) {
                                    c.push(v);
                                }
                            }
                            Err(e) => {
                                if lenient {
                                    valid.push(false);
                                    for c in &mut cols {
                                        c.push(f64::NAN);
                                    }
                                } else {
                                    return Err(e.in_event(ev_idx));
                                }
                            }
                        }
                    }
                }

                Ok((valid, cols))
            })
            .map_err(rjr_err_to_py)?;

        Self::pack_batch_results(py, valid, col_names, col_vecs)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_columnar<'py>(
        &self,
        py: Python<'py>,
        n_events: usize,
        vis_inputs: Vec<VisColInput<'py>>,
        comb_inputs: Vec<CombColInput<'py>>,
        inv_met_inputs: Vec<InvMetColInput<'py>>,
        inv_fv_inputs: Vec<InvFvColInput<'py>>,
        obs_specs: Vec<(String, BatchObs)>,
        parallel: bool,
        lenient: bool,
        cartesian: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n_obs = obs_specs.len();
        let col_names: Vec<String> = obs_specs.iter().map(|(n, _)| n.clone()).collect();
        let obs_kinds: Vec<BatchObs> = obs_specs.iter().map(|(_, o)| *o).collect();

        let vis_slices: Vec<VisColSlice<'_>> = vis_inputs
            .iter()
            .map(|v| VisColSlice {
                fid: v.fid,
                c0: v.c0.as_float_slice(),
                c1: v.c1.as_float_slice(),
                c2: v.c2.as_float_slice(),
                c3: v.c3.as_float_slice(),
            })
            .collect();
        let comb_slices: Vec<CombColSlice<'_>> = comb_inputs
            .iter()
            .map(|c| CombColSlice {
                gid: c.gid,
                off: c.off.as_slice(),
                c0: c.c0.as_float_slice(),
                c1: c.c1.as_float_slice(),
                c2: c.c2.as_float_slice(),
                c3: c.c3.as_float_slice(),
            })
            .collect();
        let inv_met_slices: Vec<InvMetColSlice<'_>> = inv_met_inputs
            .iter()
            .map(|m| InvMetColSlice {
                gid: m.gid,
                m0: m.m0.as_float_slice(),
                m1: m.m1.as_float_slice(),
            })
            .collect();
        let inv_fv_slices: Vec<InvFvColSlice<'_>> = inv_fv_inputs
            .iter()
            .map(|f| InvFvColSlice {
                gid: f.gid,
                c0: f.c0.as_float_slice(),
                c1: f.c1.as_float_slice(),
                c2: f.c2.as_float_slice(),
                c3: f.c3.as_float_slice(),
            })
            .collect();

        let tree = &self.inner;

        let make_fv = move |a: f64, b: f64, c: f64, d: f64| -> FourVector {
            if cartesian {
                FourVector::new(a, b, c, d)
            } else {
                FourVector::from_pt_eta_phi_m(a, b, c, d)
            }
        };

        let fill_event = |ev_idx: usize, ev: &mut EventData| {
            ev.clear();
            for v in &vis_slices {
                ev.set_visible(
                    v.fid,
                    make_fv(
                        v.c0.get(ev_idx),
                        v.c1.get(ev_idx),
                        v.c2.get(ev_idx),
                        v.c3.get(ev_idx),
                    ),
                );
            }
            for c in &comb_slices {
                let s = c.off[ev_idx];
                let e = c.off[ev_idx + 1];
                for k in s..e {
                    ev.add_combinatoric(
                        c.gid,
                        make_fv(c.c0.get(k), c.c1.get(k), c.c2.get(k), c.c3.get(k)),
                    );
                }
            }
            for m in &inv_met_slices {
                let met = if cartesian {
                    Vec3::new(m.m0.get(ev_idx), m.m1.get(ev_idx), 0.0)
                } else {
                    Vec3::from_pt_phi(m.m0.get(ev_idx), m.m1.get(ev_idx))
                };
                ev.set_invisible_met(m.gid, met);
            }
            for f in &inv_fv_slices {
                ev.set_invisible_four_vector(
                    f.gid,
                    make_fv(
                        f.c0.get(ev_idx),
                        f.c1.get(ev_idx),
                        f.c2.get(ev_idx),
                        f.c3.get(ev_idx),
                    ),
                );
            }
        };

        let (valid, col_vecs) = py
            .detach(|| -> Result<(Vec<bool>, Vec<Vec<f64>>), RjrError> {
                let mut valid = Vec::with_capacity(n_events);
                let mut cols: Vec<Vec<f64>> =
                    (0..n_obs).map(|_| Vec::with_capacity(n_events)).collect();

                if parallel {
                    let per_ev: Vec<Result<Vec<f64>, RjrError>> = (0..n_events)
                        .into_par_iter()
                        .map_init(
                            || (tree.new_workspace(), EventData::new()),
                            |(ws, ev), ev_idx| {
                                fill_event(ev_idx, ev);
                                let solved = tree.analyze_with(ws, ev)?;
                                let mut row = Vec::with_capacity(n_obs);
                                for &ob in &obs_kinds {
                                    row.push(ob.eval(&solved)?);
                                }
                                Ok(row)
                            },
                        )
                        .collect();

                    for (ev_idx, res) in per_ev.into_iter().enumerate() {
                        match res {
                            Ok(row) => {
                                valid.push(true);
                                for (c, v) in cols.iter_mut().zip(row) {
                                    c.push(v);
                                }
                            }
                            Err(e) => {
                                if lenient {
                                    valid.push(false);
                                    for c in &mut cols {
                                        c.push(f64::NAN);
                                    }
                                } else {
                                    return Err(e.in_event(ev_idx));
                                }
                            }
                        }
                    }
                } else {
                    let mut ws = tree.new_workspace();
                    let mut ev = EventData::new();
                    for ev_idx in 0..n_events {
                        fill_event(ev_idx, &mut ev);
                        let res = tree.analyze_with(&mut ws, &ev).and_then(|solved| {
                            let mut row = Vec::with_capacity(n_obs);
                            for &ob in &obs_kinds {
                                row.push(ob.eval(&solved)?);
                            }
                            Ok(row)
                        });
                        match res {
                            Ok(row) => {
                                valid.push(true);
                                for (c, v) in cols.iter_mut().zip(row) {
                                    c.push(v);
                                }
                            }
                            Err(e) => {
                                if lenient {
                                    valid.push(false);
                                    for c in &mut cols {
                                        c.push(f64::NAN);
                                    }
                                } else {
                                    return Err(e.in_event(ev_idx));
                                }
                            }
                        }
                    }
                }

                Ok((valid, cols))
            })
            .map_err(rjr_err_to_py)?;

        Self::pack_batch_results(py, valid, col_names, col_vecs)
    }
}

#[pymethods]
impl PyLabTree {
    /// Constructs the prebuilt `JetsLeps_ISR` ISR-recoil decay tree (`CM -> ISR + S`).
    #[staticmethod]
    fn jets_leps_isr() -> Self {
        let (tree, _handles) = LabTree::jets_leps_isr();
        Self { inner: tree }
    }

    /// Constructs the prebuilt `JetsLeps_ISR` decay tree along with typed handles.
    #[staticmethod]
    fn jets_leps_isr_with_handles() -> (Self, PyJetsLepsIsrHandles) {
        let (tree, handles) = LabTree::jets_leps_isr();
        (Self { inner: tree }, PyJetsLepsIsrHandles::from(handles))
    }

    /// Constructs the prebuilt leptonic `Leps_ISR` ISR-recoil decay tree (`CM -> ISR + S`).
    #[staticmethod]
    fn leps_isr() -> Self {
        let (tree, _handles) = LabTree::leps_isr();
        Self { inner: tree }
    }

    /// Constructs the prebuilt `Leps_ISR` decay tree along with typed handles.
    #[staticmethod]
    fn leps_isr_with_handles() -> (Self, PyLepsIsrHandles) {
        let (tree, handles) = LabTree::leps_isr();
        (Self { inner: tree }, PyLepsIsrHandles::from(handles))
    }

    /// Constructs symmetric pair-production `X -> Xa(Va Ia) + Xb(Vb Ib)` using `ContraBoostInv`.
    #[staticmethod]
    #[pyo3(signature = (min_mass_ia = 0.0, min_mass_ib = 0.0))]
    fn pair_production_contraboost(
        min_mass_ia: f64,
        min_mass_ib: f64,
    ) -> PyResult<(Self, PyPairProductionHandles)> {
        let (tree, handles) = topologies::pair_production_contraboost(min_mass_ia, min_mass_ib)
            .map_err(rjr_err_to_py)?;
        Ok((Self { inner: tree }, PyPairProductionHandles::from(handles)))
    }

    /// Constructs symmetric pair-production `X -> Xa(Va Ia) + Xb(Vb Ib)` using `MinMassesSqInv(2)`.
    #[staticmethod]
    #[pyo3(signature = (min_mass_ia = 0.0, min_mass_ib = 0.0))]
    fn pair_production_min_masses_sq(
        min_mass_ia: f64,
        min_mass_ib: f64,
    ) -> PyResult<(Self, PyPairProductionHandles)> {
        let (tree, handles) = topologies::pair_production_min_masses_sq(min_mass_ia, min_mass_ib)
            .map_err(rjr_err_to_py)?;
        Ok((Self { inner: tree }, PyPairProductionHandles::from(handles)))
    }

    /// Constructs dileptonic `t tbar -> (b l+ nu)(bbar l- nubar)` with optional charge constraints.
    #[staticmethod]
    #[pyo3(signature = (use_charge_constraints = false))]
    fn di_top_dileptonic(
        use_charge_constraints: bool,
    ) -> PyResult<(Self, PyDiTopDileptonicHandles)> {
        let (tree, handles) =
            topologies::di_top_dileptonic(use_charge_constraints).map_err(rjr_err_to_py)?;
        Ok((
            Self { inner: tree },
            PyDiTopDileptonicHandles::from(handles),
        ))
    }

    /// Constructs semileptonic `t tbar -> (b W(jj))(bbar W(l nu))` using `MinMassChi2Comb`.
    #[staticmethod]
    fn di_top_semileptonic() -> PyResult<(Self, PyDiTopSemileptonicHandles)> {
        let (tree, handles) = topologies::di_top_semileptonic().map_err(rjr_err_to_py)?;
        Ok((
            Self { inner: tree },
            PyDiTopSemileptonicHandles::from(handles),
        ))
    }

    /// Constructs `H -> tau_a tau_b` (optionally recoiling against an `ISR` jet).
    #[staticmethod]
    #[pyo3(signature = (with_isr = false))]
    fn higgs_to_tautau(with_isr: bool) -> PyResult<(Self, PyHiggsToTauTauHandles)> {
        let (tree, handles) = topologies::higgs_to_tautau(with_isr).map_err(rjr_err_to_py)?;
        Ok((Self { inner: tree }, PyHiggsToTauTauHandles::from(handles)))
    }

    /// Constructs 4-jet gluino pair production with `SelfAssembling` jet hemispheres.
    #[staticmethod]
    #[pyo3(signature = (min_lsp_mass = 0.0))]
    fn gluino_pair_4jet(min_lsp_mass: f64) -> PyResult<(Self, PyGluinoPairHandles)> {
        let (tree, handles) = topologies::gluino_pair_4jet(min_lsp_mass).map_err(rjr_err_to_py)?;
        Ok((Self { inner: tree }, PyGluinoPairHandles::from(handles)))
    }

    /// Deserializes and validates a `LabTree` from JSON produced by `to_json()`.
    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let tree = LabTree::from_json_str(json_str).map_err(rjr_err_to_py)?;
        Ok(Self { inner: tree })
    }

    /// Builds and validates a `LabTree` from a declarative `TreeSpec` JSON string.
    #[staticmethod]
    fn from_spec_json(json_str: &str) -> PyResult<Self> {
        let spec = TreeSpec::from_json_str(json_str).map_err(rjr_err_to_py)?;
        let tree = LabTree::from_spec(&spec).map_err(rjr_err_to_py)?;
        Ok(Self { inner: tree })
    }

    #[getter]
    fn lab_frame(&self) -> usize {
        self.inner.lab_frame().0
    }

    #[getter]
    fn max_combinatoric_trials(&self) -> usize {
        self.inner.max_combinatoric_trials()
    }

    fn frame_names(&self) -> Vec<String> {
        self.inner.frames().map(|f| f.name().to_owned()).collect()
    }

    fn group_names(&self) -> Vec<String> {
        self.group_names_vec()
    }

    fn jigsaw_names(&self) -> Vec<String> {
        self.inner.jigsaws().map(|j| j.name().to_owned()).collect()
    }

    fn execution_order(&self) -> Vec<usize> {
        self.inner.execution_order().iter().map(|j| j.0).collect()
    }

    fn execution_order_names(&self) -> PyResult<Vec<String>> {
        self.inner
            .execution_order()
            .iter()
            .map(|&j| self.inner.jigsaw_name(j).map(str::to_owned))
            .collect::<Result<Vec<_>, _>>()
            .map_err(rjr_err_to_py)
    }

    fn frame_by_name(&self, name: &str) -> Option<usize> {
        self.inner.frame_by_name(name).map(|f| f.0)
    }

    fn group_by_name(&self, name: &str) -> Option<usize> {
        self.inner.group_by_name(name).map(|g| g.0)
    }

    fn jigsaw_by_name(&self, name: &str) -> Option<usize> {
        self.inner.jigsaw_by_name(name).map(|j| j.0)
    }

    #[pyo3(signature = (pretty = false))]
    fn to_json(&self, pretty: bool) -> PyResult<String> {
        let res = if pretty {
            self.inner.to_json_pretty()
        } else {
            self.inner.to_json_string()
        };
        res.map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (pretty = false))]
    fn to_spec_json(&self, pretty: bool) -> PyResult<String> {
        let spec = self.inner.to_spec().map_err(rjr_err_to_py)?;
        let res = if pretty {
            spec.to_json_pretty()
        } else {
            spec.to_json_string()
        };
        res.map_err(rjr_err_to_py)
    }

    fn to_dot(&self) -> String {
        self.inner.to_dot()
    }

    fn to_mermaid(&self) -> String {
        self.inner.to_mermaid()
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (String,))> {
        let json = self.inner.to_json_string().map_err(rjr_err_to_py)?;
        let ext = py.import("hep_rjr._hep_rjr")?;
        let unpickle = ext.getattr("_unpickle_lab_tree")?;
        Ok((unpickle.unbind(), (json,)))
    }

    fn new_workspace(&self) -> PyEngineWorkspace {
        PyEngineWorkspace {
            inner: self.inner.new_workspace(),
        }
    }

    /// Returns a complete static dictionary describing all frames, groups,
    /// multiplicity/mass constraints, jigsaw rules, and scheduled execution order.
    fn topology<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let root = PyDict::new(py);
        root.set_item("lab_frame", self.inner.lab_frame().0)?;
        let exec_order: Vec<usize> = self.inner.execution_order().iter().map(|j| j.0).collect();
        root.set_item("execution_order", exec_order)?;
        root.set_item(
            "max_combinatoric_trials",
            self.inner.max_combinatoric_trials(),
        )?;

        let frames_list = PyList::empty(py);
        for f in self.inner.frames() {
            let d = PyDict::new(py);
            d.set_item("id", f.id().0)?;
            d.set_item("name", f.name())?;
            d.set_item("title", f.title())?;
            d.set_item("kind", frame_kind_str(f.kind()))?;
            d.set_item("parent", f.parent().map(|p| p.0))?;
            let children: Vec<usize> = f.children().iter().map(|c| c.0).collect();
            d.set_item("children", children)?;
            d.set_item("group", f.group().map(|g| g.0))?;
            d.set_item("min_mass", f.min_mass())?;
            d.set_item("charge", PyCharge::from(f.charge()))?;
            frames_list.append(d)?;
        }
        root.set_item("frames", frames_list)?;

        let groups_list = PyList::empty(py);
        for g in self.inner.groups() {
            let d = PyDict::new(py);
            match g {
                Group::Combinatoric(cg) => {
                    d.set_item("id", cg.id.0)?;
                    d.set_item("name", &cg.name)?;
                    d.set_item("title", &cg.title)?;
                    d.set_item("kind", "Combinatoric")?;
                    let fids: Vec<usize> = cg.frames.iter().map(|f| f.0).collect();
                    d.set_item("frames", fids)?;
                    let c_list = PyList::empty(py);
                    for c in &cg.constraints {
                        let cd = PyDict::new(py);
                        cd.set_item("min_elements", c.min_elements)?;
                        cd.set_item("exclusive", c.exclusive)?;
                        c_list.append(cd)?;
                    }
                    d.set_item("constraints", c_list)?;
                    let jids: Vec<usize> = cg.jigsaws.iter().map(|j| j.0).collect();
                    d.set_item("jigsaws", jids)?;
                }
                Group::Invisible(ig) => {
                    d.set_item("id", ig.id.0)?;
                    d.set_item("name", &ig.name)?;
                    d.set_item("title", &ig.title)?;
                    d.set_item("kind", "Invisible")?;
                    let fids: Vec<usize> = ig.frames.iter().map(|f| f.0).collect();
                    d.set_item("frames", fids)?;
                    d.set_item("constraints", PyList::empty(py))?;
                    let jids: Vec<usize> = ig.jigsaws.iter().map(|j| j.0).collect();
                    d.set_item("jigsaws", jids)?;
                }
            }
            groups_list.append(d)?;
        }
        root.set_item("groups", groups_list)?;

        let jigsaws_list = PyList::empty(py);
        for j in self.inner.jigsaws() {
            let d = PyDict::new(py);
            d.set_item("id", j.id().0)?;
            d.set_item("name", j.name())?;
            d.set_item("title", j.title())?;
            d.set_item("group", j.group().0)?;
            d.set_item("kind", jigsaw_kind_str(j.kind()))?;
            d.set_item("transverse", j.is_transverse())?;
            d.set_item("search_mode", jigsaw_search_mode_str(j.search_mode()))?;
            let child_frames: Vec<Vec<usize>> = j
                .child_frames()
                .iter()
                .map(|slot| slot.iter().map(|f| f.0).collect())
                .collect();
            let dep_frames: Vec<Vec<usize>> = j
                .dep_frames()
                .iter()
                .map(|slot| slot.iter().map(|f| f.0).collect())
                .collect();
            let dep_jigsaws: Vec<usize> = j.dependency_jigsaws().iter().map(|x| x.0).collect();
            let exec_jigsaws: Vec<usize> = j.execute_jigsaws().iter().map(|x| x.0).collect();
            d.set_item("child_frames", child_frames)?;
            d.set_item("dep_frames", dep_frames)?;
            d.set_item("dependency_jigsaws", dep_jigsaws)?;
            d.set_item("execute_jigsaws", exec_jigsaws)?;
            d.set_item("min_for_child", j.min_for_child())?;
            d.set_item("excl_for_child", j.excl_for_child())?;
            jigsaws_list.append(d)?;
        }
        root.set_item("jigsaws", jigsaws_list)?;

        Ok(root)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        visible = None,
        combinatoric = None,
        invisible_met = None,
        invisible_four_vector = None,
        *,
        cartesian = false,
        combinatoric_charges = None,
        combinatoric_tags = None,
        visible_charges = None,
        invisible_mass = None,
        event = None
    ))]
    fn analyze(
        &self,
        py: Python<'_>,
        visible: Option<&Bound<'_, PyAny>>,
        combinatoric: Option<&Bound<'_, PyAny>>,
        invisible_met: Option<&Bound<'_, PyAny>>,
        invisible_four_vector: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
        combinatoric_charges: Option<&Bound<'_, PyAny>>,
        combinatoric_tags: Option<&Bound<'_, PyAny>>,
        visible_charges: Option<&Bound<'_, PyAny>>,
        invisible_mass: Option<&Bound<'_, PyAny>>,
        event: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySolvedTree> {
        let ev = self.resolve_event_arg(
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            invisible_mass,
            combinatoric_charges,
            combinatoric_tags,
            visible_charges,
            event,
            cartesian,
        )?;
        let tree = &self.inner;
        let solved = py.detach(|| tree.analyze(&ev)).map_err(rjr_err_to_py)?;
        Ok(PySolvedTree {
            inner: solved,
            group_names: self.group_names_vec(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        workspace,
        visible = None,
        combinatoric = None,
        invisible_met = None,
        invisible_four_vector = None,
        *,
        cartesian = false,
        combinatoric_charges = None,
        combinatoric_tags = None,
        visible_charges = None,
        invisible_mass = None,
        event = None
    ))]
    fn analyze_with(
        &self,
        py: Python<'_>,
        workspace: &Bound<'_, PyEngineWorkspace>,
        visible: Option<&Bound<'_, PyAny>>,
        combinatoric: Option<&Bound<'_, PyAny>>,
        invisible_met: Option<&Bound<'_, PyAny>>,
        invisible_four_vector: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
        combinatoric_charges: Option<&Bound<'_, PyAny>>,
        combinatoric_tags: Option<&Bound<'_, PyAny>>,
        visible_charges: Option<&Bound<'_, PyAny>>,
        invisible_mass: Option<&Bound<'_, PyAny>>,
        event: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySolvedTree> {
        let ev = self.resolve_event_arg(
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            invisible_mass,
            combinatoric_charges,
            combinatoric_tags,
            visible_charges,
            event,
            cartesian,
        )?;
        let mut ws_guard = workspace.borrow_mut();
        let ws = &mut ws_guard.inner;
        let tree = &self.inner;
        let solved = py
            .detach(|| tree.analyze_with(ws, &ev))
            .map_err(rjr_err_to_py)?;
        Ok(PySolvedTree {
            inner: solved,
            group_names: self.group_names_vec(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        visible = None,
        combinatoric = None,
        invisible_met = None,
        invisible_four_vector = None,
        *,
        cartesian = false,
        combinatoric_charges = None,
        combinatoric_tags = None,
        visible_charges = None,
        invisible_mass = None,
        include_nested_trials = false,
        event = None
    ))]
    fn analyze_traced(
        &self,
        py: Python<'_>,
        visible: Option<&Bound<'_, PyAny>>,
        combinatoric: Option<&Bound<'_, PyAny>>,
        invisible_met: Option<&Bound<'_, PyAny>>,
        invisible_four_vector: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
        combinatoric_charges: Option<&Bound<'_, PyAny>>,
        combinatoric_tags: Option<&Bound<'_, PyAny>>,
        visible_charges: Option<&Bound<'_, PyAny>>,
        invisible_mass: Option<&Bound<'_, PyAny>>,
        include_nested_trials: bool,
        event: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PySolvedTree, PyEngineTrace)> {
        let ev = self.resolve_event_arg(
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            invisible_mass,
            combinatoric_charges,
            combinatoric_tags,
            visible_charges,
            event,
            cartesian,
        )?;
        let opts = EngineTraceOptions::new().with_nested_trials(include_nested_trials);
        let tree = &self.inner;
        let (solved, trace) = py
            .detach(|| tree.analyze_traced(&ev, opts))
            .map_err(rjr_err_to_py)?;
        Ok((
            PySolvedTree {
                inner: solved,
                group_names: self.group_names_vec(),
            },
            PyEngineTrace { inner: trace },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        overrides,
        visible = None,
        combinatoric = None,
        invisible_met = None,
        invisible_four_vector = None,
        *,
        cartesian = false,
        combinatoric_charges = None,
        combinatoric_tags = None,
        visible_charges = None,
        invisible_mass = None,
        include_nested_trials = false,
        event = None
    ))]
    fn analyze_with_override(
        &self,
        py: Python<'_>,
        overrides: &Bound<'_, PyAny>,
        visible: Option<&Bound<'_, PyAny>>,
        combinatoric: Option<&Bound<'_, PyAny>>,
        invisible_met: Option<&Bound<'_, PyAny>>,
        invisible_four_vector: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
        combinatoric_charges: Option<&Bound<'_, PyAny>>,
        combinatoric_tags: Option<&Bound<'_, PyAny>>,
        visible_charges: Option<&Bound<'_, PyAny>>,
        invisible_mass: Option<&Bound<'_, PyAny>>,
        include_nested_trials: bool,
        event: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PySolvedTree, PyEngineTrace)> {
        let ovs = self.extract_overrides(overrides)?;
        let ev = self.resolve_event_arg(
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            invisible_mass,
            combinatoric_charges,
            combinatoric_tags,
            visible_charges,
            event,
            cartesian,
        )?;
        let opts = EngineTraceOptions::new().with_nested_trials(include_nested_trials);
        let tree = &self.inner;
        let (solved, trace) = py
            .detach(|| tree.analyze_with_override(&ev, &ovs, opts))
            .map_err(rjr_err_to_py)?;
        Ok((
            PySolvedTree {
                inner: solved,
                group_names: self.group_names_vec(),
            },
            PyEngineTrace { inner: trace },
        ))
    }

    /// Evaluates a batch of events (either a sequence of `EventData`/mappings OR a
    /// columnar dict of Awkward/NumPy/PyArrow arrays keyed by frame/group name)
    /// GIL-free across Rayon threads, returning a dict of NumPy arrays (`"valid"` +
    /// each requested observable column).
    #[pyo3(signature = (events, observables, *, parallel = false, on_error = "raise", cartesian = false))]
    fn analyze_batch<'py>(
        &self,
        py: Python<'py>,
        events: &Bound<'py, PyAny>,
        observables: &Bound<'py, PyAny>,
        parallel: bool,
        on_error: &str,
        cartesian: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let lenient = parse_on_error(on_error)?;
        let obs_specs = self.parse_observables(observables)?;

        // Columnar Mapping input: delegate container unwrapping to hep_rjr Python helper,
        // then run GIL-free Rayon evaluation directly over zero-copy NumPy buffers.
        if is_mapping(events) {
            let pkg = py.import("hep_rjr")?;
            let helper = pkg.getattr("_extract_lab_tree_columnar")?;
            let topo = self.topology(py)?;
            let unpacked = helper.call1((topo, events, cartesian))?;
            let (n_events, vis_list, comb_list, inv_met_list, inv_fv_list): (
                usize,
                Bound<'py, PyAny>,
                Bound<'py, PyAny>,
                Bound<'py, PyAny>,
                Bound<'py, PyAny>,
            ) = unpacked.extract()?;

            let mut vis_inputs = Vec::new();
            for item in vis_list.try_iter()? {
                let (fid_u, a0, a1, a2, a3): (
                    usize,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                ) = item?.extract()?;
                let c0 = FloatInput::extract(&a0, "visible.c0")?;
                let c1 = FloatInput::extract(&a1, "visible.c1")?;
                let c2 = FloatInput::extract(&a2, "visible.c2")?;
                let c3 = FloatInput::extract(&a3, "visible.c3")?;
                if c0.len() != n_events
                    || c1.len() != n_events
                    || c2.len() != n_events
                    || c3.len() != n_events
                {
                    return Err(rjr_value_err(format!(
                        "visible frame {fid_u} column length does not match n_events ({n_events})"
                    )));
                }
                vis_inputs.push(VisColInput {
                    fid: FrameId(fid_u),
                    c0,
                    c1,
                    c2,
                    c3,
                });
            }

            let mut comb_inputs = Vec::new();
            for item in comb_list.try_iter()? {
                let (gid_u, off_o, a0, a1, a2, a3): (
                    usize,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                ) = item?.extract()?;
                let off = extract_offsets(&off_o, "combinatoric.offsets")?;
                let c0 = FloatInput::extract(&a0, "combinatoric.c0")?;
                let c1 = FloatInput::extract(&a1, "combinatoric.c1")?;
                let c2 = FloatInput::extract(&a2, "combinatoric.c2")?;
                let c3 = FloatInput::extract(&a3, "combinatoric.c3")?;
                if off.len() - 1 != n_events {
                    return Err(rjr_value_err(format!(
                        "combinatoric group {gid_u} event count ({}) does not match n_events ({n_events})",
                        off.len() - 1
                    )));
                }
                let n_vals = c0.len();
                if c1.len() != n_vals || c2.len() != n_vals || c3.len() != n_vals {
                    return Err(rjr_value_err(format!(
                        "combinatoric group {gid_u} component lengths mismatch"
                    )));
                }
                let last = off.as_slice().last().copied().unwrap_or(0);
                if last > n_vals {
                    return Err(rjr_value_err(format!(
                        "combinatoric group {gid_u} final offset ({last}) exceeds values length ({n_vals})"
                    )));
                }
                comb_inputs.push(CombColInput {
                    gid: GroupId(gid_u),
                    off,
                    c0,
                    c1,
                    c2,
                    c3,
                });
            }

            let mut inv_met_inputs = Vec::new();
            for item in inv_met_list.try_iter()? {
                let (gid_u, a0, a1): (usize, Bound<'py, PyAny>, Bound<'py, PyAny>) =
                    item?.extract()?;
                let m0 = FloatInput::extract(&a0, "invisible_met.c0")?;
                let m1 = FloatInput::extract(&a1, "invisible_met.c1")?;
                if m0.len() != n_events || m1.len() != n_events {
                    return Err(rjr_value_err(format!(
                        "invisible group {gid_u} MET length does not match n_events ({n_events})"
                    )));
                }
                inv_met_inputs.push(InvMetColInput {
                    gid: GroupId(gid_u),
                    m0,
                    m1,
                });
            }

            let mut inv_fv_inputs = Vec::new();
            for item in inv_fv_list.try_iter()? {
                let (gid_u, a0, a1, a2, a3): (
                    usize,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                    Bound<'py, PyAny>,
                ) = item?.extract()?;
                let c0 = FloatInput::extract(&a0, "invisible_fv.c0")?;
                let c1 = FloatInput::extract(&a1, "invisible_fv.c1")?;
                let c2 = FloatInput::extract(&a2, "invisible_fv.c2")?;
                let c3 = FloatInput::extract(&a3, "invisible_fv.c3")?;
                if c0.len() != n_events
                    || c1.len() != n_events
                    || c2.len() != n_events
                    || c3.len() != n_events
                {
                    return Err(rjr_value_err(format!(
                        "invisible group {gid_u} 4-vector length does not match n_events ({n_events})"
                    )));
                }
                inv_fv_inputs.push(InvFvColInput {
                    gid: GroupId(gid_u),
                    c0,
                    c1,
                    c2,
                    c3,
                });
            }

            return self.run_batch_columnar(
                py,
                n_events,
                vis_inputs,
                comb_inputs,
                inv_met_inputs,
                inv_fv_inputs,
                obs_specs,
                parallel,
                lenient,
                cartesian,
            );
        }

        // Sequence of EventData or per-event Mapping dicts.
        let mut ev_list = Vec::new();
        for item in events.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "events must be a sequence of EventData/dicts or a columnar Mapping",
            )
        })? {
            let item = item?;
            if let Ok(py_ev) = item.extract::<PyRef<'_, PyEventData>>() {
                ev_list.push(py_ev.resolve_for_tree(&self.inner)?);
            } else if is_mapping(&item) {
                ev_list.push(self.build_event_from_mapping(&item, cartesian)?);
            } else {
                return Err(PyTypeError::new_err(
                    "each event in analyze_batch must be an EventData or Mapping",
                ));
            }
        }

        self.run_batch_events(py, ev_list, obs_specs, parallel, lenient)
    }

    fn __repr__(&self) -> String {
        format!(
            "LabTree(frames={}, groups={}, jigsaws={})",
            self.inner.n_frames(),
            self.inner.n_groups(),
            self.inner.n_jigsaws(),
        )
    }
}

#[pyfunction]
fn _unpickle_lab_tree(json_str: &str) -> PyResult<PyLabTree> {
    PyLabTree::from_json(json_str)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCombinatoricObject>()?;
    m.add_class::<PyEventData>()?;
    m.add_class::<PyEngineWorkspace>()?;
    m.add_class::<PyInvisibleRuleContext>()?;
    m.add_class::<PyCombinatoricRuleContext>()?;
    m.add_class::<PyCombinatoricSolveContext>()?;
    m.add_class::<PyTreeBuilder>()?;
    m.add_class::<PyLabTree>()?;
    m.add_class::<PySolvedTree>()?;
    m.add_class::<PyEngineTrace>()?;
    m.add_function(wrap_pyfunction!(_unpickle_lab_tree, m)?)?;
    Ok(())
}
