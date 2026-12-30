//! `LabTree`: a validated decay tree and its analysis methods.

use std::collections::BTreeMap;

use hep_rjr::engine::{
    CombinatoricSearchMode, EngineTrace, EngineTraceOptions, EngineWorkspace, EventData, FrameId,
    GroupId, GroupKind, JigsawId, JigsawKind, JigsawOverride, LabTree, SolvedTree, TreeSpec,
};
use hep_rjr::{topologies, RjrError};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::event::{combinatoric_objects, extract_charges, extract_tags, PyEventData};
use super::solved::{PyEngineTrace, PySolvedTree};
use super::{frame_indices, frame_kind_str, jigsaw_indices};
use crate::convert::{
    extract_charge, extract_four_vector, extract_four_vectors, extract_met, is_mapping,
    iter_mapping_items, rjr_err_to_py, rjr_value_err, unknown_id_err, PyCharge,
};
use crate::topologies::{
    PyDiTopDileptonicHandles, PyDiTopSemileptonicHandles, PyGluinoPairHandles,
    PyHiggsToTauTauHandles, PyJetsLepsIsrHandles, PyLepsIsrHandles, PyPairProductionHandles,
};

fn group_kind_str(kind: GroupKind) -> &'static str {
    match kind {
        GroupKind::Combinatoric => "Combinatoric",
        GroupKind::Invisible => "Invisible",
        _ => "Unknown",
    }
}

fn jigsaw_kind_str(kind: &JigsawKind) -> &'static str {
    match kind {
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

/// The event arguments shared by the `LabTree.analyze*` methods, each a mapping keyed by frame
/// or group.
#[derive(Clone, Copy, Default)]
struct EventArgs<'a, 'py> {
    visible: Option<&'a Bound<'py, PyAny>>,
    combinatoric: Option<&'a Bound<'py, PyAny>>,
    invisible_met: Option<&'a Bound<'py, PyAny>>,
    invisible_four_vector: Option<&'a Bound<'py, PyAny>>,
    invisible_mass: Option<&'a Bound<'py, PyAny>>,
    visible_charges: Option<&'a Bound<'py, PyAny>>,
    combinatoric_charges: Option<&'a Bound<'py, PyAny>>,
    combinatoric_tags: Option<&'a Bound<'py, PyAny>>,
}

impl<'a, 'py> EventArgs<'a, 'py> {
    /// Returns a mutable reference to the argument field matching `name`, if any.
    fn by_name(&mut self, name: &str) -> Option<&mut Option<&'a Bound<'py, PyAny>>> {
        match name {
            "visible" => Some(&mut self.visible),
            "combinatoric" => Some(&mut self.combinatoric),
            "invisible_met" => Some(&mut self.invisible_met),
            "invisible_four_vector" => Some(&mut self.invisible_four_vector),
            "invisible_mass" => Some(&mut self.invisible_mass),
            "visible_charges" => Some(&mut self.visible_charges),
            "combinatoric_charges" => Some(&mut self.combinatoric_charges),
            "combinatoric_tags" => Some(&mut self.combinatoric_tags),
            _ => None,
        }
    }

    fn is_empty(&self) -> bool {
        self.visible.is_none()
            && self.combinatoric.is_none()
            && self.invisible_met.is_none()
            && self.invisible_four_vector.is_none()
            && self.invisible_mass.is_none()
            && self.visible_charges.is_none()
            && self.combinatoric_charges.is_none()
            && self.combinatoric_tags.is_none()
    }
}

/// Lists the items of an optional mapping argument.
fn optional_items<'py>(
    mapping: Option<&Bound<'py, PyAny>>,
    name: &str,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    mapping.map_or(Ok(Vec::new()), |m| iter_mapping_items(m, name))
}

/// Validated, immutable general RJR decay tree ready to analyze arbitrary events.
#[pyclass(module = "hep_rjr._hep_rjr", name = "LabTree", frozen)]
#[derive(Debug, Clone)]
pub struct PyLabTree {
    pub inner: LabTree,
}

impl From<LabTree> for PyLabTree {
    fn from(inner: LabTree) -> Self {
        Self { inner }
    }
}

/// Converts a prebuilt topology and its handles.
fn with_handles<H, P: From<H>>((tree, handles): (LabTree, H)) -> (PyLabTree, P) {
    (tree.into(), handles.into())
}

impl PyLabTree {
    pub fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<FrameId> {
        super::resolve_frame(obj, arg_name, |name| self.inner.frame_by_name(name))
    }

    pub fn resolve_group(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<GroupId> {
        super::resolve_group(obj, arg_name, |name| self.inner.group_by_name(name))
    }

    fn resolve_jigsaw(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<JigsawId> {
        super::resolve_jigsaw(obj, arg_name, |name| self.inner.jigsaw_by_name(name))
    }

    fn solved(&self, inner: SolvedTree) -> PySolvedTree {
        PySolvedTree {
            inner,
            group_names: self.group_names(),
        }
    }

    fn traced(
        &self,
        result: Result<(SolvedTree, EngineTrace), RjrError>,
    ) -> PyResult<(PySolvedTree, PyEngineTrace)> {
        let (solved, trace) = result.map_err(rjr_err_to_py)?;
        Ok((self.solved(solved), PyEngineTrace { inner: trace }))
    }

    /// Builds the event of an `analyze*` call: `event`, an `EventData` passed as first positional
    /// argument, or the individual mappings.
    fn extract_event(
        &self,
        mut args: EventArgs<'_, '_>,
        event: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
    ) -> PyResult<EventData> {
        let event = match (event, args.visible) {
            (Some(event), _) => {
                if !args.is_empty() {
                    return Err(rjr_value_err(
                        "cannot pass both `event` and individual mapping arguments",
                    ));
                }
                event
            }
            (None, Some(first)) if first.is_instance_of::<PyEventData>() => {
                args.visible = None;
                if !args.is_empty() {
                    return Err(rjr_value_err(
                        "cannot combine positional EventData with mapping arguments",
                    ));
                }
                first
            }
            _ => return self.build_event(&args, cartesian),
        };
        let event = event.extract::<PyRef<'_, PyEventData>>()?;
        event.resolve_for_tree(&self.inner)
    }

    fn build_event(&self, args: &EventArgs<'_, '_>, cartesian: bool) -> PyResult<EventData> {
        let mut event = EventData::new();

        // Resolve all charge and tag keys to IDs up front, so that an entry matches its input
        // whether either is given by name or ID, and entries without an input raise.
        let mut visible_charges = BTreeMap::new();
        for (key, value) in optional_items(args.visible_charges, "visible_charges")? {
            let frame = self.resolve_frame(&key, "visible_charges key")?;
            let charge = extract_charge(&value, "visible_charges value")?;
            visible_charges.insert(frame, charge);
        }
        for (key, value) in optional_items(args.visible, "visible")? {
            let frame = self.resolve_frame(&key, "visible key")?;
            let p = extract_four_vector(&value, cartesian, "visible value")?;
            match visible_charges.remove(&frame) {
                Some(charge) => event.set_visible_with_charge(frame, p, charge),
                None => event.set_visible(frame, p),
            };
        }
        if let Some((&frame, _)) = visible_charges.first_key_value() {
            let name = match self.inner.frame(frame) {
                Ok(info) => info.name().to_owned(),
                Err(_) => frame.to_string(),
            };
            return Err(rjr_value_err(format!(
                "charge given for frame {frame} ({name:?}) with no visible input"
            )));
        }

        let mut charges = BTreeMap::new();
        for (key, value) in optional_items(args.combinatoric_charges, "combinatoric_charges")? {
            let group = self.resolve_group(&key, "combinatoric_charges key")?;
            charges.insert(
                group,
                extract_charges(&value, "combinatoric_charges value")?,
            );
        }
        let mut tags = BTreeMap::new();
        for (key, value) in optional_items(args.combinatoric_tags, "combinatoric_tags")? {
            let group = self.resolve_group(&key, "combinatoric_tags key")?;
            tags.insert(group, extract_tags(&value, "combinatoric_tags value")?);
        }
        for (key, value) in optional_items(args.combinatoric, "combinatoric")? {
            let group = self.resolve_group(&key, "combinatoric key")?;
            let vectors = extract_four_vectors(&value, cartesian, "combinatoric value")?;
            let objects = combinatoric_objects(
                &vectors,
                charges.remove(&group).as_deref(),
                tags.remove(&group).as_deref(),
                "combinatoric_",
            )?;
            event.set_combinatoric_objects(group, &objects);
        }
        if let Some((group, _)) = charges.first_key_value() {
            return Err(rjr_value_err(format!(
                "combinatoric_charges given for group {group} with no combinatoric input"
            )));
        }
        if let Some((group, _)) = tags.first_key_value() {
            return Err(rjr_value_err(format!(
                "combinatoric_tags given for group {group} with no combinatoric input"
            )));
        }

        for (key, value) in optional_items(args.invisible_met, "invisible_met")? {
            let group = self.resolve_group(&key, "invisible_met key")?;
            event.set_invisible_met(
                group,
                extract_met(&value, cartesian, "invisible_met value")?,
            );
        }
        for (key, value) in optional_items(args.invisible_four_vector, "invisible_four_vector")? {
            let group = self.resolve_group(&key, "invisible_four_vector key")?;
            let p = extract_four_vector(&value, cartesian, "invisible_four_vector value")?;
            event.set_invisible_four_vector(group, p);
        }
        for (key, value) in optional_items(args.invisible_mass, "invisible_mass")? {
            let group = self.resolve_group(&key, "invisible_mass key")?;
            event.set_invisible_mass(group, value.extract()?);
        }
        Ok(event)
    }

    /// Builds one event of `analyze_batch` from a mapping that is either structured like the
    /// `analyze` arguments (`{"visible": {...}, "combinatoric": {...}, ...}`) or keyed directly by
    /// frame and group names.
    pub fn build_event_from_mapping(
        &self,
        mapping: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<EventData> {
        let items = iter_mapping_items(mapping, "event")?;
        let mut args = EventArgs::default();
        let is_structured = items.iter().any(|(key, _)| {
            key.extract::<String>()
                .is_ok_and(|key| args.by_name(&key).is_some())
        });
        if is_structured {
            for (key, value) in &items {
                let key = key.extract::<String>().map_err(|_| {
                    PyTypeError::new_err("structured event mapping keys must be str")
                })?;
                let arg = args.by_name(&key).ok_or_else(|| {
                    rjr_value_err(format!("unknown structured event mapping key {key:?}"))
                })?;
                *arg = Some(value);
            }
            return self.build_event(&args, cartesian);
        }

        // Direct frame/group mapping: {frame_name: 4vec, comb_group: [4vecs], inv_group: met}
        let mut event = EventData::new();
        for (key, value) in &items {
            let name = key.extract::<String>().map_err(|_| {
                PyTypeError::new_err(
                    "direct event mapping keys must be str frame/group names (or use structured dict {'visible': ..., 'combinatoric': ..., 'invisible_met': ...})",
                )
            })?;
            if let Some(id) = self.inner.group_by_name(&name) {
                let group = self.inner.group(id).map_err(rjr_err_to_py)?;
                if group.kind() == GroupKind::Combinatoric {
                    event.set_combinatoric(id, &extract_four_vectors(value, cartesian, &name)?);
                } else if let Ok(met) = extract_met(value, cartesian, &name) {
                    event.set_invisible_met(id, met);
                } else {
                    let p = extract_four_vector(value, cartesian, &name)?;
                    event.set_invisible_four_vector(id, p);
                }
            } else if let Some(id) = self.inner.frame_by_name(&name) {
                event.set_visible(id, extract_four_vector(value, cartesian, &name)?);
            } else {
                return Err(unknown_id_err(format!(
                    "unknown frame or group name {name:?} in event mapping"
                )));
            }
        }
        Ok(event)
    }

    fn extract_overrides(&self, overrides: &Bound<'_, PyAny>) -> PyResult<Vec<JigsawOverride>> {
        if is_mapping(overrides) {
            return iter_mapping_items(overrides, "overrides")?
                .iter()
                .map(|(jigsaw, code)| {
                    let jigsaw = self.resolve_jigsaw(jigsaw, "overrides key")?;
                    let code = code.extract()?;
                    Ok(JigsawOverride { jigsaw, code })
                })
                .collect();
        }
        overrides
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err(
                    "overrides: expected Mapping {jigsaw: code} or iterable of (jigsaw, code) tuples",
                )
            })?
            .map(|item| {
                let (jigsaw, code): (Bound<'_, PyAny>, usize) = item?.extract()?;
                let jigsaw = self.resolve_jigsaw(&jigsaw, "override jigsaw")?;
                Ok(JigsawOverride { jigsaw, code })
            })
            .collect()
    }
}

#[pymethods]
impl PyLabTree {
    /// Constructs the prebuilt `JetsLeps_ISR` ISR-recoil decay tree (`CM -> ISR + S`).
    #[staticmethod]
    fn jets_leps_isr() -> Self {
        LabTree::jets_leps_isr().0.into()
    }

    /// Constructs the prebuilt `JetsLeps_ISR` decay tree along with typed handles.
    #[staticmethod]
    fn jets_leps_isr_with_handles() -> (Self, PyJetsLepsIsrHandles) {
        with_handles(LabTree::jets_leps_isr())
    }

    /// Constructs the prebuilt leptonic `Leps_ISR` ISR-recoil decay tree (`CM -> ISR + S`).
    #[staticmethod]
    fn leps_isr() -> Self {
        LabTree::leps_isr().0.into()
    }

    /// Constructs the prebuilt `Leps_ISR` decay tree along with typed handles.
    #[staticmethod]
    fn leps_isr_with_handles() -> (Self, PyLepsIsrHandles) {
        with_handles(LabTree::leps_isr())
    }

    /// Constructs symmetric pair-production `X -> Xa(Va Ia) + Xb(Vb Ib)` using `ContraBoostInv`.
    #[staticmethod]
    #[pyo3(signature = (min_mass_ia = 0.0, min_mass_ib = 0.0))]
    fn pair_production_contraboost(
        min_mass_ia: f64,
        min_mass_ib: f64,
    ) -> PyResult<(Self, PyPairProductionHandles)> {
        topologies::pair_production_contraboost(min_mass_ia, min_mass_ib)
            .map(with_handles)
            .map_err(rjr_err_to_py)
    }

    /// Constructs symmetric pair-production `X -> Xa(Va Ia) + Xb(Vb Ib)` using `MinMassesSqInv(2)`.
    #[staticmethod]
    #[pyo3(signature = (min_mass_ia = 0.0, min_mass_ib = 0.0))]
    fn pair_production_min_masses_sq(
        min_mass_ia: f64,
        min_mass_ib: f64,
    ) -> PyResult<(Self, PyPairProductionHandles)> {
        topologies::pair_production_min_masses_sq(min_mass_ia, min_mass_ib)
            .map(with_handles)
            .map_err(rjr_err_to_py)
    }

    /// Constructs dileptonic `t tbar -> (b l+ nu)(bbar l- nubar)` with optional charge constraints.
    #[staticmethod]
    #[pyo3(signature = (use_charge_constraints = false))]
    fn di_top_dileptonic(
        use_charge_constraints: bool,
    ) -> PyResult<(Self, PyDiTopDileptonicHandles)> {
        topologies::di_top_dileptonic(use_charge_constraints)
            .map(with_handles)
            .map_err(rjr_err_to_py)
    }

    /// Constructs semileptonic `t tbar -> (b W(jj))(bbar W(l nu))` using `MinMassChi2Comb`.
    #[staticmethod]
    fn di_top_semileptonic() -> PyResult<(Self, PyDiTopSemileptonicHandles)> {
        topologies::di_top_semileptonic()
            .map(with_handles)
            .map_err(rjr_err_to_py)
    }

    /// Constructs `H -> tau_a tau_b` (optionally recoiling against an `ISR` jet).
    #[staticmethod]
    #[pyo3(signature = (with_isr = false))]
    fn higgs_to_tautau(with_isr: bool) -> PyResult<(Self, PyHiggsToTauTauHandles)> {
        topologies::higgs_to_tautau(with_isr)
            .map(with_handles)
            .map_err(rjr_err_to_py)
    }

    /// Constructs 4-jet gluino pair production with `SelfAssembling` jet hemispheres.
    #[staticmethod]
    #[pyo3(signature = (min_lsp_mass = 0.0))]
    fn gluino_pair_4jet(min_lsp_mass: f64) -> PyResult<(Self, PyGluinoPairHandles)> {
        topologies::gluino_pair_4jet(min_lsp_mass)
            .map(with_handles)
            .map_err(rjr_err_to_py)
    }

    /// Deserializes and validates a `LabTree` from JSON produced by `to_json()`.
    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let tree = LabTree::from_json_str(json_str).map_err(rjr_err_to_py)?;
        Ok(tree.into())
    }

    /// Builds and validates a `LabTree` from a declarative `TreeSpec` JSON string.
    #[staticmethod]
    fn from_spec_json(json_str: &str) -> PyResult<Self> {
        let spec = TreeSpec::from_json_str(json_str).map_err(rjr_err_to_py)?;
        let tree = LabTree::from_spec(&spec).map_err(rjr_err_to_py)?;
        Ok(tree.into())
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
        let groups = self.inner.groups().iter();
        groups.map(|g| g.name().to_owned()).collect()
    }

    fn jigsaw_names(&self) -> Vec<String> {
        self.inner.jigsaws().map(|j| j.name().to_owned()).collect()
    }

    fn execution_order(&self) -> Vec<usize> {
        jigsaw_indices(self.inner.execution_order())
    }

    fn execution_order_names(&self) -> PyResult<Vec<String>> {
        self.inner
            .execution_order()
            .iter()
            .map(|&j| self.inner.jigsaw_name(j).map(str::to_owned))
            .collect::<Result<_, _>>()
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
        let json = if pretty {
            self.inner.to_json_pretty()
        } else {
            self.inner.to_json_string()
        };
        json.map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (pretty = false))]
    fn to_spec_json(&self, pretty: bool) -> PyResult<String> {
        let spec = self.inner.to_spec().map_err(rjr_err_to_py)?;
        let json = if pretty {
            spec.to_json_pretty()
        } else {
            spec.to_json_string()
        };
        json.map_err(rjr_err_to_py)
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
        let unpickle = py
            .import("hep_rjr._hep_rjr")?
            .getattr("_unpickle_lab_tree")?;
        Ok((unpickle.unbind(), (self.to_json(false)?,)))
    }

    fn new_workspace(&self) -> PyEngineWorkspace {
        PyEngineWorkspace {
            inner: self.inner.new_workspace(),
        }
    }

    /// Returns a complete static dictionary describing all frames, groups,
    /// multiplicity/mass constraints, jigsaw rules, and scheduled execution order.
    pub fn topology<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let frames = PyList::empty(py);
        for f in self.inner.frames() {
            let d = PyDict::new(py);
            d.set_item("id", f.id().0)?;
            d.set_item("name", f.name())?;
            d.set_item("title", f.title())?;
            d.set_item("kind", frame_kind_str(f.kind()))?;
            d.set_item("parent", f.parent().map(|p| p.0))?;
            d.set_item("children", frame_indices(f.children()))?;
            d.set_item("group", f.group().map(|g| g.0))?;
            d.set_item("min_mass", f.min_mass())?;
            d.set_item("charge", PyCharge::from(f.charge()))?;
            frames.append(d)?;
        }

        let groups = PyList::empty(py);
        for g in self.inner.groups() {
            let constraints = PyList::empty(py);
            for c in g.constraints() {
                let d = PyDict::new(py);
                d.set_item("min_elements", c.min_elements)?;
                d.set_item("exclusive", c.exclusive)?;
                constraints.append(d)?;
            }
            let d = PyDict::new(py);
            d.set_item("id", g.id().0)?;
            d.set_item("name", g.name())?;
            d.set_item("title", g.title())?;
            d.set_item("kind", group_kind_str(g.kind()))?;
            d.set_item("frames", frame_indices(g.frames()))?;
            d.set_item("constraints", constraints)?;
            d.set_item("jigsaws", jigsaw_indices(g.jigsaws()))?;
            groups.append(d)?;
        }

        let jigsaws = PyList::empty(py);
        for j in self.inner.jigsaws() {
            let slot_indices = |slots: &[Vec<FrameId>]| -> Vec<Vec<usize>> {
                slots.iter().map(|slot| frame_indices(slot)).collect()
            };
            let d = PyDict::new(py);
            d.set_item("id", j.id().0)?;
            d.set_item("name", j.name())?;
            d.set_item("title", j.title())?;
            d.set_item("group", j.group().0)?;
            d.set_item("kind", jigsaw_kind_str(j.kind()))?;
            d.set_item("transverse", j.is_transverse())?;
            d.set_item("search_mode", jigsaw_search_mode_str(j.search_mode()))?;
            d.set_item("child_frames", slot_indices(j.child_frames()))?;
            d.set_item("dep_frames", slot_indices(j.dep_frames()))?;
            d.set_item("dependency_jigsaws", jigsaw_indices(j.dependency_jigsaws()))?;
            d.set_item("execute_jigsaws", jigsaw_indices(j.execute_jigsaws()))?;
            d.set_item("min_for_child", j.min_for_child())?;
            d.set_item("excl_for_child", j.excl_for_child())?;
            jigsaws.append(d)?;
        }

        let root = PyDict::new(py);
        root.set_item("lab_frame", self.lab_frame())?;
        root.set_item("execution_order", self.execution_order())?;
        root.set_item("max_combinatoric_trials", self.max_combinatoric_trials())?;
        root.set_item("frames", frames)?;
        root.set_item("groups", groups)?;
        root.set_item("jigsaws", jigsaws)?;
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
        let args = EventArgs {
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            invisible_mass,
            visible_charges,
            combinatoric_charges,
            combinatoric_tags,
        };
        let event = self.extract_event(args, event, cartesian)?;
        let solved = py.detach(|| self.inner.analyze(&event));
        Ok(self.solved(solved.map_err(rjr_err_to_py)?))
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
        let args = EventArgs {
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            invisible_mass,
            visible_charges,
            combinatoric_charges,
            combinatoric_tags,
        };
        let event = self.extract_event(args, event, cartesian)?;
        let mut workspace = workspace.try_borrow_mut()?;
        let workspace = &mut workspace.inner;
        let solved = py.detach(|| self.inner.analyze_with(workspace, &event));
        Ok(self.solved(solved.map_err(rjr_err_to_py)?))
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
        let args = EventArgs {
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            invisible_mass,
            visible_charges,
            combinatoric_charges,
            combinatoric_tags,
        };
        let event = self.extract_event(args, event, cartesian)?;
        let options = EngineTraceOptions::new().with_nested_trials(include_nested_trials);
        self.traced(py.detach(|| self.inner.analyze_traced(&event, options)))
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
        let overrides = self.extract_overrides(overrides)?;
        let args = EventArgs {
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            invisible_mass,
            visible_charges,
            combinatoric_charges,
            combinatoric_tags,
        };
        let event = self.extract_event(args, event, cartesian)?;
        let options = EngineTraceOptions::new().with_nested_trials(include_nested_trials);
        self.traced(py.detach(|| {
            self.inner
                .analyze_with_override(&event, &overrides, options)
        }))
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
        self.evaluate_batch(py, events, observables, parallel, on_error, cartesian)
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
pub fn _unpickle_lab_tree(json_str: &str) -> PyResult<PyLabTree> {
    PyLabTree::from_json(json_str)
}
