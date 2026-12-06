use hep_rjr::engine::{
    EngineTrace, EngineTraceOptions, EventData, FrameId, FrameKind, Group, GroupId, JigsawId,
    JigsawKind, JigsawOverride, LabTree, SolvedTree, TreeBuilder,
};
use hep_rjr::Vec3;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::convert::{
    extract_four_vector, extract_four_vectors, extract_met, extract_vec3_cartesian, json_str_to_py,
    rjr_err_to_py, PyFourVector, PyVec3,
};

fn frame_kind_str(k: FrameKind) -> &'static str {
    match k {
        FrameKind::Lab => "Lab",
        FrameKind::Decay => "Decay",
        FrameKind::Visible => "Visible",
        FrameKind::Invisible => "Invisible",
        FrameKind::SelfAssembling => "SelfAssembling",
    }
}

fn jigsaw_kind_str(k: &JigsawKind) -> &'static str {
    match k {
        JigsawKind::SetMassInv => "SetMassInv",
        JigsawKind::SetRapidityInv { .. } => "SetRapidityInv",
        JigsawKind::MinMassesSqInv { .. } => "MinMassesSqInv",
        JigsawKind::ContraBoostInv => "ContraBoostInv",
        JigsawKind::CombinedCBInv { .. } => "CombinedCBInv",
        JigsawKind::MinMassesSqComb { .. } => "MinMassesSqComb",
        JigsawKind::MinMassesComb { .. } => "MinMassesComb",
    }
}

fn jigsaw_is_transverse(k: &JigsawKind) -> bool {
    match k {
        JigsawKind::MinMassesSqComb { transverse, .. }
        | JigsawKind::MinMassesComb { transverse, .. } => *transverse,
        _ => false,
    }
}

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
                .ok_or_else(|| {
                    PyValueError::new_err(format!("{arg_name}: unknown frame name {name:?}"))
                })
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
                .ok_or_else(|| {
                    PyValueError::new_err(format!("{arg_name}: unknown group name {name:?}"))
                })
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
                .ok_or_else(|| {
                    PyValueError::new_err(format!("{arg_name}: unknown jigsaw name {name:?}"))
                })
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

    fn set_visible_charge(&mut self, frame: &Bound<'_, PyAny>, charge: i32) -> PyResult<()> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .set_visible_charge(fid, charge)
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
        charge: i32,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        self.inner
            .set_comb_charge(jid, slot, charge)
            .map_err(rjr_err_to_py)?;
        Ok(())
    }

    fn set_object_charge(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        slot: usize,
        charge: i32,
    ) -> PyResult<()> {
        let jid = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        self.inner
            .set_object_charge(jid, slot, charge)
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

/// Result of analyzing one event with a [`LabTree`], supporting arbitrary-frame LCA
/// four-vector queries, transverse projections, decay angles, edge boosts, and assignments.
#[pyclass(module = "hep_rjr._hep_rjr", name = "SolvedTree", frozen)]
#[derive(Debug, Clone)]
pub struct PySolvedTree {
    inner: SolvedTree,
    group_names: Vec<String>,
}

impl PySolvedTree {
    fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<FrameId> {
        if let Ok(name) = obj.extract::<String>() {
            self.inner.frame_by_name(&name).ok_or_else(|| {
                PyValueError::new_err(format!("{arg_name}: unknown frame name {name:?}"))
            })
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
                .ok_or_else(|| {
                    PyValueError::new_err(format!("{arg_name}: unknown group name {name:?}"))
                })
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

    fn visible_shape(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner.visible_shape(fid).map_err(rjr_err_to_py)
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
        d.set_item("charge", sf.charge)?;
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

/// Validated, immutable general RJR decay tree ready to analyze arbitrary events.
#[pyclass(module = "hep_rjr._hep_rjr", name = "LabTree", frozen)]
#[derive(Debug, Clone)]
pub struct PyLabTree {
    inner: LabTree,
}

impl PyLabTree {
    fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<FrameId> {
        if let Ok(name) = obj.extract::<String>() {
            self.inner.frame_by_name(&name).ok_or_else(|| {
                PyValueError::new_err(format!("{arg_name}: unknown frame name {name:?}"))
            })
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
            self.inner.group_by_name(&name).ok_or_else(|| {
                PyValueError::new_err(format!("{arg_name}: unknown group name {name:?}"))
            })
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
            self.inner.jigsaw_by_name(&name).ok_or_else(|| {
                PyValueError::new_err(format!("{arg_name}: unknown jigsaw name {name:?}"))
            })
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
    fn build_event_data(
        &self,
        visible: Option<&Bound<'_, PyAny>>,
        combinatoric: Option<&Bound<'_, PyAny>>,
        invisible_met: Option<&Bound<'_, PyAny>>,
        invisible_four_vector: Option<&Bound<'_, PyAny>>,
        combinatoric_charges: Option<&Bound<'_, PyAny>>,
        visible_charges: Option<&Bound<'_, PyAny>>,
        cartesian: bool,
    ) -> PyResult<EventData> {
        let mut ev = EventData::new();

        if let Some(vis_obj) = visible {
            let dict = vis_obj.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("visible: expected dict mapping frame -> 4-vector")
            })?;
            let v_charges_dict = visible_charges
                .map(|c| {
                    c.cast::<PyDict>().map_err(|_| {
                        PyTypeError::new_err("visible_charges: expected dict mapping frame -> int")
                    })
                })
                .transpose()?;
            for (k, v) in dict.iter() {
                let fid = self.resolve_frame(&k, "visible key")?;
                let fv = extract_four_vector(&v, cartesian, "visible value")?;
                let charge = if let Some(cd) = v_charges_dict {
                    if let Some(cv) = cd.get_item(&k)? {
                        cv.extract::<i32>()?
                    } else {
                        0
                    }
                } else {
                    0
                };
                ev.set_visible_with_charge(fid, fv, charge);
            }
        }

        if let Some(comb_obj) = combinatoric {
            let dict = comb_obj.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err(
                    "combinatoric: expected dict mapping group -> sequence of 4-vectors",
                )
            })?;
            let c_charges_dict = combinatoric_charges
                .map(|c| {
                    c.cast::<PyDict>().map_err(|_| {
                        PyTypeError::new_err(
                            "combinatoric_charges: expected dict mapping group -> sequence of ints",
                        )
                    })
                })
                .transpose()?;
            for (k, v) in dict.iter() {
                let gid = self.resolve_group(&k, "combinatoric key")?;
                let vecs = extract_four_vectors(&v, cartesian, "combinatoric value")?;
                if let Some(cd) = c_charges_dict {
                    if let Some(cv) = cd.get_item(&k)? {
                        let charges: Vec<i32> = cv.extract()?;
                        if charges.len() != vecs.len() {
                            return Err(PyValueError::new_err(format!(
                                "combinatoric_charges length ({}) does not match vectors length ({})",
                                charges.len(),
                                vecs.len()
                            )));
                        }
                        for (fv, q) in vecs.into_iter().zip(charges) {
                            ev.add_combinatoric_with_charge(gid, fv, q);
                        }
                        continue;
                    }
                }
                ev.set_combinatoric(gid, &vecs);
            }
        }

        if let Some(inv_met_obj) = invisible_met {
            let dict = inv_met_obj.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("invisible_met: expected dict mapping group -> MET vector")
            })?;
            for (k, v) in dict.iter() {
                let gid = self.resolve_group(&k, "invisible_met key")?;
                let met = extract_met(&v, cartesian, "invisible_met value")?;
                ev.set_invisible_met(gid, met);
            }
        }

        if let Some(inv_fv_obj) = invisible_four_vector {
            let dict = inv_fv_obj.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err(
                    "invisible_four_vector: expected dict mapping group -> 4-vector",
                )
            })?;
            for (k, v) in dict.iter() {
                let gid = self.resolve_group(&k, "invisible_four_vector key")?;
                let fv = extract_four_vector(&v, cartesian, "invisible_four_vector value")?;
                ev.set_invisible_four_vector(gid, fv);
            }
        }

        Ok(ev)
    }

    fn extract_overrides(&self, overrides: &Bound<'_, PyAny>) -> PyResult<Vec<JigsawOverride>> {
        let mut out = Vec::new();
        if let Ok(dict) = overrides.cast::<PyDict>() {
            for (k, v) in dict.iter() {
                let jid = self.resolve_jigsaw(&k, "overrides key")?;
                let code = v.extract::<usize>()?;
                out.push(JigsawOverride { jigsaw: jid, code });
            }
            return Ok(out);
        }
        for item in overrides.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "overrides: expected dict {jigsaw: code} or iterable of (jigsaw, code) tuples",
            )
        })? {
            let item = item?;
            let (j_obj, code): (Bound<'_, PyAny>, usize) = item.extract()?;
            let jid = self.resolve_jigsaw(&j_obj, "override jigsaw")?;
            out.push(JigsawOverride { jigsaw: jid, code });
        }
        Ok(out)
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

    /// Constructs the prebuilt leptonic `Leps_ISR` ISR-recoil decay tree (`CM -> ISR + S`).
    #[staticmethod]
    fn leps_isr() -> Self {
        let (tree, _handles) = LabTree::leps_isr();
        Self { inner: tree }
    }

    #[getter]
    fn lab_frame(&self) -> usize {
        self.inner.lab_frame().0
    }

    fn frame_names(&self) -> Vec<String> {
        self.inner.frames().iter().map(|f| f.name.clone()).collect()
    }

    fn group_names(&self) -> Vec<String> {
        self.group_names_vec()
    }

    fn jigsaw_names(&self) -> Vec<String> {
        self.inner
            .jigsaws()
            .iter()
            .map(|j| j.name.clone())
            .collect()
    }

    fn execution_order(&self) -> Vec<usize> {
        self.inner.execution_order().iter().map(|j| j.0).collect()
    }

    fn execution_order_names(&self) -> Vec<String> {
        self.inner
            .execution_order()
            .iter()
            .map(|j| self.inner.jigsaws()[j.0].name.clone())
            .collect()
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

    /// Returns a complete static dictionary describing all frames, groups,
    /// multiplicity/mass constraints, jigsaw rules, and scheduled execution order.
    fn topology<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let root = PyDict::new(py);
        root.set_item("lab_frame", self.inner.lab_frame().0)?;
        let exec_order: Vec<usize> = self.inner.execution_order().iter().map(|j| j.0).collect();
        root.set_item("execution_order", exec_order)?;

        let frames_list = PyList::empty(py);
        for f in self.inner.frames() {
            let d = PyDict::new(py);
            d.set_item("id", f.id.0)?;
            d.set_item("name", &f.name)?;
            d.set_item("title", &f.title)?;
            d.set_item("kind", frame_kind_str(f.kind))?;
            d.set_item("parent", f.parent.map(|p| p.0))?;
            let children: Vec<usize> = f.children.iter().map(|c| c.0).collect();
            d.set_item("children", children)?;
            d.set_item("group", f.group.map(|g| g.0))?;
            d.set_item("min_mass", f.min_mass)?;
            d.set_item("charge", f.charge)?;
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
            d.set_item("id", j.id.0)?;
            d.set_item("name", &j.name)?;
            d.set_item("title", &j.title)?;
            d.set_item("group", j.group.0)?;
            d.set_item("kind", jigsaw_kind_str(&j.kind))?;
            d.set_item("transverse", jigsaw_is_transverse(&j.kind))?;
            let child_frames: Vec<Vec<usize>> = j
                .child_frames
                .iter()
                .map(|slot| slot.iter().map(|f| f.0).collect())
                .collect();
            let dep_frames: Vec<Vec<usize>> = j
                .dep_frames
                .iter()
                .map(|slot| slot.iter().map(|f| f.0).collect())
                .collect();
            let dep_jigsaws: Vec<usize> = j.dependency_jigsaws.iter().map(|x| x.0).collect();
            let exec_jigsaws: Vec<usize> = j.execute_jigsaws.iter().map(|x| x.0).collect();
            d.set_item("child_frames", child_frames)?;
            d.set_item("dep_frames", dep_frames)?;
            d.set_item("dependency_jigsaws", dep_jigsaws)?;
            d.set_item("execute_jigsaws", exec_jigsaws)?;
            d.set_item("min_for_child", &j.min_for_child)?;
            d.set_item("excl_for_child", &j.excl_for_child)?;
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
        visible_charges = None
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
        visible_charges: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySolvedTree> {
        let ev = self.build_event_data(
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            combinatoric_charges,
            visible_charges,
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
        visible = None,
        combinatoric = None,
        invisible_met = None,
        invisible_four_vector = None,
        *,
        cartesian = false,
        combinatoric_charges = None,
        visible_charges = None,
        include_nested_trials = false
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
        visible_charges: Option<&Bound<'_, PyAny>>,
        include_nested_trials: bool,
    ) -> PyResult<(PySolvedTree, PyEngineTrace)> {
        let ev = self.build_event_data(
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            combinatoric_charges,
            visible_charges,
            cartesian,
        )?;
        let opts = EngineTraceOptions {
            include_nested_trials,
        };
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
        visible_charges = None,
        include_nested_trials = false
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
        visible_charges: Option<&Bound<'_, PyAny>>,
        include_nested_trials: bool,
    ) -> PyResult<(PySolvedTree, PyEngineTrace)> {
        let ovs = self.extract_overrides(overrides)?;
        let ev = self.build_event_data(
            visible,
            combinatoric,
            invisible_met,
            invisible_four_vector,
            combinatoric_charges,
            visible_charges,
            cartesian,
        )?;
        let opts = EngineTraceOptions {
            include_nested_trials,
        };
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

    fn __repr__(&self) -> String {
        format!(
            "LabTree(frames={}, groups={}, jigsaws={})",
            self.inner.frames().len(),
            self.inner.groups().len(),
            self.inner.jigsaws().len(),
        )
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTreeBuilder>()?;
    m.add_class::<PyLabTree>()?;
    m.add_class::<PySolvedTree>()?;
    m.add_class::<PyEngineTrace>()?;
    Ok(())
}
