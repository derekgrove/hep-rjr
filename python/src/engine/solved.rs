//! `SolvedTree` and `EngineTrace`: the results of analyzing one event.

use hep_rjr::engine::{EngineTrace, FrameId, GroupId, SolvedTree};
use hep_rjr::{RjrError, Vec3};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::{frame_indices, frame_kind_str, jigsaw_indices};
use crate::convert::{
    extract_four_vector, extract_vec3_cartesian, json_str_to_py, rjr_err_to_py, PyCharge,
    PyFourVector, PyVec3,
};

/// Complete execution trace of a general [`LabTree`] solve.
#[pyclass(module = "hep_rjr._hep_rjr", name = "EngineTrace", frozen)]
#[derive(Debug, Clone)]
pub struct PyEngineTrace {
    pub inner: EngineTrace,
}

#[pymethods]
impl PyEngineTrace {
    #[getter]
    fn execution_order(&self) -> Vec<usize> {
        jigsaw_indices(&self.inner.execution_order)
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
        let json = if pretty {
            self.inner.to_json_pretty()
        } else {
            self.inner.to_json_string()
        };
        json.map_err(rjr_err_to_py)
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        json_str_to_py(py, &self.to_json(false)?)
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
    pub inner: SolvedTree,
    /// Names in the order of the group IDs, which `inner` does not keep.
    pub group_names: Vec<String>,
}

fn axis_or_z(axis: Option<&Bound<'_, PyAny>>, arg_name: &str) -> PyResult<Vec3> {
    axis.map_or(Ok(Vec3::Z_AXIS), |a| extract_vec3_cartesian(a, arg_name))
}

impl PySolvedTree {
    pub fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<FrameId> {
        super::resolve_frame(obj, arg_name, |name| self.inner.frame_by_name(name))
    }

    pub fn resolve_group(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<GroupId> {
        super::resolve_group(obj, arg_name, |name| {
            let index = self.group_names.iter().position(|n| n == name)?;
            Some(GroupId(index))
        })
    }

    fn frame_or_lab(&self, frame: Option<&Bound<'_, PyAny>>, arg_name: &str) -> PyResult<FrameId> {
        match frame {
            Some(frame) => self.resolve_frame(frame, arg_name),
            None => Ok(self.inner.lab_frame()),
        }
    }

    /// Evaluates a quantity of one frame.
    fn eval<T>(
        &self,
        quantity: impl Fn(&SolvedTree, FrameId) -> Result<T, RjrError>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<T> {
        let frame = self.resolve_frame(frame, "frame")?;
        quantity(&self.inner, frame).map_err(rjr_err_to_py)
    }

    /// Evaluates a quantity of `frame` in the rest frame of `ref_frame`.
    fn eval_in<T>(
        &self,
        quantity: impl Fn(&SolvedTree, FrameId, FrameId) -> Result<T, RjrError>,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
    ) -> PyResult<T> {
        let frame = self.resolve_frame(frame, "frame")?;
        let ref_frame = self.resolve_frame(ref_frame, "ref_frame")?;
        quantity(&self.inner, frame, ref_frame).map_err(rjr_err_to_py)
    }

    /// Evaluates a quantity transverse to `axis` (default `z`), an axis defined in `axis_frame`
    /// (default lab).
    fn eval_transverse<T>(
        &self,
        quantity: impl Fn(&SolvedTree, FrameId, FrameId, FrameId, Vec3) -> Result<T, RjrError>,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
        axis_frame: Option<&Bound<'_, PyAny>>,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<T> {
        let frame = self.resolve_frame(frame, "frame")?;
        let ref_frame = self.resolve_frame(ref_frame, "ref_frame")?;
        let axis_frame = self.frame_or_lab(axis_frame, "axis_frame")?;
        let axis = axis_or_z(axis, "axis")?;
        quantity(&self.inner, frame, ref_frame, axis_frame, axis).map_err(rjr_err_to_py)
    }

    /// Evaluates an azimuthal angle about `axis` (default `z`) in `ref_frame` (default lab).
    fn eval_delta_phi(
        &self,
        quantity: impl Fn(&SolvedTree, FrameId, Vec3, FrameId) -> Result<f64, RjrError>,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let frame = self.resolve_frame(frame, "frame")?;
        let axis = axis_or_z(axis, "axis")?;
        let ref_frame = self.frame_or_lab(ref_frame, "ref_frame")?;
        quantity(&self.inner, frame, axis, ref_frame).map_err(rjr_err_to_py)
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
        self.eval(SolvedTree::four_vector, frame)
            .map(PyFourVector::from)
    }

    fn four_vector_in(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
    ) -> PyResult<PyFourVector> {
        self.eval_in(SolvedTree::four_vector_in, frame, ref_frame)
            .map(PyFourVector::from)
    }

    #[pyo3(signature = (p, from_frame, to_frame, *, cartesian = true))]
    fn boost_four_vector(
        &self,
        p: &Bound<'_, PyAny>,
        from_frame: &Bound<'_, PyAny>,
        to_frame: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<PyFourVector> {
        let p = extract_four_vector(p, cartesian, "p")?;
        let from_frame = self.resolve_frame(from_frame, "from_frame")?;
        let to_frame = self.resolve_frame(to_frame, "to_frame")?;
        self.inner
            .boost_four_vector(p, from_frame, to_frame)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, ref_frame = None))]
    fn visible_four_vector(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyFourVector> {
        let frame = self.resolve_frame(frame, "frame")?;
        let ref_frame = self.frame_or_lab(ref_frame, "ref_frame")?;
        self.inner
            .visible_four_vector_in(frame, ref_frame)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, ref_frame = None))]
    fn invisible_four_vector(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyFourVector> {
        let frame = self.resolve_frame(frame, "frame")?;
        let ref_frame = self.frame_or_lab(ref_frame, "ref_frame")?;
        self.inner
            .invisible_four_vector_in(frame, ref_frame)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
    }

    fn mass(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.eval(SolvedTree::mass, frame)
    }

    fn charge(&self, frame: &Bound<'_, PyAny>) -> PyResult<PyCharge> {
        self.eval(SolvedTree::charge, frame).map(PyCharge::from)
    }

    fn energy_in(&self, frame: &Bound<'_, PyAny>, ref_frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.eval_in(SolvedTree::energy_in, frame, ref_frame)
    }

    fn momentum_in(&self, frame: &Bound<'_, PyAny>, ref_frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.eval_in(SolvedTree::momentum_in, frame, ref_frame)
    }

    fn boost_in_parent(&self, frame: &Bound<'_, PyAny>) -> PyResult<PyVec3> {
        self.eval(SolvedTree::boost_in_parent, frame)
            .map(PyVec3::from)
    }

    fn gamma_in_parent(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.eval(SolvedTree::gamma_in_parent, frame)
    }

    fn edge_boost(&self, frame: &Bound<'_, PyAny>) -> PyResult<(PyVec3, f64)> {
        let (boost, gamma) = self.eval(SolvedTree::edge_boost, frame)?;
        Ok((boost.into(), gamma))
    }

    #[pyo3(signature = (frame, ref_frame, axis_frame = None, axis = None))]
    fn transverse_four_vector(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
        axis_frame: Option<&Bound<'_, PyAny>>,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyFourVector> {
        let quantity = SolvedTree::transverse_four_vector;
        self.eval_transverse(quantity, frame, ref_frame, axis_frame, axis)
            .map(PyFourVector::from)
    }

    #[pyo3(signature = (frame, ref_frame, axis_frame = None, axis = None))]
    fn transverse_mass(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
        axis_frame: Option<&Bound<'_, PyAny>>,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let quantity = SolvedTree::transverse_mass;
        self.eval_transverse(quantity, frame, ref_frame, axis_frame, axis)
    }

    #[pyo3(signature = (frame, ref_frame, axis_frame = None, axis = None))]
    fn transverse_momentum(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
        axis_frame: Option<&Bound<'_, PyAny>>,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let quantity = SolvedTree::transverse_momentum;
        self.eval_transverse(quantity, frame, ref_frame, axis_frame, axis)
    }

    #[pyo3(signature = (frame, child = None, lab_axis = None))]
    fn cos_decay_angle(
        &self,
        frame: &Bound<'_, PyAny>,
        child: Option<&Bound<'_, PyAny>>,
        lab_axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let frame = self.resolve_frame(frame, "frame")?;
        let child = child.map(|c| self.resolve_frame(c, "child")).transpose()?;
        let lab_axis = axis_or_z(lab_axis, "lab_axis")?;
        self.inner
            .cos_decay_angle_with_axis(frame, child, lab_axis)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, child = None, lab_axis = None))]
    fn decay_plane_normal(
        &self,
        frame: &Bound<'_, PyAny>,
        child: Option<&Bound<'_, PyAny>>,
        lab_axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVec3> {
        let frame = self.resolve_frame(frame, "frame")?;
        let child = child.map(|c| self.resolve_frame(c, "child")).transpose()?;
        let lab_axis = axis_or_z(lab_axis, "lab_axis")?;
        self.inner
            .decay_plane_normal(frame, child, lab_axis)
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
        let frame = self.resolve_frame(frame, "frame")?;
        let other = self.resolve_frame(other, "other")?;
        let lab_axis = axis_or_z(lab_axis, "lab_axis")?;
        self.inner
            .delta_phi_decay_planes(frame, other, lab_axis)
            .map_err(rjr_err_to_py)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_decay_angle(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        self.eval_delta_phi(SolvedTree::delta_phi_decay_angle, frame, axis, ref_frame)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_boost_visible(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        self.eval_delta_phi(SolvedTree::delta_phi_boost_visible, frame, axis, ref_frame)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_decay_visible(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        self.eval_delta_phi(SolvedTree::delta_phi_decay_visible, frame, axis, ref_frame)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_visible(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        self.eval_delta_phi(SolvedTree::delta_phi_visible, frame, axis, ref_frame)
    }

    #[pyo3(signature = (frame, axis = None, ref_frame = None))]
    fn delta_phi_invisible(
        &self,
        frame: &Bound<'_, PyAny>,
        axis: Option<&Bound<'_, PyAny>>,
        ref_frame: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        self.eval_delta_phi(SolvedTree::delta_phi_invisible, frame, axis, ref_frame)
    }

    fn visible_shape(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.eval(SolvedTree::visible_shape, frame)
    }

    fn sum_visible_momentum(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.eval(SolvedTree::sum_visible_momentum, frame)
    }

    fn sum_invisible_momentum(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.eval(SolvedTree::sum_invisible_momentum, frame)
    }

    fn depth(&self, frame: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.eval(SolvedTree::depth, frame)
    }

    fn frame_depth(
        &self,
        ancestor: &Bound<'_, PyAny>,
        descendant: &Bound<'_, PyAny>,
    ) -> PyResult<Option<usize>> {
        let ancestor = self.resolve_frame(ancestor, "ancestor")?;
        let descendant = self.resolve_frame(descendant, "descendant")?;
        self.inner
            .frame_depth(ancestor, descendant)
            .map_err(rjr_err_to_py)
    }

    fn frame_at_depth(
        &self,
        ancestor: &Bound<'_, PyAny>,
        depth: usize,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Option<usize>> {
        let ancestor = self.resolve_frame(ancestor, "ancestor")?;
        let target = self.resolve_frame(target, "target")?;
        let frame = self.inner.frame_at_depth(ancestor, depth, target);
        Ok(frame.map_err(rjr_err_to_py)?.map(|f| f.0))
    }

    fn sibling_frame(&self, frame: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
        let sibling = self.eval(SolvedTree::sibling_frame, frame)?;
        Ok(sibling.map(|f| f.0))
    }

    fn descendant_frames(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let frames = self.eval(SolvedTree::descendant_frames, frame)?;
        Ok(frame_indices(&frames))
    }

    fn visible_descendants(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let frames = self.eval(SolvedTree::visible_descendants, frame)?;
        Ok(frame_indices(&frames))
    }

    fn invisible_descendants(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let frames = self.eval(SolvedTree::invisible_descendants, frame)?;
        Ok(frame_indices(&frames))
    }

    fn frame_elements(
        &self,
        group: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let group = self.resolve_group(group, "group")?;
        let frame = self.resolve_frame(frame, "frame")?;
        self.inner
            .frame_elements(group, frame)
            .map_err(rjr_err_to_py)
    }

    fn element_frame(
        &self,
        group: &Bound<'_, PyAny>,
        element_index: usize,
    ) -> PyResult<Option<usize>> {
        let group = self.resolve_group(group, "group")?;
        let frame = self.inner.element_frame(group, element_index);
        Ok(frame.map_err(rjr_err_to_py)?.map(|f| f.0))
    }

    fn assembled_element_frame(
        &self,
        sa_frame: &Bound<'_, PyAny>,
        group: &Bound<'_, PyAny>,
        element_index: usize,
    ) -> PyResult<Option<usize>> {
        let sa_frame = self.resolve_frame(sa_frame, "sa_frame")?;
        let group = self.resolve_group(group, "group")?;
        let frame = self
            .inner
            .assembled_element_frame(sa_frame, group, element_index);
        Ok(frame.map_err(rjr_err_to_py)?.map(|f| f.0))
    }

    fn frame_info<'py>(
        &self,
        py: Python<'py>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let id = self.resolve_frame(frame, "frame")?;
        let frame = self.inner.frame(id).map_err(rjr_err_to_py)?;
        let p_in_lab = self.inner.four_vector(id).map_err(rjr_err_to_py)?;
        let (boost, gamma) = self.inner.edge_boost(id).map_err(rjr_err_to_py)?;
        let d = PyDict::new(py);
        d.set_item("id", frame.id.0)?;
        d.set_item("name", &frame.name)?;
        d.set_item("title", &frame.title)?;
        d.set_item("kind", frame_kind_str(frame.kind))?;
        d.set_item("parent", frame.parent.map(|p| p.0))?;
        d.set_item("children", frame_indices(&frame.children))?;
        d.set_item("is_generated", frame.is_generated)?;
        d.set_item("charge", PyCharge::from(frame.charge))?;
        d.set_item("mass", frame.p_in_prod.m())?;
        d.set_item("p_in_prod", PyFourVector::from(frame.p_in_prod))?;
        d.set_item("p_in_lab", PyFourVector::from(p_in_lab))?;
        d.set_item("boost_from_parent", PyVec3::from(boost))?;
        d.set_item("gamma_from_parent", gamma)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!("SolvedTree(n_frames={})", self.inner.frames().len())
    }
}
