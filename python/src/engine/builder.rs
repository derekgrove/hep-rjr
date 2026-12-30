//! `TreeBuilder`: construction of general decay trees.

use hep_rjr::engine::{CombinatoricSearchMode, FrameId, GroupId, JigsawId, TreeBuilder};
use hep_rjr::{RjrError, Vec3};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use super::rules::{PyCombinatoricRuleAdapter, PyInvisibleRuleAdapter};
use super::{frame_indices, PyLabTree};
use crate::convert::{extract_charge, extract_vec3_cartesian, rjr_err_to_py, rjr_value_err};

/// Fluent builder for constructing general composable RestFrames / RJR decay trees.
#[pyclass(module = "hep_rjr._hep_rjr", name = "TreeBuilder")]
pub struct PyTreeBuilder {
    inner: TreeBuilder,
    /// Names in the order of the IDs, for looking up `str` arguments.
    frame_names: Vec<String>,
    group_names: Vec<String>,
    jigsaw_names: Vec<String>,
}

fn index_of(names: &[String], name: &str) -> Option<usize> {
    names.iter().position(|n| n == name)
}

/// Converts the result of a builder call that has no Python return value.
fn done<T>(result: Result<T, RjrError>) -> PyResult<()> {
    result.map(drop).map_err(rjr_err_to_py)
}

/// Checks that an optional rule argument is callable.
fn extract_callable(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<Py<PyAny>>> {
    match obj {
        Some(f) if !f.is_callable() => {
            Err(PyTypeError::new_err(format!("{name} must be callable")))
        }
        _ => Ok(obj.map(|f| f.clone().unbind())),
    }
}

impl PyTreeBuilder {
    fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<FrameId> {
        super::resolve_frame(obj, arg_name, |name| {
            index_of(&self.frame_names, name).map(FrameId)
        })
    }

    fn resolve_group(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<GroupId> {
        super::resolve_group(obj, arg_name, |name| {
            index_of(&self.group_names, name).map(GroupId)
        })
    }

    fn resolve_jigsaw(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<JigsawId> {
        super::resolve_jigsaw(obj, arg_name, |name| {
            index_of(&self.jigsaw_names, name).map(JigsawId)
        })
    }

    /// Resolves the arguments of the `add_*_frame(jigsaw, frame, slot)` methods.
    fn resolve_jigsaw_frame(
        &self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<(JigsawId, FrameId)> {
        Ok((
            self.resolve_jigsaw(jigsaw, "jigsaw")?,
            self.resolve_frame(frame, "frame")?,
        ))
    }

    /// Records the name of a frame that was just added and returns its ID.
    fn added_frame(&mut self, name: String, frame: Result<FrameId, RjrError>) -> PyResult<usize> {
        let frame = frame.map_err(rjr_err_to_py)?;
        self.frame_names.push(name);
        Ok(frame.0)
    }

    /// Records the name of a jigsaw that was just added and returns its ID.
    fn added_jigsaw(
        &mut self,
        name: String,
        jigsaw: Result<JigsawId, RjrError>,
    ) -> PyResult<usize> {
        let jigsaw = jigsaw.map_err(rjr_err_to_py)?;
        self.jigsaw_names.push(name);
        Ok(jigsaw.0)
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
        done(self.inner.set_max_combinatoric_trials(max_trials))
    }

    fn add_decay_frame(&mut self, name: String, parent: &Bound<'_, PyAny>) -> PyResult<usize> {
        let parent = self.resolve_frame(parent, "parent")?;
        let frame = self.inner.add_decay_frame(name.clone(), parent);
        self.added_frame(name, frame)
    }

    fn add_visible_frame(&mut self, name: String, parent: &Bound<'_, PyAny>) -> PyResult<usize> {
        let parent = self.resolve_frame(parent, "parent")?;
        let frame = self.inner.add_visible_frame(name.clone(), parent);
        self.added_frame(name, frame)
    }

    fn add_invisible_frame(&mut self, name: String, parent: &Bound<'_, PyAny>) -> PyResult<usize> {
        let parent = self.resolve_frame(parent, "parent")?;
        let frame = self.inner.add_invisible_frame(name.clone(), parent);
        self.added_frame(name, frame)
    }

    fn add_self_assembling_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let parent = self.resolve_frame(parent, "parent")?;
        let frame = self.inner.add_self_assembling_frame(name.clone(), parent);
        self.added_frame(name, frame)
    }

    fn set_frame_title(&mut self, frame: &Bound<'_, PyAny>, title: String) -> PyResult<()> {
        let frame = self.resolve_frame(frame, "frame")?;
        done(self.inner.set_frame_title(frame, title))
    }

    fn set_invisible_min_mass(&mut self, frame: &Bound<'_, PyAny>, min_mass: f64) -> PyResult<()> {
        let frame = self.resolve_frame(frame, "frame")?;
        done(self.inner.set_invisible_min_mass(frame, min_mass))
    }

    fn set_visible_charge(
        &mut self,
        frame: &Bound<'_, PyAny>,
        charge: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let frame = self.resolve_frame(frame, "frame")?;
        let charge = extract_charge(charge, "charge")?;
        done(self.inner.set_visible_charge(frame, charge))
    }

    fn visible_descendants(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let frame = self.resolve_frame(frame, "frame")?;
        let descendants = self.inner.visible_descendants(frame);
        Ok(frame_indices(&descendants.map_err(rjr_err_to_py)?))
    }

    fn invisible_descendants(&self, frame: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let frame = self.resolve_frame(frame, "frame")?;
        let descendants = self.inner.invisible_descendants(frame);
        Ok(frame_indices(&descendants.map_err(rjr_err_to_py)?))
    }

    fn add_combinatoric_group(&mut self, name: String) -> usize {
        let group = self.inner.add_combinatoric_group(name.clone());
        self.group_names.push(name);
        group.0
    }

    fn add_invisible_group(&mut self, name: String) -> usize {
        let group = self.inner.add_invisible_group(name.clone());
        self.group_names.push(name);
        group.0
    }

    fn add_frame_to_group(
        &mut self,
        group: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let group = self.resolve_group(group, "group")?;
        let frame = self.resolve_frame(frame, "frame")?;
        done(self.inner.add_frame_to_group(group, frame))
    }

    #[pyo3(signature = (group, frame, min_elements, exclusive = false))]
    fn set_min_elements(
        &mut self,
        group: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        min_elements: usize,
        exclusive: bool,
    ) -> PyResult<()> {
        let group = self.resolve_group(group, "group")?;
        let frame = self.resolve_frame(frame, "frame")?;
        done(
            self.inner
                .set_min_elements(group, frame, min_elements, exclusive),
        )
    }

    fn add_set_mass_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self.inner.add_set_mass_inv_jigsaw(name.clone(), group);
        self.added_jigsaw(name, jigsaw)
    }

    fn add_set_rapidity_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self.inner.add_set_rapidity_inv_jigsaw(name.clone(), group);
        self.added_jigsaw(name, jigsaw)
    }

    fn set_rapidity_axis(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        axis: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let jigsaw = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let axis = extract_vec3_cartesian(axis, "axis")?;
        done(self.inner.set_rapidity_axis(jigsaw, axis))
    }

    #[pyo3(signature = (name, group, n_pairs = 2))]
    fn add_min_masses_sq_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_pairs: usize,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self
            .inner
            .add_min_masses_sq_inv_jigsaw(name.clone(), group, n_pairs);
        self.added_jigsaw(name, jigsaw)
    }

    fn add_contra_boost_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self.inner.add_contra_boost_inv_jigsaw(name.clone(), group);
        self.added_jigsaw(name, jigsaw)
    }

    #[pyo3(signature = (name, group, n_cb = 2))]
    fn add_combined_cb_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_cb: usize,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self
            .inner
            .add_combined_cb_inv_jigsaw(name.clone(), group, n_cb);
        self.added_jigsaw(name, jigsaw)
    }

    #[pyo3(signature = (name, group, n_pairs = 2))]
    fn add_min_mass_diff_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_pairs: usize,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self
            .inner
            .add_min_mass_diff_inv_jigsaw(name.clone(), group, n_pairs);
        self.added_jigsaw(name, jigsaw)
    }

    fn add_max_prob_bw_inv_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        pole_masses: Vec<f64>,
        widths: Vec<f64>,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw =
            self.inner
                .add_max_prob_bw_inv_jigsaw(name.clone(), group, pole_masses, widths);
        self.added_jigsaw(name, jigsaw)
    }

    #[pyo3(signature = (name, group, n_comb = 2, n_mass = 2))]
    fn add_min_masses_sq_comb_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_comb: usize,
        n_mass: usize,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self
            .inner
            .add_min_masses_sq_comb_jigsaw(name.clone(), group, n_comb, n_mass);
        self.added_jigsaw(name, jigsaw)
    }

    fn add_min_masses_comb_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self.inner.add_min_masses_comb_jigsaw(name.clone(), group);
        self.added_jigsaw(name, jigsaw)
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
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self.inner.add_min_mass_chi2_comb_jigsaw(
            name.clone(),
            group,
            n_comb,
            n_mass,
            pole_masses,
            sigmas,
        );
        self.added_jigsaw(name, jigsaw)
    }

    #[pyo3(signature = (name, group, n_comb = 2, n_mass = 2))]
    fn add_min_mass_diff_comb_jigsaw(
        &mut self,
        name: String,
        group: &Bound<'_, PyAny>,
        n_comb: usize,
        n_mass: usize,
    ) -> PyResult<usize> {
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self
            .inner
            .add_min_mass_diff_comb_jigsaw(name.clone(), group, n_comb, n_mass);
        self.added_jigsaw(name, jigsaw)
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
        let group = self.resolve_group(group, "group")?;
        let jigsaw = self.inner.add_max_prob_bw_comb_jigsaw(
            name.clone(),
            group,
            n_comb,
            n_mass,
            pole_masses,
            widths,
        );
        self.added_jigsaw(name, jigsaw)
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
        let minimum_mass_fn = extract_callable(minimum_mass, "minimum_mass")?;
        let group = self.resolve_group(group, "group")?;
        let rule = PyInvisibleRuleAdapter {
            name: name.clone(),
            n_invisible,
            n_visible,
            uses_mass_frames,
            depends_on_child_minimum_masses,
            solve_fn: solve.clone().unbind(),
            minimum_mass_fn,
        };
        let jigsaw = self.inner.add_invisible_jigsaw(name.clone(), group, rule);
        self.added_jigsaw(name, jigsaw)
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
        let evaluate_fn = extract_callable(evaluate, "evaluate")?;
        let solve_fn = extract_callable(solve, "solve")?;
        let group = self.resolve_group(group, "group")?;
        let rule = PyCombinatoricRuleAdapter {
            name: name.clone(),
            n_partitions,
            n_objects,
            evaluate_fn,
            solve_fn,
        };
        let jigsaw = self
            .inner
            .add_combinatoric_jigsaw(name.clone(), group, rule);
        self.added_jigsaw(name, jigsaw)
    }

    fn add_inv_visible_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let (jigsaw, frame) = self.resolve_jigsaw_frame(jigsaw, frame)?;
        done(self.inner.add_inv_visible_frame(jigsaw, frame, slot))
    }

    fn add_inv_dependency_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let (jigsaw, frame) = self.resolve_jigsaw_frame(jigsaw, frame)?;
        done(self.inner.add_inv_dependency_frame(jigsaw, frame, slot))
    }

    fn add_inv_mass_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let (jigsaw, frame) = self.resolve_jigsaw_frame(jigsaw, frame)?;
        done(self.inner.add_inv_mass_frame(jigsaw, frame, slot))
    }

    fn add_inv_invisible_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let (jigsaw, frame) = self.resolve_jigsaw_frame(jigsaw, frame)?;
        done(self.inner.add_inv_invisible_frame(jigsaw, frame, slot))
    }

    fn add_comb_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let (jigsaw, frame) = self.resolve_jigsaw_frame(jigsaw, frame)?;
        done(self.inner.add_comb_frame(jigsaw, frame, slot))
    }

    fn add_object_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let (jigsaw, frame) = self.resolve_jigsaw_frame(jigsaw, frame)?;
        done(self.inner.add_object_frame(jigsaw, frame, slot))
    }

    fn add_min_masses_comb_frame(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
        slot: usize,
    ) -> PyResult<()> {
        let (jigsaw, frame) = self.resolve_jigsaw_frame(jigsaw, frame)?;
        done(self.inner.add_min_masses_comb_frame(jigsaw, frame, slot))
    }

    #[pyo3(signature = (jigsaw, transverse = true, axis = None))]
    fn set_jigsaw_transverse(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        transverse: bool,
        axis: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let jigsaw = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let axis = axis.map_or(Ok(Vec3::Z_AXIS), |a| extract_vec3_cartesian(a, "axis"))?;
        done(self.inner.set_jigsaw_transverse(jigsaw, transverse, axis))
    }

    fn set_comb_charge(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        slot: usize,
        charge: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let jigsaw = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let charge = extract_charge(charge, "charge")?;
        done(self.inner.set_comb_charge(jigsaw, slot, charge))
    }

    fn set_object_charge(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        slot: usize,
        charge: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let jigsaw = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let charge = extract_charge(charge, "charge")?;
        done(self.inner.set_object_charge(jigsaw, slot, charge))
    }

    fn set_comb_required_tags(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        slot: usize,
        required_tags: u64,
    ) -> PyResult<()> {
        let jigsaw = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        done(
            self.inner
                .set_comb_required_tags(jigsaw, slot, required_tags),
        )
    }

    fn set_comb_forbidden_tags(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        slot: usize,
        forbidden_tags: u64,
    ) -> PyResult<()> {
        let jigsaw = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        done(
            self.inner
                .set_comb_forbidden_tags(jigsaw, slot, forbidden_tags),
        )
    }

    #[pyo3(signature = (jigsaw, mode, *, beam_width = 64))]
    fn set_comb_search_mode(
        &mut self,
        jigsaw: &Bound<'_, PyAny>,
        mode: &str,
        beam_width: usize,
    ) -> PyResult<()> {
        let jigsaw = self.resolve_jigsaw(jigsaw, "jigsaw")?;
        let mode = match mode {
            "exhaustive" => CombinatoricSearchMode::Exhaustive,
            "beam" => CombinatoricSearchMode::Beam { width: beam_width },
            other => {
                return Err(rjr_value_err(format!(
                    "mode must be 'exhaustive' or 'beam', got {other:?}"
                )));
            }
        };
        done(self.inner.set_comb_search_mode(jigsaw, mode))
    }

    fn build(&self) -> PyResult<PyLabTree> {
        let tree = self.inner.clone().build().map_err(rjr_err_to_py)?;
        Ok(tree.into())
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
