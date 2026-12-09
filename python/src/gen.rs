use std::sync::Arc;

use hep_rjr::engine::{FrameId, GroupId};
use hep_rjr::gen::{
    EventMapping, GenFrameId, GenFrameKind, GenTree, GenTreeBuilder, GeneratedEvent, MappedEvent,
    MomentumSpec, SeededRng,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::convert::{
    extract_charge, rjr_err_to_py, rjr_value_err, unknown_id_err, PyCharge, PyFourVector, PyVec3,
};
use crate::engine::{PyEventData, PyLabTree, PySolvedTree};

fn gen_frame_kind_str(kind: GenFrameKind) -> &'static str {
    match kind {
        GenFrameKind::LabGen => "LabGen",
        GenFrameKind::PpLabGen => "PpLabGen",
        GenFrameKind::DecayGen => "DecayGen",
        GenFrameKind::ResonanceGen => "ResonanceGen",
        GenFrameKind::VisibleGen => "VisibleGen",
        GenFrameKind::InvisibleGen => "InvisibleGen",
        _ => "Unknown",
    }
}

// ============================================================================
// SeededRng
// ============================================================================

/// Deterministic, cross-platform bit-exact PRNG (`Xoshiro256++` seeded via
/// `SplitMix64`) backed exclusively by vendored IEEE-754 transcendentals.
#[pyclass(module = "hep_rjr.gen", name = "SeededRng")]
#[derive(Debug, Clone)]
pub struct PySeededRng {
    pub(crate) inner: SeededRng,
}

#[pymethods]
impl PySeededRng {
    #[new]
    fn new(seed: u64) -> Self {
        Self {
            inner: SeededRng::new(seed),
        }
    }

    /// Derives a deterministic, independent sub-generator for `event_index`
    /// from `base_seed`.
    #[staticmethod]
    fn for_event(base_seed: u64, event_index: usize) -> Self {
        Self {
            inner: SeededRng::for_event(base_seed, event_index),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    fn uniform01(&mut self) -> f64 {
        self.inner.uniform01()
    }

    fn uniform_open01(&mut self) -> f64 {
        self.inner.uniform_open01()
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.inner.uniform(lo, hi)
    }

    #[pyo3(signature = (mean = 0.0, sigma = 1.0))]
    fn normal(&mut self, mean: f64, sigma: f64) -> f64 {
        self.inner.normal(mean, sigma)
    }

    fn exponential(&mut self, scale: f64) -> f64 {
        self.inner.exponential(scale)
    }

    #[pyo3(signature = (pole_mass, width, m_min = 0.0, m_max = None))]
    fn breit_wigner(
        &mut self,
        pole_mass: f64,
        width: f64,
        m_min: f64,
        m_max: Option<f64>,
    ) -> PyResult<f64> {
        self.inner
            .breit_wigner(pole_mass, width, m_min, m_max)
            .map_err(rjr_err_to_py)
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PySeededRng>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __repr__(&self) -> String {
        "SeededRng(...)".to_owned()
    }
}

// ============================================================================
// MomentumSpec
// ============================================================================

/// Parametric scalar distribution used to configure generator frame kinematics.
#[pyclass(module = "hep_rjr.gen", name = "MomentumSpec", frozen)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyMomentumSpec {
    pub(crate) inner: MomentumSpec,
}

#[pymethods]
impl PyMomentumSpec {
    #[staticmethod]
    fn fixed(value: f64) -> Self {
        Self {
            inner: MomentumSpec::Fixed(value),
        }
    }

    #[staticmethod]
    fn exponential(mean: f64) -> Self {
        Self {
            inner: MomentumSpec::Exponential { mean },
        }
    }

    #[staticmethod]
    fn uniform(min: f64, max: f64) -> Self {
        Self {
            inner: MomentumSpec::Uniform { min, max },
        }
    }

    #[staticmethod]
    fn gaussian(mean: f64, sigma: f64) -> Self {
        Self {
            inner: MomentumSpec::Gaussian { mean, sigma },
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            MomentumSpec::Fixed(_) => "fixed",
            MomentumSpec::Exponential { .. } => "exponential",
            MomentumSpec::Uniform { .. } => "uniform",
            MomentumSpec::Gaussian { .. } => "gaussian",
            _ => "unknown",
        }
    }

    fn sample(&self, mut rng: PyRefMut<'_, PySeededRng>) -> f64 {
        self.inner.sample(&mut rng.inner)
    }

    fn sample_nonneg(&self, mut rng: PyRefMut<'_, PySeededRng>) -> f64 {
        self.inner.sample_nonneg(&mut rng.inner)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PyMomentumSpec>>()
            .is_ok_and(|o| self.inner == o.inner)
    }

    fn __repr__(&self) -> String {
        match self.inner {
            MomentumSpec::Fixed(v) => format!("MomentumSpec.fixed({v})"),
            MomentumSpec::Exponential { mean } => format!("MomentumSpec.exponential({mean})"),
            MomentumSpec::Uniform { min, max } => format!("MomentumSpec.uniform({min}, {max})"),
            MomentumSpec::Gaussian { mean, sigma } => {
                format!("MomentumSpec.gaussian({mean}, {sigma})")
            }
            _ => "MomentumSpec(...)".to_owned(),
        }
    }
}

fn extract_momentum_spec(obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<MomentumSpec> {
    if let Ok(spec) = obj.extract::<PyRef<'_, PyMomentumSpec>>() {
        return Ok(spec.inner);
    }
    if !obj.is_instance_of::<pyo3::types::PyBool>() {
        if let Ok(v) = obj.extract::<f64>() {
            return Ok(MomentumSpec::Fixed(v));
        }
    }
    if let Ok(tup) = obj.cast::<PyTuple>() {
        return parse_momentum_spec_seq(&tup.iter().collect::<Vec<_>>(), arg_name);
    }
    if let Ok(lst) = obj.cast::<PyList>() {
        return parse_momentum_spec_seq(&lst.iter().collect::<Vec<_>>(), arg_name);
    }
    Err(PyTypeError::new_err(format!(
        "{arg_name}: expected MomentumSpec, float, or ('fixed'|'exponential'|'uniform'|'gaussian', ...)"
    )))
}

fn parse_momentum_spec_seq(items: &[Bound<'_, PyAny>], arg_name: &str) -> PyResult<MomentumSpec> {
    let Some(first) = items.first() else {
        return Err(rjr_value_err(format!("{arg_name}: empty momentum spec")));
    };
    let kind: String = first.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{arg_name}: tuple spec first element must be distribution name str"
        ))
    })?;
    match kind.to_ascii_lowercase().as_str() {
        "fixed" => {
            if items.len() != 2 {
                return Err(rjr_value_err(format!(
                    "{arg_name}: 'fixed' spec requires (kind, value)"
                )));
            }
            Ok(MomentumSpec::Fixed(items[1].extract::<f64>()?))
        }
        "exponential" | "exp" => {
            if items.len() != 2 {
                return Err(rjr_value_err(format!(
                    "{arg_name}: 'exponential' spec requires (kind, mean)"
                )));
            }
            Ok(MomentumSpec::Exponential {
                mean: items[1].extract::<f64>()?,
            })
        }
        "uniform" => {
            if items.len() != 3 {
                return Err(rjr_value_err(format!(
                    "{arg_name}: 'uniform' spec requires (kind, min, max)"
                )));
            }
            Ok(MomentumSpec::Uniform {
                min: items[1].extract::<f64>()?,
                max: items[2].extract::<f64>()?,
            })
        }
        "gaussian" | "normal" => {
            if items.len() != 3 {
                return Err(rjr_value_err(format!(
                    "{arg_name}: 'gaussian' spec requires (kind, mean, sigma)"
                )));
            }
            Ok(MomentumSpec::Gaussian {
                mean: items[1].extract::<f64>()?,
                sigma: items[2].extract::<f64>()?,
            })
        }
        other => Err(rjr_value_err(format!(
            "{arg_name}: unknown MomentumSpec kind {other:?}; expected 'fixed', 'exponential', 'uniform', or 'gaussian'"
        ))),
    }
}

// ============================================================================
// GenTreeBuilder
// ============================================================================

/// Fluent builder for constructing a deterministic RestFrames toy Monte Carlo
/// generator decay tree (`GenTree`).
#[pyclass(module = "hep_rjr.gen", name = "GenTreeBuilder")]
pub struct PyGenTreeBuilder {
    inner: Option<GenTreeBuilder>,
    frame_names: Vec<(String, GenFrameId)>,
}

impl PyGenTreeBuilder {
    fn builder_mut(&mut self) -> PyResult<&mut GenTreeBuilder> {
        self.inner
            .as_mut()
            .ok_or_else(|| rjr_value_err("GenTreeBuilder has already been built"))
    }

    fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<GenFrameId> {
        if let Ok(name) = obj.extract::<String>() {
            self.frame_names
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, id)| *id)
                .ok_or_else(|| unknown_id_err(format!("unknown generator frame name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(GenFrameId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int generator frame ID or str frame name"
            )))
        }
    }
}

#[pymethods]
impl PyGenTreeBuilder {
    #[new]
    #[pyo3(signature = (lab_name = "LAB", *, sqrt_s = None))]
    fn new(lab_name: &str, sqrt_s: Option<f64>) -> Self {
        let builder = match sqrt_s {
            Some(s) => GenTreeBuilder::new_pp(lab_name, s),
            None => GenTreeBuilder::new(lab_name),
        };
        let lab_id = builder.lab_frame();
        Self {
            inner: Some(builder),
            frame_names: vec![(lab_name.to_owned(), lab_id)],
        }
    }

    #[getter]
    fn lab_frame(&self) -> PyResult<usize> {
        self.inner
            .as_ref()
            .map(|b| b.lab_frame().0)
            .ok_or_else(|| rjr_value_err("GenTreeBuilder has already been built"))
    }

    fn add_decay_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
        mass: f64,
    ) -> PyResult<usize> {
        let pid = self.resolve_frame(parent, "parent")?;
        let id = self
            .builder_mut()?
            .add_decay_frame(name.clone(), pid, mass)
            .map_err(rjr_err_to_py)?;
        self.frame_names.push((name, id));
        Ok(id.0)
    }

    fn add_resonance_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
        pole_mass: f64,
        width: f64,
    ) -> PyResult<usize> {
        let pid = self.resolve_frame(parent, "parent")?;
        let id = self
            .builder_mut()?
            .add_resonance_frame(name.clone(), pid, pole_mass, width)
            .map_err(rjr_err_to_py)?;
        self.frame_names.push((name, id));
        Ok(id.0)
    }

    #[pyo3(signature = (frame, min, max = f64::INFINITY))]
    fn set_resonance_mass_range<'py>(
        mut slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        min: f64,
        max: f64,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let fid = slf.resolve_frame(frame, "frame")?;
        slf.builder_mut()?
            .set_resonance_mass_range(fid, min, max)
            .map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    #[pyo3(signature = (name, parent, mass = 0.0))]
    fn add_visible_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
        mass: f64,
    ) -> PyResult<usize> {
        let pid = self.resolve_frame(parent, "parent")?;
        let id = self
            .builder_mut()?
            .add_visible_frame(name.clone(), pid, mass)
            .map_err(rjr_err_to_py)?;
        self.frame_names.push((name, id));
        Ok(id.0)
    }

    #[pyo3(signature = (name, parent, mass = 0.0))]
    fn add_invisible_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
        mass: f64,
    ) -> PyResult<usize> {
        let pid = self.resolve_frame(parent, "parent")?;
        let id = self
            .builder_mut()?
            .add_invisible_frame(name.clone(), pid, mass)
            .map_err(rjr_err_to_py)?;
        self.frame_names.push((name, id));
        Ok(id.0)
    }

    fn set_visible_charge<'py>(
        mut slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        charge: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let fid = slf.resolve_frame(frame, "frame")?;
        let q = extract_charge(charge, "charge")?;
        slf.builder_mut()?
            .set_visible_charge(fid, q)
            .map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn set_visible_tags<'py>(
        mut slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        tags: u64,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let fid = slf.resolve_frame(frame, "frame")?;
        slf.builder_mut()?
            .set_visible_tags(fid, tags)
            .map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn set_lab_pt<'py>(
        mut slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let ms = extract_momentum_spec(spec, "spec")?;
        slf.builder_mut()?.set_lab_pt(ms).map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn set_lab_pz<'py>(
        mut slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let ms = extract_momentum_spec(spec, "spec")?;
        slf.builder_mut()?.set_lab_pz(ms).map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn set_lab_phi<'py>(
        mut slf: PyRefMut<'py, Self>,
        phi: Option<f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.builder_mut()?.set_lab_phi(phi).map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn set_pp_rapidity<'py>(
        mut slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let ms = extract_momentum_spec(spec, "spec")?;
        slf.builder_mut()?
            .set_pp_rapidity(ms)
            .map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn set_pp_feynman_x<'py>(
        mut slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let ms = extract_momentum_spec(spec, "spec")?;
        slf.builder_mut()?
            .set_pp_feynman_x(ms)
            .map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn set_pp_invariant_mass<'py>(
        mut slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let ms = extract_momentum_spec(spec, "spec")?;
        slf.builder_mut()?
            .set_pp_invariant_mass(ms)
            .map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn set_decay_cos_theta<'py>(
        mut slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let fid = slf.resolve_frame(frame, "frame")?;
        let ms = extract_momentum_spec(spec, "spec")?;
        slf.builder_mut()?
            .set_decay_cos_theta(fid, ms)
            .map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn set_decay_phi<'py>(
        mut slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let fid = slf.resolve_frame(frame, "frame")?;
        let ms = extract_momentum_spec(spec, "spec")?;
        slf.builder_mut()?
            .set_decay_phi(fid, ms)
            .map_err(rjr_err_to_py)?;
        Ok(slf)
    }

    fn build(&mut self) -> PyResult<PyGenTree> {
        let builder = self
            .inner
            .take()
            .ok_or_else(|| rjr_value_err("GenTreeBuilder has already been built"))?;
        let tree = builder.build().map_err(rjr_err_to_py)?;
        Ok(PyGenTree {
            inner: Arc::new(tree),
        })
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            Some(_) => format!("GenTreeBuilder(n_frames={})", self.frame_names.len()),
            None => "GenTreeBuilder(<built>)".to_owned(),
        }
    }
}

// ============================================================================
// GenTree
// ============================================================================

/// Validated, immutable, thread-safe RestFrames toy Monte Carlo generator tree.
#[pyclass(module = "hep_rjr.gen", name = "GenTree", frozen)]
#[derive(Debug, Clone)]
pub struct PyGenTree {
    pub(crate) inner: Arc<GenTree>,
}

impl PyGenTree {
    pub(crate) fn resolve_frame(
        &self,
        obj: &Bound<'_, PyAny>,
        arg_name: &str,
    ) -> PyResult<GenFrameId> {
        if let Ok(name) = obj.extract::<String>() {
            self.inner
                .frame_by_name(&name)
                .ok_or_else(|| unknown_id_err(format!("unknown generator frame name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(GenFrameId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int generator frame ID or str frame name"
            )))
        }
    }
}

#[pymethods]
impl PyGenTree {
    #[getter]
    fn lab_frame(&self) -> usize {
        self.inner.lab_frame().0
    }

    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    #[getter]
    fn pp_sqrt_s(&self) -> Option<f64> {
        self.inner.pp_sqrt_s()
    }

    #[getter]
    fn frame_names(&self) -> Vec<String> {
        self.inner.frames().map(|f| f.name().to_owned()).collect()
    }

    fn frame_by_name(&self, name: &str) -> Option<usize> {
        self.inner.frame_by_name(name).map(|id| id.0)
    }

    /// Returns a metadata dict for generator frame `frame` (ID or name).
    fn frame_info<'py>(
        &self,
        py: Python<'py>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fid = self.resolve_frame(frame, "frame")?;
        let info = self.inner.frame(fid).map_err(rjr_err_to_py)?;
        let d = PyDict::new(py);
        d.set_item("id", info.id().0)?;
        d.set_item("name", info.name())?;
        d.set_item("kind", gen_frame_kind_str(info.kind()))?;
        d.set_item("parent", info.parent().map(|p| p.0))?;
        let children: Vec<usize> = info.children().iter().map(|c| c.0).collect();
        d.set_item("children", children)?;
        d.set_item("mass", info.mass())?;
        d.set_item("pole_mass", info.pole_mass())?;
        d.set_item("width", info.width())?;
        d.set_item("mass_range", info.mass_range())?;
        d.set_item("charge", Py::new(py, PyCharge::from(info.charge()))?)?;
        d.set_item("tags", info.tags())?;
        Ok(d)
    }

    fn generate(&self, mut rng: PyRefMut<'_, PySeededRng>) -> PyResult<PyGeneratedEvent> {
        let ev = self.inner.generate(&mut rng.inner).map_err(rjr_err_to_py)?;
        Ok(PyGeneratedEvent { inner: ev })
    }

    #[pyo3(signature = (n, seed, *, parallel = false))]
    fn generate_batch(
        &self,
        py: Python<'_>,
        n: usize,
        seed: u64,
        parallel: bool,
    ) -> PyResult<Vec<PyGeneratedEvent>> {
        let tree = Arc::clone(&self.inner);
        let events = py
            .detach(move || {
                if parallel {
                    tree.generate_batch_par(n, seed)
                } else {
                    tree.generate_batch(n, seed)
                }
            })
            .map_err(rjr_err_to_py)?;
        Ok(events
            .into_iter()
            .map(|inner| PyGeneratedEvent { inner })
            .collect())
    }

    #[pyo3(signature = (pretty = false))]
    fn to_json(&self, pretty: bool) -> PyResult<String> {
        if pretty {
            serde_json::to_string_pretty(&*self.inner)
        } else {
            serde_json::to_string(&*self.inner)
        }
        .map_err(|e| rjr_value_err(format!("failed to serialize GenTree: {e}")))
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let tree: GenTree = serde_json::from_str(json_str)
            .map_err(|e| rjr_value_err(format!("failed to deserialize GenTree: {e}")))?;
        Ok(Self {
            inner: Arc::new(tree),
        })
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let json = self.to_json(false)?;
        let unpickle = py
            .import("hep_rjr._hep_rjr")?
            .getattr("_unpickle_gen_tree")?;
        let args = PyTuple::new(py, [json])?;
        PyTuple::new(py, [unpickle.into_any(), args.into_any()])
    }

    fn __repr__(&self) -> String {
        match self.inner.pp_sqrt_s() {
            Some(s) => format!(
                "GenTree(n_frames={}, pp_sqrt_s={s:.2})",
                self.inner.n_frames()
            ),
            None => format!("GenTree(n_frames={})", self.inner.n_frames()),
        }
    }
}

#[pyfunction]
fn _unpickle_gen_tree(json_str: &str) -> PyResult<PyGenTree> {
    PyGenTree::from_json(json_str)
}

// ============================================================================
// EventMapping
// ============================================================================

#[derive(Debug, Clone)]
enum PyGenFrameKey {
    Id(GenFrameId),
    Name(String),
}

impl PyGenFrameKey {
    fn extract(
        obj: &Bound<'_, PyAny>,
        gen_tree: Option<&GenTree>,
        arg_name: &str,
    ) -> PyResult<Self> {
        if let Ok(name) = obj.extract::<String>() {
            if let Some(gt) = gen_tree {
                let fid = gt.frame_by_name(&name).ok_or_else(|| {
                    unknown_id_err(format!("unknown generator frame name {name:?}"))
                })?;
                Ok(Self::Id(fid))
            } else {
                Ok(Self::Name(name))
            }
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(Self::Id(GenFrameId(id)))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int generator frame ID or str frame name"
            )))
        }
    }

    fn resolve_event(&self, ev: &GeneratedEvent) -> PyResult<GenFrameId> {
        match self {
            Self::Id(id) => Ok(*id),
            Self::Name(name) => ev
                .frame_by_name(name)
                .ok_or_else(|| unknown_id_err(format!("unknown generator frame name {name:?}"))),
        }
    }
}

#[derive(Debug, Clone)]
struct PyCombMapSpec {
    group: GroupId,
    entries: Vec<(PyGenFrameKey, FrameId)>,
    sort_by_pt: bool,
}

/// Mapping from truth generator frames (`GenTree`) to reconstruction frames and
/// groups (`LabTree`).
///
/// Pass optional `gen_tree` and/or `reco_tree` to resolve string frame and
/// group names automatically; integer IDs are always accepted without trees.
#[pyclass(module = "hep_rjr.gen", name = "EventMapping")]
#[derive(Debug)]
pub struct PyEventMapping {
    gen_tree: Option<Arc<GenTree>>,
    reco_tree: Option<Py<PyLabTree>>,
    visible_maps: Vec<(PyGenFrameKey, FrameId)>,
    combinatoric_maps: Vec<PyCombMapSpec>,
    invisible_maps: Vec<(GroupId, Vec<PyGenFrameKey>)>,
}

impl PyEventMapping {
    fn resolve_gen_key(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<PyGenFrameKey> {
        PyGenFrameKey::extract(obj, self.gen_tree.as_deref(), arg_name)
    }

    fn resolve_reco_frame(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        arg_name: &str,
    ) -> PyResult<FrameId> {
        if let Some(rt) = &self.reco_tree {
            return rt.bind(py).borrow().resolve_frame(obj, arg_name);
        }
        if let Ok(id) = obj.extract::<usize>() {
            Ok(FrameId(id))
        } else if obj.extract::<String>().is_ok() {
            Err(rjr_value_err(format!(
                "{arg_name}: str reconstruction frame name requires passing reco_tree=... to EventMapping(...), or pass an int FrameId"
            )))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int FrameId or str frame name"
            )))
        }
    }

    fn resolve_reco_group(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        arg_name: &str,
    ) -> PyResult<GroupId> {
        if let Some(rt) = &self.reco_tree {
            return rt.bind(py).borrow().resolve_group(obj, arg_name);
        }
        if let Ok(id) = obj.extract::<usize>() {
            Ok(GroupId(id))
        } else if obj.extract::<String>().is_ok() {
            Err(rjr_value_err(format!(
                "{arg_name}: str reconstruction group name requires passing reco_tree=... to EventMapping(...), or pass an int GroupId"
            )))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int GroupId or str group name"
            )))
        }
    }

    fn to_rust_for_event(&self, ev: &GeneratedEvent) -> PyResult<EventMapping> {
        let mut out = EventMapping::new();
        for (gk, rf) in &self.visible_maps {
            out.map_visible(gk.resolve_event(ev)?, *rf);
        }
        for spec in &self.combinatoric_maps {
            let mut entries = Vec::with_capacity(spec.entries.len());
            for (gk, rf) in &spec.entries {
                entries.push((gk.resolve_event(ev)?, *rf));
            }
            out.map_combinatoric(spec.group, &entries, spec.sort_by_pt);
        }
        for (grp, gks) in &self.invisible_maps {
            let mut gids = Vec::with_capacity(gks.len());
            for gk in gks {
                gids.push(gk.resolve_event(ev)?);
            }
            out.map_invisible(*grp, &gids);
        }
        Ok(out)
    }
}

#[pymethods]
impl PyEventMapping {
    #[new]
    #[pyo3(signature = (gen_tree = None, reco_tree = None))]
    fn new(gen_tree: Option<PyRef<'_, PyGenTree>>, reco_tree: Option<Py<PyLabTree>>) -> Self {
        Self {
            gen_tree: gen_tree.map(|g| Arc::clone(&g.inner)),
            reco_tree,
            visible_maps: Vec::new(),
            combinatoric_maps: Vec::new(),
            invisible_maps: Vec::new(),
        }
    }

    fn map_visible<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        gen_frame: &Bound<'_, PyAny>,
        reco_frame: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let gk = slf.resolve_gen_key(gen_frame, "gen_frame")?;
        let rf = slf.resolve_reco_frame(py, reco_frame, "reco_frame")?;
        if let Some(entry) = slf.visible_maps.iter_mut().find(|(_, r)| *r == rf) {
            entry.0 = gk;
        } else {
            slf.visible_maps.push((gk, rf));
        }
        Ok(slf)
    }

    #[pyo3(signature = (group, entries, *, sort_by_pt = false))]
    fn map_combinatoric<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        group: &Bound<'_, PyAny>,
        entries: &Bound<'_, PyAny>,
        sort_by_pt: bool,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let gid = slf.resolve_reco_group(py, group, "group")?;
        let mut parsed = Vec::new();
        for (idx, item) in entries
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err(
                    "entries: expected iterable of (gen_frame, reco_frame) 2-tuples",
                )
            })?
            .enumerate()
        {
            let item = item?;
            let pair: (Bound<'_, PyAny>, Bound<'_, PyAny>) = item.extract().map_err(|_| {
                PyTypeError::new_err(format!(
                    "entries[{idx}]: expected (gen_frame, reco_frame) 2-tuple"
                ))
            })?;
            let gk = slf.resolve_gen_key(&pair.0, &format!("entries[{idx}][0]"))?;
            let rf = slf.resolve_reco_frame(py, &pair.1, &format!("entries[{idx}][1]"))?;
            parsed.push((gk, rf));
        }
        if let Some(existing) = slf.combinatoric_maps.iter_mut().find(|m| m.group == gid) {
            existing.entries = parsed;
            existing.sort_by_pt = sort_by_pt;
        } else {
            slf.combinatoric_maps.push(PyCombMapSpec {
                group: gid,
                entries: parsed,
                sort_by_pt,
            });
        }
        Ok(slf)
    }

    fn add_combinatoric_entry<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        group: &Bound<'_, PyAny>,
        gen_frame: &Bound<'_, PyAny>,
        reco_frame: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let gid = slf.resolve_reco_group(py, group, "group")?;
        let gk = slf.resolve_gen_key(gen_frame, "gen_frame")?;
        let rf = slf.resolve_reco_frame(py, reco_frame, "reco_frame")?;
        if let Some(existing) = slf.combinatoric_maps.iter_mut().find(|m| m.group == gid) {
            existing.entries.push((gk, rf));
        } else {
            slf.combinatoric_maps.push(PyCombMapSpec {
                group: gid,
                entries: vec![(gk, rf)],
                sort_by_pt: false,
            });
        }
        Ok(slf)
    }

    fn set_combinatoric_sort_by_pt<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        group: &Bound<'_, PyAny>,
        sort_by_pt: bool,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let gid = slf.resolve_reco_group(py, group, "group")?;
        if let Some(existing) = slf.combinatoric_maps.iter_mut().find(|m| m.group == gid) {
            existing.sort_by_pt = sort_by_pt;
        } else {
            slf.combinatoric_maps.push(PyCombMapSpec {
                group: gid,
                entries: Vec::new(),
                sort_by_pt,
            });
        }
        Ok(slf)
    }

    fn map_invisible<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        group: &Bound<'_, PyAny>,
        gen_frames: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let gid = slf.resolve_reco_group(py, group, "group")?;
        let mut gks = Vec::new();
        for (idx, item) in gen_frames
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err("gen_frames: expected iterable of gen frame IDs or names")
            })?
            .enumerate()
        {
            let item = item?;
            gks.push(slf.resolve_gen_key(&item, &format!("gen_frames[{idx}]"))?);
        }
        if let Some(existing) = slf.invisible_maps.iter_mut().find(|(g, _)| *g == gid) {
            existing.1 = gks;
        } else {
            slf.invisible_maps.push((gid, gks));
        }
        Ok(slf)
    }

    fn __repr__(&self) -> String {
        format!(
            "EventMapping(visible={}, combinatoric={}, invisible={})",
            self.visible_maps.len(),
            self.combinatoric_maps.len(),
            self.invisible_maps.len()
        )
    }
}

// ============================================================================
// GeneratedEvent & MappedEvent
// ============================================================================

/// Truth-level kinematics of a single generated Monte Carlo event.
#[pyclass(module = "hep_rjr.gen", name = "GeneratedEvent", frozen)]
#[derive(Debug, Clone)]
pub struct PyGeneratedEvent {
    pub(crate) inner: GeneratedEvent,
}

impl PyGeneratedEvent {
    fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<GenFrameId> {
        if let Ok(name) = obj.extract::<String>() {
            self.inner
                .frame_by_name(&name)
                .ok_or_else(|| unknown_id_err(format!("unknown generator frame name {name:?}")))
        } else if let Ok(id) = obj.extract::<usize>() {
            Ok(GenFrameId(id))
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int generator frame ID or str frame name"
            )))
        }
    }
}

#[pymethods]
impl PyGeneratedEvent {
    #[getter]
    fn lab_frame(&self) -> usize {
        self.inner.lab_frame().0
    }

    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }

    #[getter]
    fn frame_names(&self) -> Vec<String> {
        (0..self.inner.n_frames())
            .filter_map(|i| self.inner.frame_name(GenFrameId(i)).ok().map(str::to_owned))
            .collect()
    }

    fn frame_name(&self, frame: &Bound<'_, PyAny>) -> PyResult<String> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner
            .frame_name(fid)
            .map(str::to_owned)
            .map_err(rjr_err_to_py)
    }

    fn frame_by_name(&self, name: &str) -> Option<usize> {
        self.inner.frame_by_name(name).map(|id| id.0)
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
        let rid = self.resolve_frame(ref_frame, "ref_frame")?;
        self.inner
            .four_vector_in(fid, rid)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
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

    fn tags(&self, frame: &Bound<'_, PyAny>) -> PyResult<u64> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner.tags(fid).map_err(rjr_err_to_py)
    }

    fn met(&self) -> PyVec3 {
        PyVec3::from(self.inner.met())
    }

    fn invisible_momentum_sum(&self) -> PyFourVector {
        PyFourVector::from(self.inner.invisible_momentum_sum())
    }

    fn visible_four_vectors(&self) -> Vec<(usize, PyFourVector)> {
        self.inner
            .visible_four_vectors()
            .into_iter()
            .map(|(id, p)| (id.0, PyFourVector::from(p)))
            .collect()
    }

    fn invisible_four_vectors(&self) -> Vec<(usize, PyFourVector)> {
        self.inner
            .invisible_four_vectors()
            .into_iter()
            .map(|(id, p)| (id.0, PyFourVector::from(p)))
            .collect()
    }

    fn cos_decay_angle(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        let fid = self.resolve_frame(frame, "frame")?;
        self.inner.cos_decay_angle(fid).map_err(rjr_err_to_py)
    }

    fn to_event_data(&self, mapping: PyRef<'_, PyEventMapping>) -> PyResult<PyMappedEvent> {
        let rust_map = mapping.to_rust_for_event(&self.inner)?;
        let mapped = self.inner.to_event_data(&rust_map).map_err(rjr_err_to_py)?;
        Ok(PyMappedEvent { inner: mapped })
    }

    fn __repr__(&self) -> String {
        let m = self.inner.mass(self.inner.lab_frame()).unwrap_or(f64::NAN);
        let met = self.inner.met().perp();
        format!(
            "GeneratedEvent(n_frames={}, root_mass={m:.2}, met={met:.2})",
            self.inner.n_frames()
        )
    }
}

/// Reconstruction `EventData` paired with truth combinatoric assignments for
/// measuring combinatoric efficiency directly against a `SolvedTree`.
#[pyclass(module = "hep_rjr.gen", name = "MappedEvent", frozen)]
#[derive(Debug, Clone)]
pub struct PyMappedEvent {
    inner: MappedEvent,
}

#[pymethods]
impl PyMappedEvent {
    #[getter]
    fn event(&self) -> PyEventData {
        PyEventData::from_rust(self.inner.event.clone())
    }

    #[getter]
    fn truth_group_assignments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for rec in &self.inner.truth_group_assignments {
            let d = PyDict::new(py);
            d.set_item("group", rec.group.0)?;
            let input_truth: Vec<(usize, usize)> =
                rec.input_truth.iter().map(|(g, r)| (g.0, r.0)).collect();
            d.set_item("input_truth", input_truth)?;
            d.set_item("truth_to_input", rec.truth_to_input.clone())?;
            out.append(d)?;
        }
        Ok(out)
    }

    fn matches_group(
        &self,
        solved: PyRef<'_, PySolvedTree>,
        group: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let gid = solved.resolve_group(group, "group")?;
        self.inner
            .matches_group(solved.inner(), gid)
            .map_err(rjr_err_to_py)
    }

    fn matches_group_up_to_swap(
        &self,
        solved: PyRef<'_, PySolvedTree>,
        group: &Bound<'_, PyAny>,
        swap_pairs: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let gid = solved.resolve_group(group, "group")?;
        let mut pairs: Vec<(FrameId, FrameId)> = Vec::new();
        for (idx, item) in swap_pairs
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err("swap_pairs: expected iterable of (frame_a, frame_b) 2-tuples")
            })?
            .enumerate()
        {
            let item = item?;
            let pair: (Bound<'_, PyAny>, Bound<'_, PyAny>) = item.extract().map_err(|_| {
                PyTypeError::new_err(format!(
                    "swap_pairs[{idx}]: expected (frame_a, frame_b) 2-tuple"
                ))
            })?;
            let fa = solved.resolve_frame(&pair.0, &format!("swap_pairs[{idx}][0]"))?;
            let fb = solved.resolve_frame(&pair.1, &format!("swap_pairs[{idx}][1]"))?;
            pairs.push((fa, fb));
        }
        self.inner
            .matches_group_up_to_swap(solved.inner(), gid, &pairs)
            .map_err(rjr_err_to_py)
    }

    fn matches_all(&self, solved: PyRef<'_, PySolvedTree>) -> PyResult<bool> {
        self.inner
            .matches_all(solved.inner())
            .map_err(rjr_err_to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "MappedEvent(n_combinatoric_groups={})",
            self.inner.truth_group_assignments.len()
        )
    }
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = parent.py();
    let gen_mod = PyModule::new(py, "gen")?;
    gen_mod.add_class::<PySeededRng>()?;
    gen_mod.add_class::<PyMomentumSpec>()?;
    gen_mod.add_class::<PyGenTreeBuilder>()?;
    gen_mod.add_class::<PyGenTree>()?;
    gen_mod.add_class::<PyGeneratedEvent>()?;
    gen_mod.add_class::<PyEventMapping>()?;
    gen_mod.add_class::<PyMappedEvent>()?;
    gen_mod.add(
        "__all__",
        vec![
            "SeededRng",
            "MomentumSpec",
            "GenTreeBuilder",
            "GenTree",
            "GeneratedEvent",
            "EventMapping",
            "MappedEvent",
        ],
    )?;
    parent.add_submodule(&gen_mod)?;
    parent.add_function(wrap_pyfunction!(_unpickle_gen_tree, parent)?)?;
    Ok(())
}
