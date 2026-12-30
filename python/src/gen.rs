use std::sync::Arc;

use hep_rjr::engine::{FrameId, GroupId};
use hep_rjr::gen::{
    EventMapping, GenFrameId, GenFrameKind, GenTree, GenTreeBuilder, GeneratedEvent, MappedEvent,
    MomentumSpec, SeededRng,
};
use hep_rjr::{FourVector, RjrError};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyTuple};

use crate::convert::{
    extract_charge, rjr_err_to_py, rjr_value_err, NameOrId, PyCharge, PyFourVector, PyVec3,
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

/// Extracts an `int` generator frame ID or a `str` frame name.
fn extract_frame_key(obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<NameOrId> {
    obj.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{arg_name}: expected int generator frame ID or str frame name"
        ))
    })
}

fn resolve_frame_key(
    key: &NameOrId,
    by_name: impl FnOnce(&str) -> Option<GenFrameId>,
) -> PyResult<GenFrameId> {
    key.resolve("generator frame", GenFrameId, by_name)
}

/// Iterates over the 2-tuples in argument `arg_name`; `pair` describes one of them in errors.
fn iter_pairs<'py>(
    pairs: &Bound<'py, PyAny>,
    arg_name: &'static str,
    pair: &'static str,
) -> PyResult<impl Iterator<Item = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>>> {
    let items = pairs.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("{arg_name}: expected iterable of {pair} 2-tuples"))
    })?;
    Ok(items.enumerate().map(move |(idx, item)| {
        item?.extract().map_err(|_| {
            PyTypeError::new_err(format!("{arg_name}[{idx}]: expected {pair} 2-tuple"))
        })
    }))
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
    if !obj.is_instance_of::<PyBool>() {
        if let Ok(value) = obj.extract::<f64>() {
            return Ok(MomentumSpec::Fixed(value));
        }
    }
    if let Ok(items) = obj.cast::<PyTuple>() {
        return parse_momentum_spec(&items.iter().collect::<Vec<_>>(), arg_name);
    }
    if let Ok(items) = obj.cast::<PyList>() {
        return parse_momentum_spec(&items.iter().collect::<Vec<_>>(), arg_name);
    }
    Err(PyTypeError::new_err(format!(
        "{arg_name}: expected MomentumSpec, float, or ('fixed'|'exponential'|'uniform'|'gaussian', ...)"
    )))
}

/// Parses `(kind, *parameters)`.
fn parse_momentum_spec(items: &[Bound<'_, PyAny>], arg_name: &str) -> PyResult<MomentumSpec> {
    let error = |message: &str| Err(rjr_value_err(format!("{arg_name}: {message}")));
    let [kind, parameters @ ..] = items else {
        return error("empty momentum spec");
    };
    let kind: String = kind.extract().map_err(|_| {
        PyTypeError::new_err(format!(
            "{arg_name}: tuple spec first element must be distribution name str"
        ))
    })?;
    match (kind.to_ascii_lowercase().as_str(), parameters) {
        ("fixed", [value]) => Ok(MomentumSpec::Fixed(value.extract()?)),
        ("fixed", _) => error("'fixed' spec requires (kind, value)"),
        ("exponential" | "exp", [mean]) => Ok(MomentumSpec::Exponential {
            mean: mean.extract()?,
        }),
        ("exponential" | "exp", _) => error("'exponential' spec requires (kind, mean)"),
        ("uniform", [min, max]) => Ok(MomentumSpec::Uniform {
            min: min.extract()?,
            max: max.extract()?,
        }),
        ("uniform", _) => error("'uniform' spec requires (kind, min, max)"),
        ("gaussian" | "normal", [mean, sigma]) => Ok(MomentumSpec::Gaussian {
            mean: mean.extract()?,
            sigma: sigma.extract()?,
        }),
        ("gaussian" | "normal", _) => error("'gaussian' spec requires (kind, mean, sigma)"),
        (other, _) => error(&format!(
            "unknown MomentumSpec kind {other:?}; expected 'fixed', 'exponential', 'uniform', or 'gaussian'"
        )),
    }
}

// ============================================================================
// GenTreeBuilder
// ============================================================================

/// Fluent builder for constructing a deterministic RestFrames toy Monte Carlo
/// generator decay tree (`GenTree`).
#[pyclass(module = "hep_rjr.gen", name = "GenTreeBuilder")]
pub struct PyGenTreeBuilder {
    /// `None` once built.
    inner: Option<GenTreeBuilder>,
    /// Frame names, indexed by frame ID.
    frame_names: Vec<String>,
}

impl PyGenTreeBuilder {
    fn builder_mut(&mut self) -> PyResult<&mut GenTreeBuilder> {
        self.inner.as_mut().ok_or_else(already_built)
    }

    fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<GenFrameId> {
        resolve_frame_key(&extract_frame_key(obj, arg_name)?, |name| {
            self.frame_names
                .iter()
                .position(|n| n == name)
                .map(GenFrameId)
        })
    }

    /// Adds a frame below `parent` and returns its ID.
    fn add_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
        add: impl FnOnce(&mut GenTreeBuilder, String, GenFrameId) -> Result<GenFrameId, RjrError>,
    ) -> PyResult<usize> {
        let parent = self.resolve_frame(parent, "parent")?;
        let frame = add(self.builder_mut()?, name.clone(), parent).map_err(rjr_err_to_py)?;
        self.frame_names.push(name);
        Ok(frame.0)
    }

    /// Applies a setter and returns the Python builder for chaining.
    fn configure<'py>(
        mut slf: PyRefMut<'py, Self>,
        set: impl FnOnce(&mut GenTreeBuilder) -> Result<&mut GenTreeBuilder, RjrError>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        set(slf.builder_mut()?).map_err(rjr_err_to_py)?;
        Ok(slf)
    }
}

fn already_built() -> PyErr {
    rjr_value_err("GenTreeBuilder has already been built")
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
        Self {
            inner: Some(builder),
            frame_names: vec![lab_name.to_owned()],
        }
    }

    #[getter]
    fn lab_frame(&self) -> PyResult<usize> {
        let builder = self.inner.as_ref().ok_or_else(already_built)?;
        Ok(builder.lab_frame().0)
    }

    fn add_decay_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
        mass: f64,
    ) -> PyResult<usize> {
        self.add_frame(name, parent, |builder, name, parent| {
            builder.add_decay_frame(name, parent, mass)
        })
    }

    fn add_resonance_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
        pole_mass: f64,
        width: f64,
    ) -> PyResult<usize> {
        self.add_frame(name, parent, |builder, name, parent| {
            builder.add_resonance_frame(name, parent, pole_mass, width)
        })
    }

    #[pyo3(signature = (frame, min, max = f64::INFINITY))]
    fn set_resonance_mass_range<'py>(
        slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        min: f64,
        max: f64,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let frame = slf.resolve_frame(frame, "frame")?;
        Self::configure(slf, |builder| {
            builder.set_resonance_mass_range(frame, min, max)
        })
    }

    #[pyo3(signature = (name, parent, mass = 0.0))]
    fn add_visible_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
        mass: f64,
    ) -> PyResult<usize> {
        self.add_frame(name, parent, |builder, name, parent| {
            builder.add_visible_frame(name, parent, mass)
        })
    }

    #[pyo3(signature = (name, parent, mass = 0.0))]
    fn add_invisible_frame(
        &mut self,
        name: String,
        parent: &Bound<'_, PyAny>,
        mass: f64,
    ) -> PyResult<usize> {
        self.add_frame(name, parent, |builder, name, parent| {
            builder.add_invisible_frame(name, parent, mass)
        })
    }

    fn set_visible_charge<'py>(
        slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        charge: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let frame = slf.resolve_frame(frame, "frame")?;
        let charge = extract_charge(charge, "charge")?;
        Self::configure(slf, |builder| builder.set_visible_charge(frame, charge))
    }

    fn set_visible_tags<'py>(
        slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        tags: u64,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let frame = slf.resolve_frame(frame, "frame")?;
        Self::configure(slf, |builder| builder.set_visible_tags(frame, tags))
    }

    fn set_lab_pt<'py>(
        slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let spec = extract_momentum_spec(spec, "spec")?;
        Self::configure(slf, |builder| builder.set_lab_pt(spec))
    }

    fn set_lab_pz<'py>(
        slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let spec = extract_momentum_spec(spec, "spec")?;
        Self::configure(slf, |builder| builder.set_lab_pz(spec))
    }

    fn set_lab_phi<'py>(
        slf: PyRefMut<'py, Self>,
        phi: Option<f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::configure(slf, |builder| builder.set_lab_phi(phi))
    }

    fn set_pp_rapidity<'py>(
        slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let spec = extract_momentum_spec(spec, "spec")?;
        Self::configure(slf, |builder| builder.set_pp_rapidity(spec))
    }

    fn set_pp_feynman_x<'py>(
        slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let spec = extract_momentum_spec(spec, "spec")?;
        Self::configure(slf, |builder| builder.set_pp_feynman_x(spec))
    }

    fn set_pp_invariant_mass<'py>(
        slf: PyRefMut<'py, Self>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let spec = extract_momentum_spec(spec, "spec")?;
        Self::configure(slf, |builder| builder.set_pp_invariant_mass(spec))
    }

    fn set_decay_cos_theta<'py>(
        slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let frame = slf.resolve_frame(frame, "frame")?;
        let spec = extract_momentum_spec(spec, "spec")?;
        Self::configure(slf, |builder| builder.set_decay_cos_theta(frame, spec))
    }

    fn set_decay_phi<'py>(
        slf: PyRefMut<'py, Self>,
        frame: &Bound<'_, PyAny>,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let frame = slf.resolve_frame(frame, "frame")?;
        let spec = extract_momentum_spec(spec, "spec")?;
        Self::configure(slf, |builder| builder.set_decay_phi(frame, spec))
    }

    fn build(&mut self) -> PyResult<PyGenTree> {
        let builder = self.inner.take().ok_or_else(already_built)?;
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
    fn resolve_frame(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<GenFrameId> {
        resolve_frame_key(&extract_frame_key(obj, arg_name)?, |name| {
            self.inner.frame_by_name(name)
        })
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
        d.set_item("charge", PyCharge::from(info.charge()))?;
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

    fn __reduce__(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, (String,))> {
        let unpickle = py
            .import("hep_rjr._hep_rjr")?
            .getattr("_unpickle_gen_tree")?;
        Ok((unpickle.unbind(), (self.to_json(false)?,)))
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

/// Generator frame -> reconstruction frame entries of one combinatoric group.
#[derive(Debug)]
struct CombinatoricMap {
    group: GroupId,
    entries: Vec<(NameOrId, FrameId)>,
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
    // Without a `gen_tree`, generator frame names are looked up in each generated event.
    visible_maps: Vec<(NameOrId, FrameId)>,
    combinatoric_maps: Vec<CombinatoricMap>,
    invisible_maps: Vec<(GroupId, Vec<NameOrId>)>,
}

impl PyEventMapping {
    /// Extracts a generator frame, already resolved to its ID if there is a `gen_tree`.
    fn gen_frame_key(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<NameOrId> {
        let key = extract_frame_key(obj, arg_name)?;
        match &self.gen_tree {
            Some(tree) => {
                let frame = resolve_frame_key(&key, |name| tree.frame_by_name(name))?;
                Ok(NameOrId::Id(frame.0))
            }
            None => Ok(key),
        }
    }

    fn resolve_reco_frame(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        arg_name: &str,
    ) -> PyResult<FrameId> {
        match &self.reco_tree {
            Some(tree) => tree.bind(py).borrow().resolve_frame(obj, arg_name),
            None => extract_reco_id(obj, arg_name, "frame", "FrameId").map(FrameId),
        }
    }

    fn resolve_reco_group(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        arg_name: &str,
    ) -> PyResult<GroupId> {
        match &self.reco_tree {
            Some(tree) => tree.bind(py).borrow().resolve_group(obj, arg_name),
            None => extract_reco_id(obj, arg_name, "group", "GroupId").map(GroupId),
        }
    }

    /// Returns the map of a combinatoric group, creating an empty one if needed.
    fn combinatoric_map(&mut self, group: GroupId) -> &mut CombinatoricMap {
        let index = self.combinatoric_maps.iter().position(|m| m.group == group);
        let index = index.unwrap_or_else(|| {
            self.combinatoric_maps.push(CombinatoricMap {
                group,
                entries: Vec::new(),
                sort_by_pt: false,
            });
            self.combinatoric_maps.len() - 1
        });
        &mut self.combinatoric_maps[index]
    }

    fn resolve_for_event(&self, event: &GeneratedEvent) -> PyResult<EventMapping> {
        let gen_frame = |key| resolve_frame_key(key, |name| event.frame_by_name(name));
        let mut mapping = EventMapping::new();
        for (key, reco_frame) in &self.visible_maps {
            mapping.map_visible(gen_frame(key)?, *reco_frame);
        }
        for map in &self.combinatoric_maps {
            let entries = map
                .entries
                .iter()
                .map(|(key, reco_frame)| Ok((gen_frame(key)?, *reco_frame)))
                .collect::<PyResult<Vec<_>>>()?;
            mapping.map_combinatoric(map.group, &entries, map.sort_by_pt);
        }
        for (group, keys) in &self.invisible_maps {
            let gen_frames = keys.iter().map(gen_frame).collect::<PyResult<Vec<_>>>()?;
            mapping.map_invisible(*group, &gen_frames);
        }
        Ok(mapping)
    }
}

/// Extracts an `int` reconstruction frame or group ID when no tree is available to look up names.
fn extract_reco_id(
    obj: &Bound<'_, PyAny>,
    arg_name: &str,
    kind: &str,
    id_type: &str,
) -> PyResult<usize> {
    match obj.extract() {
        Ok(NameOrId::Id(id)) => Ok(id),
        Ok(NameOrId::Name(_)) => Err(rjr_value_err(format!(
            "{arg_name}: str reconstruction {kind} name requires passing reco_tree=... to EventMapping(...), or pass an int {id_type}"
        ))),
        Err(_) => Err(PyTypeError::new_err(format!(
            "{arg_name}: expected int {id_type} or str {kind} name"
        ))),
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
        let gen_key = slf.gen_frame_key(gen_frame, "gen_frame")?;
        let reco_frame = slf.resolve_reco_frame(py, reco_frame, "reco_frame")?;
        match slf.visible_maps.iter_mut().find(|(_, r)| *r == reco_frame) {
            Some((existing_key, _)) => *existing_key = gen_key,
            None => slf.visible_maps.push((gen_key, reco_frame)),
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
        let group = slf.resolve_reco_group(py, group, "group")?;
        let entries = iter_pairs(entries, "entries", "(gen_frame, reco_frame)")?
            .enumerate()
            .map(|(idx, pair)| {
                let (gen_frame, reco_frame) = pair?;
                let gen_key = slf.gen_frame_key(&gen_frame, &format!("entries[{idx}][0]"))?;
                let reco_frame =
                    slf.resolve_reco_frame(py, &reco_frame, &format!("entries[{idx}][1]"))?;
                Ok((gen_key, reco_frame))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let map = slf.combinatoric_map(group);
        map.entries = entries;
        map.sort_by_pt = sort_by_pt;
        Ok(slf)
    }

    fn add_combinatoric_entry<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        group: &Bound<'_, PyAny>,
        gen_frame: &Bound<'_, PyAny>,
        reco_frame: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let group = slf.resolve_reco_group(py, group, "group")?;
        let gen_key = slf.gen_frame_key(gen_frame, "gen_frame")?;
        let reco_frame = slf.resolve_reco_frame(py, reco_frame, "reco_frame")?;
        slf.combinatoric_map(group)
            .entries
            .push((gen_key, reco_frame));
        Ok(slf)
    }

    fn set_combinatoric_sort_by_pt<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        group: &Bound<'_, PyAny>,
        sort_by_pt: bool,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let group = slf.resolve_reco_group(py, group, "group")?;
        slf.combinatoric_map(group).sort_by_pt = sort_by_pt;
        Ok(slf)
    }

    fn map_invisible<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        group: &Bound<'_, PyAny>,
        gen_frames: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let group = slf.resolve_reco_group(py, group, "group")?;
        let gen_keys = gen_frames
            .try_iter()
            .map_err(|_| {
                PyTypeError::new_err("gen_frames: expected iterable of gen frame IDs or names")
            })?
            .enumerate()
            .map(|(idx, item)| slf.gen_frame_key(&item?, &format!("gen_frames[{idx}]")))
            .collect::<PyResult<Vec<_>>>()?;
        match slf.invisible_maps.iter_mut().find(|(g, _)| *g == group) {
            Some((_, existing_keys)) => *existing_keys = gen_keys,
            None => slf.invisible_maps.push((group, gen_keys)),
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
        resolve_frame_key(&extract_frame_key(obj, arg_name)?, |name| {
            self.inner.frame_by_name(name)
        })
    }

    /// Evaluates a quantity of one frame.
    fn eval<T>(
        &self,
        quantity: impl Fn(&GeneratedEvent, GenFrameId) -> Result<T, RjrError>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<T> {
        let frame = self.resolve_frame(frame, "frame")?;
        quantity(&self.inner, frame).map_err(rjr_err_to_py)
    }
}

fn four_vectors_by_frame(vectors: Vec<(GenFrameId, FourVector)>) -> Vec<(usize, PyFourVector)> {
    vectors
        .into_iter()
        .map(|(id, p)| (id.0, p.into()))
        .collect()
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
        self.eval(GeneratedEvent::four_vector, frame)
            .map(PyFourVector::from)
    }

    fn four_vector_in(
        &self,
        frame: &Bound<'_, PyAny>,
        ref_frame: &Bound<'_, PyAny>,
    ) -> PyResult<PyFourVector> {
        let frame = self.resolve_frame(frame, "frame")?;
        let ref_frame = self.resolve_frame(ref_frame, "ref_frame")?;
        self.inner
            .four_vector_in(frame, ref_frame)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
    }

    fn mass(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.eval(GeneratedEvent::mass, frame)
    }

    fn charge(&self, frame: &Bound<'_, PyAny>) -> PyResult<PyCharge> {
        self.eval(GeneratedEvent::charge, frame).map(PyCharge::from)
    }

    fn tags(&self, frame: &Bound<'_, PyAny>) -> PyResult<u64> {
        self.eval(GeneratedEvent::tags, frame)
    }

    fn met(&self) -> PyVec3 {
        PyVec3::from(self.inner.met())
    }

    fn invisible_momentum_sum(&self) -> PyFourVector {
        PyFourVector::from(self.inner.invisible_momentum_sum())
    }

    fn visible_four_vectors(&self) -> Vec<(usize, PyFourVector)> {
        four_vectors_by_frame(self.inner.visible_four_vectors())
    }

    fn invisible_four_vectors(&self) -> Vec<(usize, PyFourVector)> {
        four_vectors_by_frame(self.inner.invisible_four_vectors())
    }

    fn cos_decay_angle(&self, frame: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.eval(GeneratedEvent::cos_decay_angle, frame)
    }

    fn to_event_data(&self, mapping: PyRef<'_, PyEventMapping>) -> PyResult<PyMappedEvent> {
        let mapping = mapping.resolve_for_event(&self.inner)?;
        let mapped = self.inner.to_event_data(&mapping).map_err(rjr_err_to_py)?;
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
        self.inner.event.clone().into()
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
            .matches_group(&solved.inner, gid)
            .map_err(rjr_err_to_py)
    }

    fn matches_group_up_to_swap(
        &self,
        solved: PyRef<'_, PySolvedTree>,
        group: &Bound<'_, PyAny>,
        swap_pairs: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let gid = solved.resolve_group(group, "group")?;
        let pairs = iter_pairs(swap_pairs, "swap_pairs", "(frame_a, frame_b)")?
            .enumerate()
            .map(|(idx, pair)| {
                let (a, b) = pair?;
                Ok((
                    solved.resolve_frame(&a, &format!("swap_pairs[{idx}][0]"))?,
                    solved.resolve_frame(&b, &format!("swap_pairs[{idx}][1]"))?,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.inner
            .matches_group_up_to_swap(&solved.inner, gid, &pairs)
            .map_err(rjr_err_to_py)
    }

    fn matches_all(&self, solved: PyRef<'_, PySolvedTree>) -> PyResult<bool> {
        self.inner.matches_all(&solved.inner).map_err(rjr_err_to_py)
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
