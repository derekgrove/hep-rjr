//! Python custom jigsaw rules: read-only event snapshots for the callbacks and the adapters that
//! implement the engine's rule traits, entirely in safe code.

use std::fmt::Display;
use std::sync::{mpsc, Mutex};

use hep_rjr::engine::{
    CombinatoricObject, CombinatoricRule, CombinatoricRuleContext, CombinatoricSolveContext,
    InvisibleRule, InvisibleRuleContext,
};
use hep_rjr::lorentz::clamp_nonneg;
use hep_rjr::{Charge, FourVector, RjrError, Vec3};
use pyo3::prelude::*;

use super::event::PyCombinatoricObject;
use crate::convert::{
    extract_four_vectors, rjr_err_to_py, rjr_value_err, PyCharge, PyFourVector, PyVec3,
};

/// Converts the constituents of a rule slot for Python.
fn py_vectors(vectors: Option<impl Iterator<Item = FourVector>>) -> Vec<PyFourVector> {
    vectors.map_or_else(Vec::new, |v| v.map(PyFourVector::from).collect())
}

/// One visible slot of an invisible jigsaw.
#[derive(Debug, Clone)]
struct VisibleSlot {
    visible: FourVector,
    visible_parts: Vec<PyFourVector>,
    mass_frame: FourVector,
    mass_frame_parts: Vec<PyFourVector>,
}

/// Read-only, bounds-checked event view passed to Python custom `InvisibleRule` callbacks.
#[pyclass(module = "hep_rjr._hep_rjr", name = "InvisibleRuleContext", frozen)]
#[derive(Debug, Clone)]
pub struct PyInvisibleRuleContext {
    parent: FourVector,
    slots: Vec<VisibleSlot>,
    child_minimum_masses: Vec<f64>,
}

impl PyInvisibleRuleContext {
    fn snapshot(ctx: &InvisibleRuleContext<'_>) -> Self {
        let slot = |slot| VisibleSlot {
            visible: ctx.visible(slot).unwrap_or(FourVector::ZERO),
            visible_parts: py_vectors(ctx.visible_parts(slot)),
            mass_frame: ctx.mass_frames(slot).unwrap_or(FourVector::ZERO),
            mass_frame_parts: py_vectors(ctx.mass_frame_parts(slot)),
        };
        let child_minimum_mass = |i| ctx.child_minimum_mass(i).unwrap_or(0.0);
        Self {
            parent: ctx.parent(),
            slots: (0..ctx.n_visible()).map(slot).collect(),
            child_minimum_masses: (0..ctx.n_children()).map(child_minimum_mass).collect(),
        }
    }
}

#[pymethods]
impl PyInvisibleRuleContext {
    fn parent(&self) -> PyFourVector {
        self.parent.into()
    }

    fn n_children(&self) -> usize {
        self.child_minimum_masses.len()
    }

    fn n_visible(&self) -> usize {
        self.slots.len()
    }

    fn visible(&self, slot: usize) -> Option<PyFourVector> {
        self.slots.get(slot).map(|s| s.visible.into())
    }

    fn visible_parts(&self, slot: usize) -> Option<Vec<PyFourVector>> {
        self.slots.get(slot).map(|s| s.visible_parts.clone())
    }

    fn mass_frames(&self, slot: usize) -> Option<PyFourVector> {
        self.slots.get(slot).map(|s| s.mass_frame.into())
    }

    fn mass_frame_parts(&self, slot: usize) -> Option<Vec<PyFourVector>> {
        self.slots.get(slot).map(|s| s.mass_frame_parts.clone())
    }

    fn child_minimum_mass(&self, i: usize) -> Option<f64> {
        self.child_minimum_masses.get(i).copied()
    }

    fn __repr__(&self) -> String {
        format!(
            "InvisibleRuleContext(n_children={}, n_visible={})",
            self.n_children(),
            self.n_visible()
        )
    }
}

/// `InvisibleRule` implemented by Python callables.
#[derive(Debug)]
pub struct PyInvisibleRuleAdapter {
    pub name: String,
    pub n_invisible: usize,
    pub n_visible: usize,
    pub uses_mass_frames: bool,
    pub depends_on_child_minimum_masses: bool,
    pub solve_fn: Py<PyAny>,
    pub minimum_mass_fn: Option<Py<PyAny>>,
}

impl PyInvisibleRuleAdapter {
    fn fail(&self, what: impl Display) -> RjrError {
        RjrError::InvalidInput {
            message: format!("custom invisible rule '{}' {what}", self.name),
        }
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
        let Some(minimum_mass_fn) = &self.minimum_mass_fn else {
            // The trait default (`InvisibleJigsaw::GetMinimumMass`).
            return (0..ctx.n_children())
                .filter_map(|i| ctx.child_minimum_mass(i))
                .map(clamp_nonneg)
                .sum();
        };
        let snapshot = PyInvisibleRuleContext::snapshot(ctx);
        Python::attach(|py| {
            let mass = minimum_mass_fn.bind(py).call1((snapshot,));
            mass.and_then(|m| m.extract()).unwrap_or(f64::NAN)
        })
    }

    fn solve(
        &self,
        ctx: &InvisibleRuleContext<'_>,
        out: &mut [FourVector],
    ) -> Result<(), RjrError> {
        let snapshot = PyInvisibleRuleContext::snapshot(ctx);
        let vectors = Python::attach(|py| {
            let result = self
                .solve_fn
                .bind(py)
                .call1((snapshot,))
                .map_err(|e| self.fail(format_args!("solve failed: {e}")))?;
            extract_four_vectors(&result, true, "custom invisible rule return")
                .map_err(|e| self.fail(format_args!("returned invalid four-vectors: {e}")))
        })?;
        if vectors.len() != out.len() {
            return Err(self.fail(format_args!(
                "returned {} four-vectors, expected {}",
                vectors.len(),
                out.len()
            )));
        }
        if let Some(idx) = vectors.iter().position(|v| !v.is_finite()) {
            return Err(self.fail(format_args!(
                "returned non-finite four-vector at index {idx}"
            )));
        }
        out.copy_from_slice(&vectors);
        Ok(())
    }
}

/// One dependency-object slot of a combinatoric jigsaw.
#[derive(Debug, Clone)]
struct ObjectSlot {
    p: FourVector,
    parts: Vec<PyFourVector>,
    charge: Charge,
}

/// One output partition of a combinatoric jigsaw.
#[derive(Debug, Clone)]
struct PartitionSlot {
    p: FourVector,
    count: usize,
    parts: Vec<PyFourVector>,
    charge: Charge,
    tags: Vec<u64>,
    tags_union: u64,
}

/// Read-only, bounds-checked trial view passed to Python custom combinatoric rule callbacks.
#[pyclass(module = "hep_rjr._hep_rjr", name = "CombinatoricRuleContext", frozen)]
#[derive(Debug, Clone)]
pub struct PyCombinatoricRuleContext {
    objects: Vec<ObjectSlot>,
    partitions: Vec<PartitionSlot>,
    is_transverse: bool,
    transverse_axis: Vec3,
}

impl PyCombinatoricRuleContext {
    fn snapshot(ctx: &CombinatoricRuleContext<'_>) -> Self {
        let object = |slot| ObjectSlot {
            p: ctx.object(slot).unwrap_or(FourVector::ZERO),
            parts: py_vectors(ctx.object_parts(slot)),
            charge: ctx.object_charge(slot).unwrap_or(Charge::ZERO),
        };
        let partition = |slot| PartitionSlot {
            p: ctx.partition(slot).unwrap_or(FourVector::ZERO),
            count: ctx.partition_count(slot).unwrap_or(0),
            parts: py_vectors(ctx.partition_parts(slot)),
            charge: ctx.partition_charge(slot).unwrap_or(Charge::ZERO),
            tags: ctx
                .partition_tags(slot)
                .map_or_else(Vec::new, Iterator::collect),
            tags_union: ctx.partition_tags_union(slot).unwrap_or(0),
        };
        Self {
            objects: (0..ctx.n_objects()).map(object).collect(),
            partitions: (0..ctx.n_partitions()).map(partition).collect(),
            is_transverse: ctx.is_transverse(),
            transverse_axis: ctx.transverse_axis(),
        }
    }
}

#[pymethods]
impl PyCombinatoricRuleContext {
    fn n_objects(&self) -> usize {
        self.objects.len()
    }

    fn n_partitions(&self) -> usize {
        self.partitions.len()
    }

    fn object(&self, slot: usize) -> Option<PyFourVector> {
        self.objects.get(slot).map(|o| o.p.into())
    }

    fn object_parts(&self, slot: usize) -> Option<Vec<PyFourVector>> {
        self.objects.get(slot).map(|o| o.parts.clone())
    }

    fn partition(&self, slot: usize) -> Option<PyFourVector> {
        self.partitions.get(slot).map(|p| p.p.into())
    }

    fn partition_count(&self, slot: usize) -> Option<usize> {
        self.partitions.get(slot).map(|p| p.count)
    }

    fn partition_parts(&self, slot: usize) -> Option<Vec<PyFourVector>> {
        self.partitions.get(slot).map(|p| p.parts.clone())
    }

    fn object_charge(&self, slot: usize) -> Option<PyCharge> {
        self.objects.get(slot).map(|o| o.charge.into())
    }

    fn partition_charge(&self, slot: usize) -> Option<PyCharge> {
        self.partitions.get(slot).map(|p| p.charge.into())
    }

    fn partition_tags(&self, slot: usize) -> Option<Vec<u64>> {
        self.partitions.get(slot).map(|p| p.tags.clone())
    }

    fn partition_tags_union(&self, slot: usize) -> Option<u64> {
        self.partitions.get(slot).map(|p| p.tags_union)
    }

    fn is_transverse(&self) -> bool {
        self.is_transverse
    }

    fn transverse_axis(&self) -> PyVec3 {
        self.transverse_axis.into()
    }

    fn __repr__(&self) -> String {
        format!(
            "CombinatoricRuleContext(n_partitions={}, n_objects={}, transverse={})",
            self.n_partitions(),
            self.n_objects(),
            self.is_transverse
        )
    }
}

/// Object assignment chosen by a custom rule: the partition of every input object.
type Assignment = Option<Vec<usize>>;

/// Message from the thread running the Python callback to the engine thread.
enum SolveRequest {
    TryAssignment(Vec<usize>),
    Done(Result<Assignment, RjrError>),
}

/// Reply to `SolveRequest::TryAssignment`: whether the assignment is allowed, and its context.
type SolveResponse = Result<(bool, Option<PyCombinatoricRuleContext>), RjrError>;

/// Interactive solver context passed to Python custom `CombinatoricRule.solve` callbacks.
///
/// Backed by a safe scoped channel rendezvous so `try_assignment(...)` runs nested
/// dependency jigsaws and validates constraints without any `unsafe` code or dangling lifetimes.
#[pyclass(module = "hep_rjr._hep_rjr", name = "CombinatoricSolveContext")]
pub struct PyCombinatoricSolveContext {
    input_elements: Vec<CombinatoricObject>,
    child_constraints: Vec<(usize, bool)>,
    child_charge_constraints: Vec<Option<Charge>>,
    object_charge_constraints: Vec<Option<Charge>>,
    child_required_tags: Vec<u64>,
    child_forbidden_tags: Vec<u64>,
    is_transverse: bool,
    transverse_axis: Vec3,
    requests: Mutex<mpsc::Sender<SolveRequest>>,
    responses: Mutex<mpsc::Receiver<SolveResponse>>,
    /// Context of the last assignment tried, if it was allowed.
    last_rule_context: Mutex<Option<PyCombinatoricRuleContext>>,
}

impl PyCombinatoricSolveContext {
    fn new(
        ctx: &CombinatoricSolveContext<'_>,
        requests: mpsc::Sender<SolveRequest>,
        responses: mpsc::Receiver<SolveResponse>,
    ) -> Self {
        let children = 0..ctx.n_partitions();
        let objects = 0..ctx.n_objects();
        let required_tags = |slot| ctx.child_required_tags(slot).unwrap_or(0);
        let forbidden_tags = |slot| ctx.child_forbidden_tags(slot).unwrap_or(0);
        Self {
            input_elements: ctx.input_elements().collect(),
            child_constraints: ctx
                .child_constraints()
                .into_iter()
                .map(|c| (c.min_elements, c.exclusive))
                .collect(),
            child_charge_constraints: children
                .clone()
                .map(|slot| ctx.child_charge_constraint(slot))
                .collect(),
            object_charge_constraints: objects
                .map(|slot| ctx.object_charge_constraint(slot))
                .collect(),
            child_required_tags: children.clone().map(required_tags).collect(),
            child_forbidden_tags: children.map(forbidden_tags).collect(),
            is_transverse: ctx.is_transverse(),
            transverse_axis: ctx.transverse_axis(),
            requests: Mutex::new(requests),
            responses: Mutex::new(responses),
            last_rule_context: Mutex::new(None),
        }
    }

    /// Sends an assignment to the engine thread and waits for its reply.
    fn request(&self, assignments: Vec<usize>) -> Result<SolveResponse, &'static str> {
        const POISONED: &str = "CombinatoricSolveContext lock poisoned";
        const INACTIVE: &str = "CombinatoricSolveContext is no longer active";
        self.requests
            .lock()
            .map_err(|_| POISONED)?
            .send(SolveRequest::TryAssignment(assignments))
            .map_err(|_| INACTIVE)?;
        let responses = self.responses.lock().map_err(|_| POISONED)?;
        responses.recv().map_err(|_| INACTIVE)
    }

    /// Reads from the context of the last assignment tried.
    fn read_rule_context<T>(
        &self,
        read: impl FnOnce(&PyCombinatoricRuleContext) -> Option<T>,
    ) -> Option<T> {
        let context = self.last_rule_context.lock().ok()?;
        context.as_ref().and_then(read)
    }
}

#[pymethods]
impl PyCombinatoricSolveContext {
    fn n_inputs(&self) -> usize {
        self.input_elements.len()
    }

    fn n_partitions(&self) -> usize {
        self.child_charge_constraints.len()
    }

    fn n_objects(&self) -> usize {
        self.object_charge_constraints.len()
    }

    fn input_elements(&self) -> Vec<PyCombinatoricObject> {
        self.input_elements.iter().map(|&o| o.into()).collect()
    }

    fn input_four_vector(&self, idx: usize) -> Option<PyFourVector> {
        self.input_elements.get(idx).map(|o| o.p.into())
    }

    fn input_charge(&self, idx: usize) -> Option<PyCharge> {
        self.input_elements.get(idx).map(|o| o.charge.into())
    }

    fn input_tags(&self, idx: usize) -> Option<u64> {
        self.input_elements.get(idx).map(|o| o.tags)
    }

    fn child_constraints(&self) -> Vec<(usize, bool)> {
        self.child_constraints.clone()
    }

    fn child_charge_constraint(&self, slot: usize) -> Option<PyCharge> {
        let constraint = *self.child_charge_constraints.get(slot)?;
        constraint.map(PyCharge::from)
    }

    fn object_charge_constraint(&self, slot: usize) -> Option<PyCharge> {
        let constraint = *self.object_charge_constraints.get(slot)?;
        constraint.map(PyCharge::from)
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
        self.transverse_axis.into()
    }

    fn try_assignment(&self, py: Python<'_>, assignments: Vec<usize>) -> PyResult<bool> {
        // Release the GIL while waiting on the Rust engine thread so nested Python
        // custom rules can acquire the GIL without deadlocking.
        let response = py
            .detach(|| self.request(assignments))
            .map_err(rjr_value_err)?;
        let (allowed, context) = response.map_err(rjr_err_to_py)?;
        if let Ok(mut last) = self.last_rule_context.lock() {
            *last = context;
        }
        Ok(allowed)
    }

    fn rule_context(&self) -> Option<PyCombinatoricRuleContext> {
        self.read_rule_context(|c| Some(c.clone()))
    }

    fn object(&self, slot: usize) -> Option<PyFourVector> {
        self.read_rule_context(|c| c.object(slot))
    }

    fn partition(&self, slot: usize) -> Option<PyFourVector> {
        self.read_rule_context(|c| c.partition(slot))
    }

    fn __repr__(&self) -> String {
        format!(
            "CombinatoricSolveContext(n_inputs={}, n_partitions={}, n_objects={})",
            self.n_inputs(),
            self.n_partitions(),
            self.n_objects()
        )
    }
}

/// `CombinatoricRule` implemented by Python callables.
#[derive(Debug)]
pub struct PyCombinatoricRuleAdapter {
    pub name: String,
    pub n_partitions: usize,
    pub n_objects: usize,
    pub evaluate_fn: Option<Py<PyAny>>,
    pub solve_fn: Option<Py<PyAny>>,
}

impl PyCombinatoricRuleAdapter {
    fn fail(&self, what: impl Display) -> RjrError {
        RjrError::InvalidInput {
            message: format!("custom combinatoric rule '{}' {what}", self.name),
        }
    }

    /// Runs the Python `solve` callback to completion.
    fn call_solve(
        &self,
        solve_fn: &Py<PyAny>,
        context: PyCombinatoricSolveContext,
    ) -> Result<Assignment, RjrError> {
        Python::attach(|py| {
            let result = solve_fn
                .bind(py)
                .call1((context,))
                .map_err(|e| self.fail(format_args!("solve failed: {e}")))?;
            result
                .extract()
                .map_err(|e| self.fail(format_args!("solve must return list[int] or None: {e}")))
        })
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
        let evaluate_fn = self.evaluate_fn.as_ref()?;
        let snapshot = PyCombinatoricRuleContext::snapshot(ctx);
        Python::attach(|py| {
            let metric = evaluate_fn.bind(py).call1((snapshot,)).ok()?;
            metric.extract::<f64>().ok().filter(|m| m.is_finite())
        })
    }

    fn solve(&self, ctx: &mut CombinatoricSolveContext<'_>) -> Result<Assignment, RjrError> {
        let Some(solve_fn) = &self.solve_fn else {
            return Ok(None);
        };

        // The callback runs in its own thread and sends its trial assignments to this one, the
        // only thread that may use `ctx`.
        let (request_tx, request_rx) = mpsc::channel();
        let (response_tx, response_rx) = mpsc::channel();
        let py_context = PyCombinatoricSolveContext::new(ctx, request_tx.clone(), response_rx);
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                let outcome = self.call_solve(solve_fn, py_context);
                let _ = request_tx.send(SolveRequest::Done(outcome));
            });
            let outcome = loop {
                match request_rx.recv() {
                    Ok(SolveRequest::TryAssignment(assignments)) => {
                        let response = ctx.try_assignment(&assignments).map(|allowed| {
                            let context = allowed
                                .then(|| PyCombinatoricRuleContext::snapshot(&ctx.rule_context()));
                            (allowed, context)
                        });
                        let _ = response_tx.send(response);
                    }
                    Ok(SolveRequest::Done(outcome)) => break outcome,
                    Err(_) => break Err(self.fail("solve worker terminated unexpectedly")),
                }
            };
            // A panic of the worker is already reported as unexpected termination.
            let _ = worker.join();
            outcome
        })
    }
}
