use std::fmt::Write as _;

use hep_rjr::isr::jets_leps_isr::{
    EventInput, JetsLepsIsrSolver, SplitBranch, DEFAULT_MAX_TRIALS, MAX_JETS, MAX_LEPTONS,
};
use hep_rjr::isr::leps_isr::LepsIsrSolver;
use hep_rjr::isr::trace::{
    solve_traced_ref, solve_with_override_ref, CandidateOverride, EventTrace, TraceOptions,
};
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;

use crate::convert::{
    extract_btag_flags, extract_four_vectors, extract_met, json_error, json_str_to_py,
    rjr_err_to_py, rjr_value_err, unknown_id_err, NameOrId, PyFourVector, PyVec3,
};
use crate::outputs::{PyJetsLepsIsrEvent, PyLepsIsrEvent};

/// Extracts one event; `cartesian` applies to the jets, the leptons, and the MET.
fn extract_event(
    jets: &Bound<'_, PyAny>,
    leptons: &Bound<'_, PyAny>,
    met: &Bound<'_, PyAny>,
    cartesian: bool,
    jet_is_btag: Option<&Bound<'_, PyAny>>,
) -> PyResult<EventInput> {
    let jets = extract_four_vectors(jets, cartesian, "jets")?;
    let leptons = extract_four_vectors(leptons, cartesian, "leptons")?;
    let met = extract_met(met, cartesian, "met")?;
    let jet_is_btag = extract_btag_flags(jet_is_btag, jets.len())?;
    Ok(EventInput {
        jets,
        jet_is_btag,
        leptons,
        met,
    })
}

/// Five-phase "inside-the-box" introspection trace for `JetsLeps_ISR`,
/// schema `"hep-rjr.trace.v1"`.
#[pyclass(module = "hep_rjr._hep_rjr", name = "EventTrace", frozen)]
#[derive(Debug, Clone)]
pub struct PyEventTrace {
    inner: EventTrace,
    options: TraceOptions,
}

impl PyEventTrace {
    /// Traces `event` for its best candidate, or for a forced one.
    fn solve(
        py: Python<'_>,
        event: &EventInput,
        candidate: Option<CandidateOverride>,
        options: TraceOptions,
    ) -> PyResult<Self> {
        let inner = py
            .detach(|| match candidate {
                Some(candidate) => solve_with_override_ref(event.as_ref(), candidate, options),
                None => solve_traced_ref(event.as_ref(), options),
            })
            .map_err(rjr_err_to_py)?;
        Ok(Self { inner, options })
    }

    /// Solves the traced event again for a forced candidate.
    fn re_solve_with_override(
        &self,
        py: Python<'_>,
        candidate: CandidateOverride,
        include_inner_trials: Option<bool>,
    ) -> PyResult<Self> {
        let inputs = &self.inner.phase0_inputs;
        let event = EventInput {
            jets: inputs.jets.iter().map(|jet| jet.raw).collect(),
            jet_is_btag: inputs.jets.iter().map(|jet| jet.is_btag).collect(),
            leptons: inputs.leptons.iter().map(|lepton| lepton.raw).collect(),
            met: inputs.met,
        };
        let options = self
            .options
            .with_inner_trials(include_inner_trials.unwrap_or(self.options.include_inner_trials));
        Self::solve(py, &event, Some(candidate), options)
    }

    fn resolve_node_id(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<usize> {
        let tree = &self.inner.phase3_frame_tree;
        match obj.extract::<NameOrId>() {
            Ok(NameOrId::Name(name)) => tree.node_by_name(&name).map(|n| n.id).ok_or_else(|| {
                unknown_id_err(format!("{arg_name}: unknown frame node name {name:?}"))
            }),
            Ok(NameOrId::Id(id)) if id < tree.nodes.len() => Ok(id),
            Ok(NameOrId::Id(id)) => Err(unknown_id_err(format!(
                "{arg_name}: frame node id {id} out of range (count={})",
                tree.nodes.len()
            ))),
            Err(_) => Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int node ID or str node name"
            ))),
        }
    }
}

#[pymethods]
impl PyEventTrace {
    #[getter]
    fn schema(&self) -> &str {
        &self.inner.schema
    }

    #[getter]
    fn n_outer_candidates(&self) -> usize {
        self.inner.phase1_search.total_isr_candidates
    }

    #[getter]
    fn n_recorded_candidates(&self) -> usize {
        self.inner.phase1_search.candidates.len()
    }

    #[getter]
    fn runner_up_margin(&self) -> Option<f64> {
        let p1 = &self.inner.phase1_search;
        let c0 = p1.candidate_by_rank(0)?;
        let c1 = p1.candidate_by_rank(1)?;
        let winner = c0.outer_metric;
        let delta = c1.delta_outer_from_winner;
        if !(winner.is_finite() && delta.is_finite()) {
            return None;
        }
        let denom = winner.abs().max(1e-30);
        Some(delta.max(0.0) / denom)
    }

    #[getter]
    fn m_i(&self) -> f64 {
        self.inner.phase2_invisible_split.m_i
    }

    #[getter]
    fn total_inner_trials(&self) -> usize {
        self.inner.phase1_search.total_inner_trials
    }

    #[getter]
    fn is_overridden(&self) -> bool {
        self.inner.phase1_search.is_overridden
    }

    #[getter]
    fn winner_masks(&self) -> (u64, u64, u64) {
        let p1 = &self.inner.phase1_search;
        (p1.winner_isr_mask, p1.winner_lep_mask, p1.winner_sjet_mask)
    }

    #[getter]
    fn selected_masks(&self) -> (u64, u64, u64) {
        let p1 = &self.inner.phase1_search;
        (
            p1.selected_isr_mask,
            p1.selected_lep_mask,
            p1.selected_sjet_mask,
        )
    }

    #[getter]
    fn b_side_is_a(&self) -> bool {
        self.inner.phase3_frame_tree.b_side_is_a
    }

    #[getter]
    fn split_branch(&self) -> &'static str {
        match self.inner.phase2_invisible_split.split_branch {
            SplitBranch::BranchA => "BranchA",
            SplitBranch::BranchB => "BranchB",
            SplitBranch::BranchC => "BranchC",
        }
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
        json_str_to_py(py, &self.to_json(false)?)
    }

    fn four_vector_in(
        &self,
        node_id_or_name: &Bound<'_, PyAny>,
        ref_id_or_name: &Bound<'_, PyAny>,
    ) -> PyResult<PyFourVector> {
        let node_id = self.resolve_node_id(node_id_or_name, "node_id_or_name")?;
        let ref_id = self.resolve_node_id(ref_id_or_name, "ref_id_or_name")?;
        self.inner
            .phase3_frame_tree
            .four_vector_in(node_id, ref_id)
            .map(PyFourVector::from)
            .map_err(rjr_err_to_py)
    }

    fn node_names(&self) -> Vec<String> {
        self.inner
            .phase3_frame_tree
            .nodes
            .iter()
            .map(|n| n.name.clone())
            .collect()
    }

    fn winner_candidate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let search = &self.inner.phase1_search;
        let winner = search
            .candidate_by_rank(0)
            .or_else(|| search.candidates.iter().find(|c| c.is_winner))
            .or_else(|| search.candidates.first())
            .ok_or_else(|| rjr_value_err("EventTrace has no recorded candidates"))?;
        json_str_to_py(py, &serde_json::to_string(winner).map_err(json_error)?)
    }

    fn candidate_by_rank(&self, py: Python<'_>, rank: usize) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .phase1_search
            .candidate_by_rank(rank)
            .map(|c| json_str_to_py(py, &serde_json::to_string(c).map_err(json_error)?))
            .transpose()
    }

    fn candidates(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let candidates = &self.inner.phase1_search.candidates;
        json_str_to_py(py, &serde_json::to_string(candidates).map_err(json_error)?)
    }

    fn observables(&self) -> PyJetsLepsIsrEvent {
        self.inner.phase4_observables.output.clone().into()
    }

    fn edge_boost(&self, node_id_or_name: &Bound<'_, PyAny>) -> PyResult<(PyVec3, f64)> {
        let node_id = self.resolve_node_id(node_id_or_name, "node_id_or_name")?;
        let node = &self.inner.phase3_frame_tree.nodes[node_id];
        Ok((node.boost_from_parent.into(), node.gamma_from_parent))
    }

    #[pyo3(signature = (rank, *, include_inner_trials = None))]
    fn select_candidate(
        &self,
        py: Python<'_>,
        rank: isize,
        include_inner_trials: Option<bool>,
    ) -> PyResult<PyEventTrace> {
        if rank < 0 {
            return Err(PyIndexError::new_err(format!(
                "candidate rank {rank} out of range (must be >= 0)"
            )));
        }
        let c = self
            .inner
            .phase1_search
            .candidate_by_rank(rank as usize)
            .ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "candidate rank {rank} not found among {} recorded candidates",
                    self.inner.phase1_search.candidates.len()
                ))
            })?;
        self.re_solve_with_override(
            py,
            CandidateOverride {
                isr_mask: c.isr_mask,
                lep_mask: c.best_lep_mask,
                sjet_mask: c.best_sjet_mask,
            },
            include_inner_trials,
        )
    }

    #[pyo3(signature = (isr_mask, lep_mask, sjet_mask, *, include_inner_trials = None))]
    fn r#override(
        &self,
        py: Python<'_>,
        isr_mask: u64,
        lep_mask: u64,
        sjet_mask: u64,
        include_inner_trials: Option<bool>,
    ) -> PyResult<PyEventTrace> {
        self.re_solve_with_override(
            py,
            CandidateOverride {
                isr_mask,
                lep_mask,
                sjet_mask,
            },
            include_inner_trials,
        )
    }

    #[pyo3(signature = (isr_mask, lep_mask, sjet_mask, *, include_inner_trials = None))]
    fn with_override(
        &self,
        py: Python<'_>,
        isr_mask: u64,
        lep_mask: u64,
        sjet_mask: u64,
        include_inner_trials: Option<bool>,
    ) -> PyResult<PyEventTrace> {
        self.r#override(py, isr_mask, lep_mask, sjet_mask, include_inner_trials)
    }

    fn summary(&self) -> String {
        let p0 = &self.inner.phase0_inputs;
        let p1 = &self.inner.phase1_search;
        let p2 = &self.inner.phase2_invisible_split;
        let p3 = &self.inner.phase3_frame_tree;
        let out = &self.inner.phase4_observables.output;

        let n_bjet = p0.jets.iter().filter(|j| j.is_btag).count();
        let status = if p1.is_overridden {
            " [OVERRIDDEN]"
        } else {
            ""
        };

        let mut s = String::with_capacity(512);
        let _ = writeln!(s, "EventTrace ({}){}", self.inner.schema, status);
        let _ = writeln!(
            s,
            "  Phase 0 (Inputs): Njet={} (Nbjet={}), Nlep={}, MET=({:.2} GeV, phi={:+.4})",
            p0.jets.len(),
            n_bjet,
            p0.leptons.len(),
            p0.met_pt,
            p0.met_phi
        );
        let _ = writeln!(
            s,
            "  Phase 1 (Search): {} outer candidates, {} inner trials | winner=({}, {}, {})",
            p1.total_isr_candidates,
            p1.total_inner_trials,
            p1.winner_isr_mask,
            p1.winner_lep_mask,
            p1.winner_sjet_mask
        );
        if p1.is_overridden {
            let _ = writeln!(
                s,
                "                    selected override=({}, {}, {})",
                p1.selected_isr_mask, p1.selected_lep_mask, p1.selected_sjet_mask
            );
        }
        for c in p1.candidates.iter().take(3) {
            let is_sel = c.isr_mask == p1.selected_isr_mask
                && c.best_lep_mask == p1.selected_lep_mask
                && c.best_sjet_mask == p1.selected_sjet_mask;
            let tag = match (c.is_winner, is_sel) {
                (true, true) => "*",
                (true, false) => "w",
                (false, true) => ">",
                (false, false) => " ",
            };
            let _ = writeln!(
                s,
                "    {} #{} isr_mask={} outer_metric={:.4e} (delta=+{:.4e})",
                tag, c.rank, c.isr_mask, c.outer_metric, c.delta_outer_from_winner
            );
        }
        let _ = writeln!(
            s,
            "  Phase 2 (InvSplit): branch={}, M_I={:.3} GeV, y_V={:+.4}",
            self.split_branch(),
            p2.m_i,
            p2.y_v
        );
        let _ = writeln!(
            s,
            "  Phase 3 (Frames): {} nodes, BSideIsA={} (raw M_Va={:.3}, M_Vb={:.3} GeV)",
            p3.nodes.len(),
            p3.b_side_is_a,
            p3.raw_to_relabeled.raw_a_visible_mass,
            p3.raw_to_relabeled.raw_b_visible_mass
        );
        let _ = write!(
            s,
            "  Phase 4 (Observables): PTISR={:.3} GeV, RISR={:.5}, Mperp={:.3} GeV, gammaT={:.5}, lephad_E_ratio={:.5} | jets ISR={} S={} (a={}, b={}), leps S={} (a={}, b={})",
            out.pt_isr,
            out.r_isr,
            out.m_perp,
            out.gamma_t,
            out.lephad_e_ratio,
            out.n_jet_isr,
            out.n_jet_s,
            out.n_jet_a,
            out.n_jet_b,
            out.n_lep_s,
            out.n_lep_a,
            out.n_lep_b
        );
        s
    }

    fn __repr__(&self) -> String {
        let o = &self.inner.phase4_observables.output;
        format!(
            "EventTrace(schema={:?}, n_outer_candidates={}, overridden={}, n_nodes={}, pt_isr={:.4}, r_isr={:.5}, m_perp={:.4})",
            self.inner.schema,
            self.inner.phase1_search.total_isr_candidates,
            self.inner.phase1_search.is_overridden,
            self.inner.phase3_frame_tree.nodes.len(),
            o.pt_isr,
            o.r_isr,
            o.m_perp,
        )
    }
}

/// Reusable single-event `JetsLeps_ISR` solver that retains internal scratch
/// allocations across repeated `solve(...)` calls.
#[pyclass(module = "hep_rjr._hep_rjr", name = "JetsLepsIsrSolver")]
#[derive(Debug, Clone)]
pub struct PyJetsLepsIsrSolver {
    inner: JetsLepsIsrSolver,
}

#[pymethods]
impl PyJetsLepsIsrSolver {
    #[new]
    #[pyo3(signature = (max_trials = None))]
    fn new(max_trials: Option<u128>) -> Self {
        Self {
            inner: JetsLepsIsrSolver::with_max_trials(max_trials.unwrap_or(DEFAULT_MAX_TRIALS)),
        }
    }

    #[getter]
    fn max_trials(&self) -> u128 {
        self.inner.max_trials()
    }

    #[setter]
    fn set_max_trials(&mut self, value: u128) {
        self.inner.set_max_trials(value);
    }

    fn reserve(&mut self, max_jets: usize, max_leps: usize) {
        self.inner.reserve(max_jets, max_leps);
    }

    #[pyo3(signature = (jets, leptons, met, *, cartesian = false, jet_is_btag = None))]
    fn solve(
        &mut self,
        py: Python<'_>,
        jets: &Bound<'_, PyAny>,
        leptons: &Bound<'_, PyAny>,
        met: &Bound<'_, PyAny>,
        cartesian: bool,
        jet_is_btag: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyJetsLepsIsrEvent> {
        let event = extract_event(jets, leptons, met, cartesian, jet_is_btag)?;
        py.detach(|| self.inner.solve_ref(event.as_ref()))
            .map(PyJetsLepsIsrEvent::from)
            .map_err(rjr_err_to_py)
    }

    fn __repr__(&self) -> String {
        format!("JetsLepsIsrSolver(max_trials={})", self.inner.max_trials())
    }
}

/// Reusable single-event `Leps_ISR` solver that retains internal scratch
/// allocations across repeated `solve(...)` calls.
#[pyclass(module = "hep_rjr._hep_rjr", name = "LepsIsrSolver")]
#[derive(Debug, Clone)]
pub struct PyLepsIsrSolver {
    inner: LepsIsrSolver,
}

#[pymethods]
impl PyLepsIsrSolver {
    #[new]
    #[pyo3(signature = (max_trials = None))]
    fn new(max_trials: Option<u128>) -> Self {
        Self {
            inner: LepsIsrSolver::with_max_trials(max_trials.unwrap_or(DEFAULT_MAX_TRIALS)),
        }
    }

    #[getter]
    fn max_trials(&self) -> u128 {
        self.inner.max_trials()
    }

    #[setter]
    fn set_max_trials(&mut self, value: u128) {
        self.inner.set_max_trials(value);
    }

    fn reserve(&mut self, max_leps: usize) {
        self.inner.reserve(max_leps);
    }

    #[pyo3(signature = (jets, leptons, met, *, cartesian = false))]
    fn solve(
        &mut self,
        py: Python<'_>,
        jets: &Bound<'_, PyAny>,
        leptons: &Bound<'_, PyAny>,
        met: &Bound<'_, PyAny>,
        cartesian: bool,
    ) -> PyResult<PyLepsIsrEvent> {
        let event = extract_event(jets, leptons, met, cartesian, None)?;
        py.detach(|| self.inner.solve_ref(event.as_ref()))
            .map(PyLepsIsrEvent::from)
            .map_err(rjr_err_to_py)
    }

    fn __repr__(&self) -> String {
        format!("LepsIsrSolver(max_trials={})", self.inner.max_trials())
    }
}

#[pyfunction]
#[pyo3(signature = (jets, leptons, met, *, cartesian = false, jet_is_btag = None, max_trials = None))]
pub fn jets_leps_isr_event(
    py: Python<'_>,
    jets: &Bound<'_, PyAny>,
    leptons: &Bound<'_, PyAny>,
    met: &Bound<'_, PyAny>,
    cartesian: bool,
    jet_is_btag: Option<&Bound<'_, PyAny>>,
    max_trials: Option<u128>,
) -> PyResult<PyJetsLepsIsrEvent> {
    PyJetsLepsIsrSolver::new(max_trials).solve(py, jets, leptons, met, cartesian, jet_is_btag)
}

#[pyfunction]
#[pyo3(signature = (jets, leptons, met, *, cartesian = false, max_trials = None))]
pub fn leps_isr_event(
    py: Python<'_>,
    jets: &Bound<'_, PyAny>,
    leptons: &Bound<'_, PyAny>,
    met: &Bound<'_, PyAny>,
    cartesian: bool,
    max_trials: Option<u128>,
) -> PyResult<PyLepsIsrEvent> {
    PyLepsIsrSolver::new(max_trials).solve(py, jets, leptons, met, cartesian)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    jets,
    leptons,
    met,
    *,
    cartesian = false,
    jet_is_btag = None,
    include_inner_trials = false,
    max_outer_candidates = None,
    max_trials = None
))]
pub fn trace_jets_leps_isr(
    py: Python<'_>,
    jets: &Bound<'_, PyAny>,
    leptons: &Bound<'_, PyAny>,
    met: &Bound<'_, PyAny>,
    cartesian: bool,
    jet_is_btag: Option<&Bound<'_, PyAny>>,
    include_inner_trials: bool,
    max_outer_candidates: Option<usize>,
    max_trials: Option<u128>,
) -> PyResult<PyEventTrace> {
    let event = extract_event(jets, leptons, met, cartesian, jet_is_btag)?;
    let options = TraceOptions::new()
        .with_inner_trials(include_inner_trials)
        .with_max_outer_candidates(max_outer_candidates)
        .with_max_trials(max_trials);
    PyEventTrace::solve(py, &event, None, options)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    jets,
    leptons,
    met,
    isr_mask,
    lep_mask,
    sjet_mask,
    *,
    cartesian = false,
    jet_is_btag = None,
    include_inner_trials = false,
    max_outer_candidates = None,
    max_trials = None
))]
pub fn override_jets_leps_isr(
    py: Python<'_>,
    jets: &Bound<'_, PyAny>,
    leptons: &Bound<'_, PyAny>,
    met: &Bound<'_, PyAny>,
    isr_mask: u64,
    lep_mask: u64,
    sjet_mask: u64,
    cartesian: bool,
    jet_is_btag: Option<&Bound<'_, PyAny>>,
    include_inner_trials: bool,
    max_outer_candidates: Option<usize>,
    max_trials: Option<u128>,
) -> PyResult<PyEventTrace> {
    let event = extract_event(jets, leptons, met, cartesian, jet_is_btag)?;
    let candidate = CandidateOverride {
        isr_mask,
        lep_mask,
        sjet_mask,
    };
    let options = TraceOptions::new()
        .with_inner_trials(include_inner_trials)
        .with_max_outer_candidates(max_outer_candidates)
        .with_max_trials(max_trials);
    PyEventTrace::solve(py, &event, Some(candidate), options)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MAX_JETS", MAX_JETS)?;
    m.add("MAX_LEPTONS", MAX_LEPTONS)?;
    m.add("DEFAULT_MAX_TRIALS", DEFAULT_MAX_TRIALS)?;
    m.add_class::<PyJetsLepsIsrEvent>()?;
    m.add_class::<PyLepsIsrEvent>()?;
    m.add_class::<PyEventTrace>()?;
    m.add_class::<PyJetsLepsIsrSolver>()?;
    m.add_class::<PyLepsIsrSolver>()?;
    m.add_function(wrap_pyfunction!(jets_leps_isr_event, m)?)?;
    m.add_function(wrap_pyfunction!(leps_isr_event, m)?)?;
    m.add_function(wrap_pyfunction!(trace_jets_leps_isr, m)?)?;
    m.add_function(wrap_pyfunction!(override_jets_leps_isr, m)?)?;
    Ok(())
}
