use std::fmt::Write as _;

use hep_rjr::isr::jets_leps_isr::{
    self, EventInputRef, JetsLepsIsrOutput, JetsLepsIsrSolver, SplitBranch, DEFAULT_MAX_TRIALS,
    MAX_JETS, MAX_LEPTONS,
};
use hep_rjr::isr::leps_isr::{self, LepsIsrOutput, LepsIsrSolver};
use hep_rjr::isr::trace::{
    solve_traced_ref, solve_with_override_ref, CandidateOverride, EventTrace, TraceOptions,
};
use hep_rjr::FourVector;
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;

use crate::convert::{
    extract_btag_flags, extract_four_vectors, extract_met, json_str_to_py, rjr_err_to_py,
    rjr_value_err, unknown_id_err, PyFourVector, PyVec3,
};

/// Single-event output of the `JetsLeps_ISR` ISR-recoil RJR solver.
#[pyclass(module = "hep_rjr._hep_rjr", name = "JetsLepsIsrEvent", frozen)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyJetsLepsIsrEvent {
    pub inner: JetsLepsIsrOutput,
}

impl From<JetsLepsIsrOutput> for PyJetsLepsIsrEvent {
    fn from(inner: JetsLepsIsrOutput) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyJetsLepsIsrEvent {
    #[getter]
    fn pt_isr(&self) -> f64 {
        self.inner.pt_isr
    }
    #[getter]
    fn r_isr(&self) -> f64 {
        self.inner.r_isr
    }
    #[getter]
    fn m_perp(&self) -> f64 {
        self.inner.m_perp
    }
    #[getter]
    fn gamma_t(&self) -> f64 {
        self.inner.gamma_t
    }
    #[getter]
    fn pt_cm(&self) -> f64 {
        self.inner.pt_cm
    }
    #[getter]
    fn pz_cm(&self) -> f64 {
        self.inner.pz_cm
    }
    #[getter]
    fn dphi_cm_i(&self) -> f64 {
        self.inner.dphi_cm_i
    }
    #[getter]
    fn dphi_met_v(&self) -> f64 {
        self.inner.dphi_met_v
    }
    #[getter]
    fn lephad_e_ratio(&self) -> f64 {
        self.inner.lephad_e_ratio
    }
    #[getter]
    fn lead_sjet_pt45(&self) -> bool {
        self.inner.lead_sjet_pt45
    }
    #[getter]
    fn b_side_is_a(&self) -> bool {
        self.inner.b_side_is_a
    }

    #[getter]
    fn index_jet_isr(&self) -> Vec<usize> {
        self.inner.index_jet_isr.clone()
    }
    #[getter]
    fn index_jet_s(&self) -> Vec<usize> {
        self.inner.index_jet_s.clone()
    }
    #[getter]
    fn index_jet_a(&self) -> Vec<usize> {
        self.inner.index_jet_a.clone()
    }
    #[getter]
    fn index_jet_b(&self) -> Vec<usize> {
        self.inner.index_jet_b.clone()
    }
    #[getter]
    fn index_lep_s(&self) -> Vec<usize> {
        self.inner.index_lep_s.clone()
    }
    #[getter]
    fn index_lep_a(&self) -> Vec<usize> {
        self.inner.index_lep_a.clone()
    }
    #[getter]
    fn index_lep_b(&self) -> Vec<usize> {
        self.inner.index_lep_b.clone()
    }

    #[getter]
    fn n_jet_isr(&self) -> usize {
        self.inner.n_jet_isr
    }
    #[getter]
    fn n_jet_s(&self) -> usize {
        self.inner.n_jet_s
    }
    #[getter]
    fn n_jet_a(&self) -> usize {
        self.inner.n_jet_a
    }
    #[getter]
    fn n_jet_b(&self) -> usize {
        self.inner.n_jet_b
    }
    #[getter]
    fn n_bjet_isr(&self) -> usize {
        self.inner.n_bjet_isr
    }
    #[getter]
    fn n_bjet_s(&self) -> usize {
        self.inner.n_bjet_s
    }
    #[getter]
    fn n_bjet_a(&self) -> usize {
        self.inner.n_bjet_a
    }
    #[getter]
    fn n_bjet_b(&self) -> usize {
        self.inner.n_bjet_b
    }
    #[getter]
    fn n_lep_s(&self) -> usize {
        self.inner.n_lep_s
    }
    #[getter]
    fn n_lep_a(&self) -> usize {
        self.inner.n_lep_a
    }
    #[getter]
    fn n_lep_b(&self) -> usize {
        self.inner.n_lep_b
    }

    #[getter]
    fn eta_cm(&self) -> f64 {
        self.inner.eta_cm
    }
    #[getter]
    fn phi_cm(&self) -> f64 {
        self.inner.phi_cm
    }
    #[getter]
    fn m_cm(&self) -> f64 {
        self.inner.m_cm
    }
    #[getter]
    fn cos_cm(&self) -> f64 {
        self.inner.cos_cm
    }
    #[getter]
    fn dphi_cm(&self) -> f64 {
        self.inner.dphi_cm
    }
    #[getter]
    fn p_s(&self) -> f64 {
        self.inner.p_s
    }
    #[getter]
    fn m_s(&self) -> f64 {
        self.inner.m_s
    }
    #[getter]
    fn cos_s(&self) -> f64 {
        self.inner.cos_s
    }
    #[getter]
    fn dphi_s(&self) -> f64 {
        self.inner.dphi_s
    }
    #[getter]
    fn dphi_si(&self) -> f64 {
        self.inner.dphi_si
    }
    #[getter]
    fn pt_s(&self) -> f64 {
        self.inner.pt_s
    }
    #[getter]
    fn eta_s(&self) -> f64 {
        self.inner.eta_s
    }
    #[getter]
    fn phi_s(&self) -> f64 {
        self.inner.phi_s
    }
    #[getter]
    fn pz_s(&self) -> f64 {
        self.inner.pz_s
    }
    #[getter]
    fn m_x2a(&self) -> f64 {
        self.inner.m_x2a
    }
    #[getter]
    fn m_x2b(&self) -> f64 {
        self.inner.m_x2b
    }
    #[getter]
    fn m_v(&self) -> f64 {
        self.inner.m_v
    }
    #[getter]
    fn m_va(&self) -> f64 {
        self.inner.m_va
    }
    #[getter]
    fn m_vb(&self) -> f64 {
        self.inner.m_vb
    }
    #[getter]
    fn m_ja(&self) -> f64 {
        self.inner.m_ja
    }
    #[getter]
    fn m_jb(&self) -> f64 {
        self.inner.m_jb
    }
    #[getter]
    fn m_la(&self) -> f64 {
        self.inner.m_la
    }
    #[getter]
    fn m_lb(&self) -> f64 {
        self.inner.m_lb
    }
    #[getter]
    fn cos_ja(&self) -> f64 {
        self.inner.cos_ja
    }
    #[getter]
    fn cos_jb(&self) -> f64 {
        self.inner.cos_jb
    }
    #[getter]
    fn cos_la(&self) -> f64 {
        self.inner.cos_la
    }
    #[getter]
    fn cos_lb(&self) -> f64 {
        self.inner.cos_lb
    }
    #[getter]
    fn p_isr(&self) -> f64 {
        self.inner.p_isr
    }
    #[getter]
    fn m_isr(&self) -> f64 {
        self.inner.m_isr
    }
    #[getter]
    fn r_isr_t(&self) -> f64 {
        self.inner.r_isr_t
    }
    #[getter]
    fn p_x2(&self) -> f64 {
        self.inner.p_x2
    }
    #[getter]
    fn p_x2_boost_t(&self) -> f64 {
        self.inner.p_x2_boost_t
    }
    #[getter]
    fn m_x2a_boost_t(&self) -> f64 {
        self.inner.m_x2a_boost_t
    }
    #[getter]
    fn m_x2b_boost_t(&self) -> f64 {
        self.inner.m_x2b_boost_t
    }
    #[getter]
    fn m_s_perp_cm0(&self) -> f64 {
        self.inner.m_s_perp_cm0
    }
    #[getter]
    fn m_a_perp_cm0(&self) -> f64 {
        self.inner.m_a_perp_cm0
    }
    #[getter]
    fn m_b_perp_cm0(&self) -> f64 {
        self.inner.m_b_perp_cm0
    }
    #[getter]
    fn m_q_perp_cm0(&self) -> f64 {
        self.inner.m_q_perp_cm0
    }
    #[getter]
    fn gamma_perp_cm0(&self) -> f64 {
        self.inner.gamma_perp_cm0
    }
    #[getter]
    fn m_s_cm0(&self) -> f64 {
        self.inner.m_s_cm0
    }
    #[getter]
    fn m_a_cm0(&self) -> f64 {
        self.inner.m_a_cm0
    }
    #[getter]
    fn m_b_cm0(&self) -> f64 {
        self.inner.m_b_cm0
    }
    #[getter]
    fn m_q_cm0(&self) -> f64 {
        self.inner.m_q_cm0
    }
    #[getter]
    fn gamma_cm0(&self) -> f64 {
        self.inner.gamma_cm0
    }
    #[getter]
    fn m_qv(&self) -> f64 {
        self.inner.m_qv
    }
    #[getter]
    fn gamma_v(&self) -> f64 {
        self.inner.gamma_v
    }
    #[getter]
    fn cos_decay_angle_s(&self) -> f64 {
        self.inner.cos_decay_angle_s
    }
    #[getter]
    fn cos_decay_angle_pa(&self) -> f64 {
        self.inner.cos_decay_angle_pa
    }
    #[getter]
    fn cos_decay_angle_pb(&self) -> f64 {
        self.inner.cos_decay_angle_pb
    }
    #[getter]
    fn e_lep_lab(&self) -> f64 {
        self.inner.e_lep_lab
    }
    #[getter]
    fn e_had_lab(&self) -> f64 {
        self.inner.e_had_lab
    }
    #[getter]
    fn e_l(&self) -> f64 {
        self.inner.e_l
    }
    #[getter]
    fn e_j(&self) -> f64 {
        self.inner.e_j
    }
    #[getter]
    fn e_l_boost_t(&self) -> f64 {
        self.inner.e_l_boost_t
    }
    #[getter]
    fn e_j_boost_t(&self) -> f64 {
        self.inner.e_j_boost_t
    }

    fn all_finite(&self) -> bool {
        self.inner.all_finite()
    }

    #[pyo3(signature = (pretty = false))]
    fn to_json(&self, pretty: bool) -> PyResult<String> {
        let res = if pretty {
            serde_json::to_string_pretty(&self.inner)
        } else {
            serde_json::to_string(&self.inner)
        };
        res.map_err(|e| rjr_value_err(format!("JSON serialization failed: {e}")))
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let s = serde_json::to_string(&self.inner)
            .map_err(|e| rjr_value_err(format!("JSON serialization failed: {e}")))?;
        json_str_to_py(py, &s)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(o) = other.extract::<PyRef<'_, PyJetsLepsIsrEvent>>() {
            Ok(self.inner == o.inner)
        } else {
            Ok(false)
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "JetsLepsIsrEvent(pt_isr={:.4}, r_isr={:.5}, m_perp={:.4}, gamma_t={:.5}, n_jet_isr={}, n_jet_s={}, n_lep_s={})",
            self.inner.pt_isr,
            self.inner.r_isr,
            self.inner.m_perp,
            self.inner.gamma_t,
            self.inner.n_jet_isr,
            self.inner.n_jet_s,
            self.inner.n_lep_s,
        )
    }
}

/// Single-event output of the leptonic `Leps_ISR` ISR-recoil RJR solver.
#[pyclass(module = "hep_rjr._hep_rjr", name = "LepsIsrEvent", frozen)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyLepsIsrEvent {
    pub inner: LepsIsrOutput,
}

impl From<LepsIsrOutput> for PyLepsIsrEvent {
    fn from(inner: LepsIsrOutput) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyLepsIsrEvent {
    #[getter]
    fn pt_isr(&self) -> f64 {
        self.inner.pt_isr
    }
    #[getter]
    fn r_isr(&self) -> f64 {
        self.inner.r_isr
    }
    #[getter]
    fn m_perp(&self) -> f64 {
        self.inner.m_perp
    }
    #[getter]
    fn gamma_t(&self) -> f64 {
        self.inner.gamma_t
    }
    #[getter]
    fn pt_cm(&self) -> f64 {
        self.inner.pt_cm
    }
    #[getter]
    fn pz_cm(&self) -> f64 {
        self.inner.pz_cm
    }
    #[getter]
    fn dphi_cm_i(&self) -> f64 {
        self.inner.dphi_cm_i
    }
    #[getter]
    fn dphi_met_v(&self) -> f64 {
        self.inner.dphi_met_v
    }
    #[getter]
    fn m_s(&self) -> f64 {
        self.inner.m_s
    }
    #[getter]
    fn m_pa(&self) -> f64 {
        self.inner.m_pa
    }
    #[getter]
    fn m_pb(&self) -> f64 {
        self.inner.m_pb
    }
    #[getter]
    fn m_va(&self) -> f64 {
        self.inner.m_va
    }
    #[getter]
    fn m_vb(&self) -> f64 {
        self.inner.m_vb
    }
    #[getter]
    fn m_a_ratio(&self) -> f64 {
        self.inner.m_a_ratio
    }
    #[getter]
    fn m_b_ratio(&self) -> f64 {
        self.inner.m_b_ratio
    }
    #[getter]
    fn m_qv(&self) -> f64 {
        self.inner.m_qv
    }
    #[getter]
    fn gamma_v(&self) -> f64 {
        self.inner.gamma_v
    }
    #[getter]
    fn m_perp0(&self) -> f64 {
        self.inner.m_perp0
    }
    #[getter]
    fn gamma_t0(&self) -> f64 {
        self.inner.gamma_t0
    }
    #[getter]
    fn index_lep_a(&self) -> Vec<usize> {
        self.inner.index_lep_a.clone()
    }
    #[getter]
    fn index_lep_b(&self) -> Vec<usize> {
        self.inner.index_lep_b.clone()
    }
    #[getter]
    fn b_side_is_a(&self) -> bool {
        self.inner.b_side_is_a
    }
    #[getter]
    fn n_lep_a(&self) -> usize {
        self.inner.n_lep_a
    }
    #[getter]
    fn n_lep_b(&self) -> usize {
        self.inner.n_lep_b
    }

    fn all_finite(&self) -> bool {
        self.inner.all_finite()
    }

    #[pyo3(signature = (pretty = false))]
    fn to_json(&self, pretty: bool) -> PyResult<String> {
        let res = if pretty {
            serde_json::to_string_pretty(&self.inner)
        } else {
            serde_json::to_string(&self.inner)
        };
        res.map_err(|e| rjr_value_err(format!("JSON serialization failed: {e}")))
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let s = serde_json::to_string(&self.inner)
            .map_err(|e| rjr_value_err(format!("JSON serialization failed: {e}")))?;
        json_str_to_py(py, &s)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(o) = other.extract::<PyRef<'_, PyLepsIsrEvent>>() {
            Ok(self.inner == o.inner)
        } else {
            Ok(false)
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "LepsIsrEvent(pt_isr={:.4}, r_isr={:.5}, m_perp={:.4}, gamma_t={:.5}, n_lep_a={}, n_lep_b={})",
            self.inner.pt_isr,
            self.inner.r_isr,
            self.inner.m_perp,
            self.inner.gamma_t,
            self.inner.n_lep_a,
            self.inner.n_lep_b,
        )
    }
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
    fn resolve_node_id(&self, obj: &Bound<'_, PyAny>, arg_name: &str) -> PyResult<usize> {
        if let Ok(name) = obj.extract::<String>() {
            self.inner
                .phase3_frame_tree
                .node_by_name(&name)
                .map(|n| n.id)
                .ok_or_else(|| {
                    unknown_id_err(format!("{arg_name}: unknown frame node name {name:?}"))
                })
        } else if let Ok(id) = obj.extract::<usize>() {
            if id < self.inner.phase3_frame_tree.nodes.len() {
                Ok(id)
            } else {
                Err(unknown_id_err(format!(
                    "{arg_name}: frame node id {id} out of range (count={})",
                    self.inner.phase3_frame_tree.nodes.len()
                )))
            }
        } else {
            Err(PyTypeError::new_err(format!(
                "{arg_name}: expected int node ID or str node name"
            )))
        }
    }

    fn re_solve_with_override(
        &self,
        py: Python<'_>,
        cand: CandidateOverride,
        include_inner_trials: Option<bool>,
    ) -> PyResult<PyEventTrace> {
        let p0 = &self.inner.phase0_inputs;
        let jets: Vec<FourVector> = p0.jets.iter().map(|j| j.raw).collect();
        let btags: Vec<bool> = p0.jets.iter().map(|j| j.is_btag).collect();
        let leps: Vec<FourVector> = p0.leptons.iter().map(|l| l.raw).collect();
        let met = p0.met;
        let opts = TraceOptions::new()
            .with_inner_trials(include_inner_trials.unwrap_or(self.options.include_inner_trials))
            .with_max_outer_candidates(self.options.max_outer_candidates)
            .with_max_trials(self.options.max_trials);
        let trace = py
            .detach(|| {
                let input = EventInputRef::with_btags(&jets, &btags, &leps, met);
                solve_with_override_ref(input, cand, opts)
            })
            .map_err(rjr_err_to_py)?;
        Ok(PyEventTrace {
            inner: trace,
            options: opts,
        })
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
        let s = self.inner.to_json_string().map_err(rjr_err_to_py)?;
        json_str_to_py(py, &s)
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
        let cand = self
            .inner
            .phase1_search
            .candidate_by_rank(0)
            .or_else(|| {
                self.inner
                    .phase1_search
                    .candidates
                    .iter()
                    .find(|c| c.is_winner)
            })
            .or_else(|| self.inner.phase1_search.candidates.first())
            .ok_or_else(|| rjr_value_err("EventTrace has no recorded candidates"))?;
        let s = serde_json::to_string(cand)
            .map_err(|e| rjr_value_err(format!("JSON serialization failed: {e}")))?;
        json_str_to_py(py, &s)
    }

    fn candidate_by_rank(&self, py: Python<'_>, rank: usize) -> PyResult<Option<Py<PyAny>>> {
        let Some(cand) = self.inner.phase1_search.candidate_by_rank(rank) else {
            return Ok(None);
        };
        let s = serde_json::to_string(cand)
            .map_err(|e| rjr_value_err(format!("JSON serialization failed: {e}")))?;
        Ok(Some(json_str_to_py(py, &s)?))
    }

    fn candidates(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let s = serde_json::to_string(&self.inner.phase1_search.candidates)
            .map_err(|e| rjr_value_err(format!("JSON serialization failed: {e}")))?;
        json_str_to_py(py, &s)
    }

    fn observables(&self) -> PyJetsLepsIsrEvent {
        PyJetsLepsIsrEvent {
            inner: self.inner.phase4_observables.output.clone(),
        }
    }

    fn edge_boost(&self, node_id_or_name: &Bound<'_, PyAny>) -> PyResult<(PyVec3, f64)> {
        let node_id = self.resolve_node_id(node_id_or_name, "node_id_or_name")?;
        let node = &self.inner.phase3_frame_tree.nodes[node_id];
        Ok((PyVec3::from(node.boost_from_parent), node.gamma_from_parent))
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
        let branch = match p2.split_branch {
            SplitBranch::BranchA => "BranchA",
            SplitBranch::BranchB => "BranchB",
            SplitBranch::BranchC => "BranchC",
        };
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
            branch, p2.m_i, p2.y_v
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
        let jet_vecs = extract_four_vectors(jets, cartesian, "jets")?;
        let lep_vecs = extract_four_vectors(leptons, cartesian, "leptons")?;
        let met_vec = extract_met(met, cartesian, "met")?;
        let btags = extract_btag_flags(jet_is_btag, jet_vecs.len())?;

        let solver = &mut self.inner;
        let out = py
            .detach(|| {
                let input = EventInputRef::with_btags(&jet_vecs, &btags, &lep_vecs, met_vec);
                solver.solve_ref(input)
            })
            .map_err(rjr_err_to_py)?;
        Ok(PyJetsLepsIsrEvent { inner: out })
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
        let jet_vecs = extract_four_vectors(jets, cartesian, "jets")?;
        let lep_vecs = extract_four_vectors(leptons, cartesian, "leptons")?;
        let met_vec = extract_met(met, cartesian, "met")?;

        let solver = &mut self.inner;
        let out = py
            .detach(|| {
                let input = EventInputRef::new(&jet_vecs, &lep_vecs, met_vec);
                solver.solve_ref(input)
            })
            .map_err(rjr_err_to_py)?;
        Ok(PyLepsIsrEvent { inner: out })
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
    let jet_vecs = extract_four_vectors(jets, cartesian, "jets")?;
    let lep_vecs = extract_four_vectors(leptons, cartesian, "leptons")?;
    let met_vec = extract_met(met, cartesian, "met")?;
    let btags = extract_btag_flags(jet_is_btag, jet_vecs.len())?;

    let out = py
        .detach(|| {
            let input = EventInputRef::with_btags(&jet_vecs, &btags, &lep_vecs, met_vec);
            match max_trials {
                Some(cap) => JetsLepsIsrSolver::with_max_trials(cap).solve_ref(input),
                None => jets_leps_isr::solve_ref(input),
            }
        })
        .map_err(rjr_err_to_py)?;
    Ok(PyJetsLepsIsrEvent { inner: out })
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
    let jet_vecs = extract_four_vectors(jets, cartesian, "jets")?;
    let lep_vecs = extract_four_vectors(leptons, cartesian, "leptons")?;
    let met_vec = extract_met(met, cartesian, "met")?;

    let out = py
        .detach(|| {
            let input = EventInputRef::new(&jet_vecs, &lep_vecs, met_vec);
            match max_trials {
                Some(cap) => LepsIsrSolver::with_max_trials(cap).solve_ref(input),
                None => leps_isr::solve_ref(input),
            }
        })
        .map_err(rjr_err_to_py)?;
    Ok(PyLepsIsrEvent { inner: out })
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
    let jet_vecs = extract_four_vectors(jets, cartesian, "jets")?;
    let lep_vecs = extract_four_vectors(leptons, cartesian, "leptons")?;
    let met_vec = extract_met(met, cartesian, "met")?;
    let btags = extract_btag_flags(jet_is_btag, jet_vecs.len())?;

    let opts = TraceOptions::new()
        .with_inner_trials(include_inner_trials)
        .with_max_outer_candidates(max_outer_candidates)
        .with_max_trials(max_trials);
    let trace = py
        .detach(|| {
            let input = EventInputRef::with_btags(&jet_vecs, &btags, &lep_vecs, met_vec);
            solve_traced_ref(input, opts)
        })
        .map_err(rjr_err_to_py)?;
    Ok(PyEventTrace {
        inner: trace,
        options: opts,
    })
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
    let jet_vecs = extract_four_vectors(jets, cartesian, "jets")?;
    let lep_vecs = extract_four_vectors(leptons, cartesian, "leptons")?;
    let met_vec = extract_met(met, cartesian, "met")?;
    let btags = extract_btag_flags(jet_is_btag, jet_vecs.len())?;

    let cand = CandidateOverride {
        isr_mask,
        lep_mask,
        sjet_mask,
    };
    let opts = TraceOptions::new()
        .with_inner_trials(include_inner_trials)
        .with_max_outer_candidates(max_outer_candidates)
        .with_max_trials(max_trials);
    let trace = py
        .detach(|| {
            let input = EventInputRef::with_btags(&jet_vecs, &btags, &lep_vecs, met_vec);
            solve_with_override_ref(input, cand, opts)
        })
        .map_err(rjr_err_to_py)?;
    Ok(PyEventTrace {
        inner: trace,
        options: opts,
    })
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
