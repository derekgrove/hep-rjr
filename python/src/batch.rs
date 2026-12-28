use hep_rjr::isr::jets_leps_isr::{
    EventInputRef, JetsLepsIsrOutput, JetsLepsIsrSolver, DEFAULT_MAX_TRIALS,
};
use hep_rjr::isr::leps_isr::{LepsIsrOutput, LepsIsrSolver};
use hep_rjr::{FourVector, RjrError, Vec3};
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::convert::{
    check_same_len, extract_bool_1d, extract_offsets, rjr_err_to_py, rjr_value_err,
    validate_offsets_bound, FloatInput, FloatSlice,
};

fn parse_on_error(on_error: &str) -> PyResult<bool> {
    match on_error {
        "raise" => Ok(false),
        "invalid" => Ok(true),
        other => Err(rjr_value_err(format!(
            "on_error must be 'raise' or 'invalid', got {other:?}"
        ))),
    }
}

struct PackedJagged {
    offsets: Vec<i64>,
    values: Vec<i64>,
}

impl PackedJagged {
    fn with_events(n_events: usize) -> Self {
        let mut offsets = Vec::with_capacity(n_events + 1);
        offsets.push(0);
        Self {
            offsets,
            values: Vec::new(),
        }
    }

    #[inline]
    fn push_slice(&mut self, idxs: &[usize]) {
        for &v in idxs {
            self.values.push(v as i64);
        }
        self.offsets.push(self.values.len() as i64);
    }

    #[inline]
    fn push_empty(&mut self) {
        self.offsets.push(self.values.len() as i64);
    }

    fn into_py_tuple<'py>(
        self,
        py: Python<'py>,
    ) -> (
        Bound<'py, numpy::PyArray1<i64>>,
        Bound<'py, numpy::PyArray1<i64>>,
    ) {
        (self.offsets.into_pyarray(py), self.values.into_pyarray(py))
    }
}

struct T0Columns {
    valid: Vec<bool>,
    // Primary kinematics
    pt_isr: Vec<f64>,
    r_isr: Vec<f64>,
    m_perp: Vec<f64>,
    gamma_t: Vec<f64>,
    pt_cm: Vec<f64>,
    pz_cm: Vec<f64>,
    dphi_cm_i: Vec<f64>,
    dphi_met_v: Vec<f64>,
    lephad_e_ratio: Vec<f64>,
    lead_sjet_pt45: Vec<bool>,
    b_side_is_a: Vec<bool>,
    // Jagged indices
    index_jet_isr: PackedJagged,
    index_jet_s: PackedJagged,
    index_jet_a: PackedJagged,
    index_jet_b: PackedJagged,
    index_lep_s: PackedJagged,
    index_lep_a: PackedJagged,
    index_lep_b: PackedJagged,
    // Counts
    n_jet_isr: Vec<i64>,
    n_jet_s: Vec<i64>,
    n_jet_a: Vec<i64>,
    n_jet_b: Vec<i64>,
    n_bjet_isr: Vec<i64>,
    n_bjet_s: Vec<i64>,
    n_bjet_a: Vec<i64>,
    n_bjet_b: Vec<i64>,
    n_lep_s: Vec<i64>,
    n_lep_a: Vec<i64>,
    n_lep_b: Vec<i64>,
    // Extended t = 0 observables
    eta_cm: Vec<f64>,
    phi_cm: Vec<f64>,
    m_cm: Vec<f64>,
    cos_cm: Vec<f64>,
    dphi_cm: Vec<f64>,
    p_s: Vec<f64>,
    m_s: Vec<f64>,
    cos_s: Vec<f64>,
    dphi_s: Vec<f64>,
    dphi_si: Vec<f64>,
    pt_s: Vec<f64>,
    eta_s: Vec<f64>,
    phi_s: Vec<f64>,
    pz_s: Vec<f64>,
    m_x2a: Vec<f64>,
    m_x2b: Vec<f64>,
    m_v: Vec<f64>,
    m_va: Vec<f64>,
    m_vb: Vec<f64>,
    m_ja: Vec<f64>,
    m_jb: Vec<f64>,
    m_la: Vec<f64>,
    m_lb: Vec<f64>,
    cos_ja: Vec<f64>,
    cos_jb: Vec<f64>,
    cos_la: Vec<f64>,
    cos_lb: Vec<f64>,
    p_isr: Vec<f64>,
    m_isr: Vec<f64>,
    r_isr_t: Vec<f64>,
    p_x2: Vec<f64>,
    p_x2_boost_t: Vec<f64>,
    m_x2a_boost_t: Vec<f64>,
    m_x2b_boost_t: Vec<f64>,
    m_s_perp_cm0: Vec<f64>,
    m_a_perp_cm0: Vec<f64>,
    m_b_perp_cm0: Vec<f64>,
    m_q_perp_cm0: Vec<f64>,
    gamma_perp_cm0: Vec<f64>,
    m_s_cm0: Vec<f64>,
    m_a_cm0: Vec<f64>,
    m_b_cm0: Vec<f64>,
    m_q_cm0: Vec<f64>,
    gamma_cm0: Vec<f64>,
    m_qv: Vec<f64>,
    gamma_v: Vec<f64>,
    cos_decay_angle_s: Vec<f64>,
    cos_decay_angle_pa: Vec<f64>,
    cos_decay_angle_pb: Vec<f64>,
    e_lep_lab: Vec<f64>,
    e_had_lab: Vec<f64>,
    e_l: Vec<f64>,
    e_j: Vec<f64>,
    e_l_boost_t: Vec<f64>,
    e_j_boost_t: Vec<f64>,
}

impl T0Columns {
    fn with_capacity(n: usize) -> Self {
        Self {
            valid: Vec::with_capacity(n),
            pt_isr: Vec::with_capacity(n),
            r_isr: Vec::with_capacity(n),
            m_perp: Vec::with_capacity(n),
            gamma_t: Vec::with_capacity(n),
            pt_cm: Vec::with_capacity(n),
            pz_cm: Vec::with_capacity(n),
            dphi_cm_i: Vec::with_capacity(n),
            dphi_met_v: Vec::with_capacity(n),
            lephad_e_ratio: Vec::with_capacity(n),
            lead_sjet_pt45: Vec::with_capacity(n),
            b_side_is_a: Vec::with_capacity(n),
            index_jet_isr: PackedJagged::with_events(n),
            index_jet_s: PackedJagged::with_events(n),
            index_jet_a: PackedJagged::with_events(n),
            index_jet_b: PackedJagged::with_events(n),
            index_lep_s: PackedJagged::with_events(n),
            index_lep_a: PackedJagged::with_events(n),
            index_lep_b: PackedJagged::with_events(n),
            n_jet_isr: Vec::with_capacity(n),
            n_jet_s: Vec::with_capacity(n),
            n_jet_a: Vec::with_capacity(n),
            n_jet_b: Vec::with_capacity(n),
            n_bjet_isr: Vec::with_capacity(n),
            n_bjet_s: Vec::with_capacity(n),
            n_bjet_a: Vec::with_capacity(n),
            n_bjet_b: Vec::with_capacity(n),
            n_lep_s: Vec::with_capacity(n),
            n_lep_a: Vec::with_capacity(n),
            n_lep_b: Vec::with_capacity(n),
            eta_cm: Vec::with_capacity(n),
            phi_cm: Vec::with_capacity(n),
            m_cm: Vec::with_capacity(n),
            cos_cm: Vec::with_capacity(n),
            dphi_cm: Vec::with_capacity(n),
            p_s: Vec::with_capacity(n),
            m_s: Vec::with_capacity(n),
            cos_s: Vec::with_capacity(n),
            dphi_s: Vec::with_capacity(n),
            dphi_si: Vec::with_capacity(n),
            pt_s: Vec::with_capacity(n),
            eta_s: Vec::with_capacity(n),
            phi_s: Vec::with_capacity(n),
            pz_s: Vec::with_capacity(n),
            m_x2a: Vec::with_capacity(n),
            m_x2b: Vec::with_capacity(n),
            m_v: Vec::with_capacity(n),
            m_va: Vec::with_capacity(n),
            m_vb: Vec::with_capacity(n),
            m_ja: Vec::with_capacity(n),
            m_jb: Vec::with_capacity(n),
            m_la: Vec::with_capacity(n),
            m_lb: Vec::with_capacity(n),
            cos_ja: Vec::with_capacity(n),
            cos_jb: Vec::with_capacity(n),
            cos_la: Vec::with_capacity(n),
            cos_lb: Vec::with_capacity(n),
            p_isr: Vec::with_capacity(n),
            m_isr: Vec::with_capacity(n),
            r_isr_t: Vec::with_capacity(n),
            p_x2: Vec::with_capacity(n),
            p_x2_boost_t: Vec::with_capacity(n),
            m_x2a_boost_t: Vec::with_capacity(n),
            m_x2b_boost_t: Vec::with_capacity(n),
            m_s_perp_cm0: Vec::with_capacity(n),
            m_a_perp_cm0: Vec::with_capacity(n),
            m_b_perp_cm0: Vec::with_capacity(n),
            m_q_perp_cm0: Vec::with_capacity(n),
            gamma_perp_cm0: Vec::with_capacity(n),
            m_s_cm0: Vec::with_capacity(n),
            m_a_cm0: Vec::with_capacity(n),
            m_b_cm0: Vec::with_capacity(n),
            m_q_cm0: Vec::with_capacity(n),
            gamma_cm0: Vec::with_capacity(n),
            m_qv: Vec::with_capacity(n),
            gamma_v: Vec::with_capacity(n),
            cos_decay_angle_s: Vec::with_capacity(n),
            cos_decay_angle_pa: Vec::with_capacity(n),
            cos_decay_angle_pb: Vec::with_capacity(n),
            e_lep_lab: Vec::with_capacity(n),
            e_had_lab: Vec::with_capacity(n),
            e_l: Vec::with_capacity(n),
            e_j: Vec::with_capacity(n),
            e_l_boost_t: Vec::with_capacity(n),
            e_j_boost_t: Vec::with_capacity(n),
        }
    }

    fn push_valid(&mut self, o: &JetsLepsIsrOutput) {
        self.valid.push(true);
        self.pt_isr.push(o.pt_isr);
        self.r_isr.push(o.r_isr);
        self.m_perp.push(o.m_perp);
        self.gamma_t.push(o.gamma_t);
        self.pt_cm.push(o.pt_cm);
        self.pz_cm.push(o.pz_cm);
        self.dphi_cm_i.push(o.dphi_cm_i);
        self.dphi_met_v.push(o.dphi_met_v);
        self.lephad_e_ratio.push(o.lephad_e_ratio);
        self.lead_sjet_pt45.push(o.lead_sjet_pt45);
        self.b_side_is_a.push(o.b_side_is_a);

        self.index_jet_isr.push_slice(&o.index_jet_isr);
        self.index_jet_s.push_slice(&o.index_jet_s);
        self.index_jet_a.push_slice(&o.index_jet_a);
        self.index_jet_b.push_slice(&o.index_jet_b);
        self.index_lep_s.push_slice(&o.index_lep_s);
        self.index_lep_a.push_slice(&o.index_lep_a);
        self.index_lep_b.push_slice(&o.index_lep_b);

        self.n_jet_isr.push(o.n_jet_isr as i64);
        self.n_jet_s.push(o.n_jet_s as i64);
        self.n_jet_a.push(o.n_jet_a as i64);
        self.n_jet_b.push(o.n_jet_b as i64);
        self.n_bjet_isr.push(o.n_bjet_isr as i64);
        self.n_bjet_s.push(o.n_bjet_s as i64);
        self.n_bjet_a.push(o.n_bjet_a as i64);
        self.n_bjet_b.push(o.n_bjet_b as i64);
        self.n_lep_s.push(o.n_lep_s as i64);
        self.n_lep_a.push(o.n_lep_a as i64);
        self.n_lep_b.push(o.n_lep_b as i64);

        self.eta_cm.push(o.eta_cm);
        self.phi_cm.push(o.phi_cm);
        self.m_cm.push(o.m_cm);
        self.cos_cm.push(o.cos_cm);
        self.dphi_cm.push(o.dphi_cm);
        self.p_s.push(o.p_s);
        self.m_s.push(o.m_s);
        self.cos_s.push(o.cos_s);
        self.dphi_s.push(o.dphi_s);
        self.dphi_si.push(o.dphi_si);
        self.pt_s.push(o.pt_s);
        self.eta_s.push(o.eta_s);
        self.phi_s.push(o.phi_s);
        self.pz_s.push(o.pz_s);
        self.m_x2a.push(o.m_x2a);
        self.m_x2b.push(o.m_x2b);
        self.m_v.push(o.m_v);
        self.m_va.push(o.m_va);
        self.m_vb.push(o.m_vb);
        self.m_ja.push(o.m_ja);
        self.m_jb.push(o.m_jb);
        self.m_la.push(o.m_la);
        self.m_lb.push(o.m_lb);
        self.cos_ja.push(o.cos_ja);
        self.cos_jb.push(o.cos_jb);
        self.cos_la.push(o.cos_la);
        self.cos_lb.push(o.cos_lb);
        self.p_isr.push(o.p_isr);
        self.m_isr.push(o.m_isr);
        self.r_isr_t.push(o.r_isr_t);
        self.p_x2.push(o.p_x2);
        self.p_x2_boost_t.push(o.p_x2_boost_t);
        self.m_x2a_boost_t.push(o.m_x2a_boost_t);
        self.m_x2b_boost_t.push(o.m_x2b_boost_t);
        self.m_s_perp_cm0.push(o.m_s_perp_cm0);
        self.m_a_perp_cm0.push(o.m_a_perp_cm0);
        self.m_b_perp_cm0.push(o.m_b_perp_cm0);
        self.m_q_perp_cm0.push(o.m_q_perp_cm0);
        self.gamma_perp_cm0.push(o.gamma_perp_cm0);
        self.m_s_cm0.push(o.m_s_cm0);
        self.m_a_cm0.push(o.m_a_cm0);
        self.m_b_cm0.push(o.m_b_cm0);
        self.m_q_cm0.push(o.m_q_cm0);
        self.gamma_cm0.push(o.gamma_cm0);
        self.m_qv.push(o.m_qv);
        self.gamma_v.push(o.gamma_v);
        self.cos_decay_angle_s.push(o.cos_decay_angle_s);
        self.cos_decay_angle_pa.push(o.cos_decay_angle_pa);
        self.cos_decay_angle_pb.push(o.cos_decay_angle_pb);
        self.e_lep_lab.push(o.e_lep_lab);
        self.e_had_lab.push(o.e_had_lab);
        self.e_l.push(o.e_l);
        self.e_j.push(o.e_j);
        self.e_l_boost_t.push(o.e_l_boost_t);
        self.e_j_boost_t.push(o.e_j_boost_t);
    }

    fn push_invalid(&mut self) {
        self.valid.push(false);
        self.pt_isr.push(f64::NAN);
        self.r_isr.push(f64::NAN);
        self.m_perp.push(f64::NAN);
        self.gamma_t.push(f64::NAN);
        self.pt_cm.push(f64::NAN);
        self.pz_cm.push(f64::NAN);
        self.dphi_cm_i.push(f64::NAN);
        self.dphi_met_v.push(f64::NAN);
        self.lephad_e_ratio.push(f64::NAN);
        self.lead_sjet_pt45.push(false);
        self.b_side_is_a.push(false);

        self.index_jet_isr.push_empty();
        self.index_jet_s.push_empty();
        self.index_jet_a.push_empty();
        self.index_jet_b.push_empty();
        self.index_lep_s.push_empty();
        self.index_lep_a.push_empty();
        self.index_lep_b.push_empty();

        self.n_jet_isr.push(0);
        self.n_jet_s.push(0);
        self.n_jet_a.push(0);
        self.n_jet_b.push(0);
        self.n_bjet_isr.push(0);
        self.n_bjet_s.push(0);
        self.n_bjet_a.push(0);
        self.n_bjet_b.push(0);
        self.n_lep_s.push(0);
        self.n_lep_a.push(0);
        self.n_lep_b.push(0);

        self.eta_cm.push(f64::NAN);
        self.phi_cm.push(f64::NAN);
        self.m_cm.push(f64::NAN);
        self.cos_cm.push(f64::NAN);
        self.dphi_cm.push(f64::NAN);
        self.p_s.push(f64::NAN);
        self.m_s.push(f64::NAN);
        self.cos_s.push(f64::NAN);
        self.dphi_s.push(f64::NAN);
        self.dphi_si.push(f64::NAN);
        self.pt_s.push(f64::NAN);
        self.eta_s.push(f64::NAN);
        self.phi_s.push(f64::NAN);
        self.pz_s.push(f64::NAN);
        self.m_x2a.push(f64::NAN);
        self.m_x2b.push(f64::NAN);
        self.m_v.push(f64::NAN);
        self.m_va.push(f64::NAN);
        self.m_vb.push(f64::NAN);
        self.m_ja.push(f64::NAN);
        self.m_jb.push(f64::NAN);
        self.m_la.push(f64::NAN);
        self.m_lb.push(f64::NAN);
        self.cos_ja.push(f64::NAN);
        self.cos_jb.push(f64::NAN);
        self.cos_la.push(f64::NAN);
        self.cos_lb.push(f64::NAN);
        self.p_isr.push(f64::NAN);
        self.m_isr.push(f64::NAN);
        self.r_isr_t.push(f64::NAN);
        self.p_x2.push(f64::NAN);
        self.p_x2_boost_t.push(f64::NAN);
        self.m_x2a_boost_t.push(f64::NAN);
        self.m_x2b_boost_t.push(f64::NAN);
        self.m_s_perp_cm0.push(f64::NAN);
        self.m_a_perp_cm0.push(f64::NAN);
        self.m_b_perp_cm0.push(f64::NAN);
        self.m_q_perp_cm0.push(f64::NAN);
        self.gamma_perp_cm0.push(f64::NAN);
        self.m_s_cm0.push(f64::NAN);
        self.m_a_cm0.push(f64::NAN);
        self.m_b_cm0.push(f64::NAN);
        self.m_q_cm0.push(f64::NAN);
        self.gamma_cm0.push(f64::NAN);
        self.m_qv.push(f64::NAN);
        self.gamma_v.push(f64::NAN);
        self.cos_decay_angle_s.push(f64::NAN);
        self.cos_decay_angle_pa.push(f64::NAN);
        self.cos_decay_angle_pb.push(f64::NAN);
        self.e_lep_lab.push(f64::NAN);
        self.e_had_lab.push(f64::NAN);
        self.e_l.push(f64::NAN);
        self.e_j.push(f64::NAN);
        self.e_l_boost_t.push(f64::NAN);
        self.e_j_boost_t.push(f64::NAN);
    }

    fn into_py_dict<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("valid", self.valid.into_pyarray(py))?;
        d.set_item("pt_isr", self.pt_isr.into_pyarray(py))?;
        d.set_item("r_isr", self.r_isr.into_pyarray(py))?;
        d.set_item("m_perp", self.m_perp.into_pyarray(py))?;
        d.set_item("gamma_t", self.gamma_t.into_pyarray(py))?;
        d.set_item("pt_cm", self.pt_cm.into_pyarray(py))?;
        d.set_item("pz_cm", self.pz_cm.into_pyarray(py))?;
        d.set_item("dphi_cm_i", self.dphi_cm_i.into_pyarray(py))?;
        d.set_item("dphi_met_v", self.dphi_met_v.into_pyarray(py))?;
        d.set_item("lephad_e_ratio", self.lephad_e_ratio.into_pyarray(py))?;
        d.set_item("lead_sjet_pt45", self.lead_sjet_pt45.into_pyarray(py))?;
        d.set_item("b_side_is_a", self.b_side_is_a.into_pyarray(py))?;

        d.set_item("index_jet_isr", self.index_jet_isr.into_py_tuple(py))?;
        d.set_item("index_jet_s", self.index_jet_s.into_py_tuple(py))?;
        d.set_item("index_jet_a", self.index_jet_a.into_py_tuple(py))?;
        d.set_item("index_jet_b", self.index_jet_b.into_py_tuple(py))?;
        d.set_item("index_lep_s", self.index_lep_s.into_py_tuple(py))?;
        d.set_item("index_lep_a", self.index_lep_a.into_py_tuple(py))?;
        d.set_item("index_lep_b", self.index_lep_b.into_py_tuple(py))?;

        d.set_item("n_jet_isr", self.n_jet_isr.into_pyarray(py))?;
        d.set_item("n_jet_s", self.n_jet_s.into_pyarray(py))?;
        d.set_item("n_jet_a", self.n_jet_a.into_pyarray(py))?;
        d.set_item("n_jet_b", self.n_jet_b.into_pyarray(py))?;
        d.set_item("n_bjet_isr", self.n_bjet_isr.into_pyarray(py))?;
        d.set_item("n_bjet_s", self.n_bjet_s.into_pyarray(py))?;
        d.set_item("n_bjet_a", self.n_bjet_a.into_pyarray(py))?;
        d.set_item("n_bjet_b", self.n_bjet_b.into_pyarray(py))?;
        d.set_item("n_lep_s", self.n_lep_s.into_pyarray(py))?;
        d.set_item("n_lep_a", self.n_lep_a.into_pyarray(py))?;
        d.set_item("n_lep_b", self.n_lep_b.into_pyarray(py))?;

        d.set_item("eta_cm", self.eta_cm.into_pyarray(py))?;
        d.set_item("phi_cm", self.phi_cm.into_pyarray(py))?;
        d.set_item("m_cm", self.m_cm.into_pyarray(py))?;
        d.set_item("cos_cm", self.cos_cm.into_pyarray(py))?;
        d.set_item("dphi_cm", self.dphi_cm.into_pyarray(py))?;
        d.set_item("p_s", self.p_s.into_pyarray(py))?;
        d.set_item("m_s", self.m_s.into_pyarray(py))?;
        d.set_item("cos_s", self.cos_s.into_pyarray(py))?;
        d.set_item("dphi_s", self.dphi_s.into_pyarray(py))?;
        d.set_item("dphi_si", self.dphi_si.into_pyarray(py))?;
        d.set_item("pt_s", self.pt_s.into_pyarray(py))?;
        d.set_item("eta_s", self.eta_s.into_pyarray(py))?;
        d.set_item("phi_s", self.phi_s.into_pyarray(py))?;
        d.set_item("pz_s", self.pz_s.into_pyarray(py))?;
        d.set_item("m_x2a", self.m_x2a.into_pyarray(py))?;
        d.set_item("m_x2b", self.m_x2b.into_pyarray(py))?;
        d.set_item("m_v", self.m_v.into_pyarray(py))?;
        d.set_item("m_va", self.m_va.into_pyarray(py))?;
        d.set_item("m_vb", self.m_vb.into_pyarray(py))?;
        d.set_item("m_ja", self.m_ja.into_pyarray(py))?;
        d.set_item("m_jb", self.m_jb.into_pyarray(py))?;
        d.set_item("m_la", self.m_la.into_pyarray(py))?;
        d.set_item("m_lb", self.m_lb.into_pyarray(py))?;
        d.set_item("cos_ja", self.cos_ja.into_pyarray(py))?;
        d.set_item("cos_jb", self.cos_jb.into_pyarray(py))?;
        d.set_item("cos_la", self.cos_la.into_pyarray(py))?;
        d.set_item("cos_lb", self.cos_lb.into_pyarray(py))?;
        d.set_item("p_isr", self.p_isr.into_pyarray(py))?;
        d.set_item("m_isr", self.m_isr.into_pyarray(py))?;
        d.set_item("r_isr_t", self.r_isr_t.into_pyarray(py))?;
        d.set_item("p_x2", self.p_x2.into_pyarray(py))?;
        d.set_item("p_x2_boost_t", self.p_x2_boost_t.into_pyarray(py))?;
        d.set_item("m_x2a_boost_t", self.m_x2a_boost_t.into_pyarray(py))?;
        d.set_item("m_x2b_boost_t", self.m_x2b_boost_t.into_pyarray(py))?;
        d.set_item("m_s_perp_cm0", self.m_s_perp_cm0.into_pyarray(py))?;
        d.set_item("m_a_perp_cm0", self.m_a_perp_cm0.into_pyarray(py))?;
        d.set_item("m_b_perp_cm0", self.m_b_perp_cm0.into_pyarray(py))?;
        d.set_item("m_q_perp_cm0", self.m_q_perp_cm0.into_pyarray(py))?;
        d.set_item("gamma_perp_cm0", self.gamma_perp_cm0.into_pyarray(py))?;
        d.set_item("m_s_cm0", self.m_s_cm0.into_pyarray(py))?;
        d.set_item("m_a_cm0", self.m_a_cm0.into_pyarray(py))?;
        d.set_item("m_b_cm0", self.m_b_cm0.into_pyarray(py))?;
        d.set_item("m_q_cm0", self.m_q_cm0.into_pyarray(py))?;
        d.set_item("gamma_cm0", self.gamma_cm0.into_pyarray(py))?;
        d.set_item("m_qv", self.m_qv.into_pyarray(py))?;
        d.set_item("gamma_v", self.gamma_v.into_pyarray(py))?;
        d.set_item("cos_decay_angle_s", self.cos_decay_angle_s.into_pyarray(py))?;
        d.set_item(
            "cos_decay_angle_pa",
            self.cos_decay_angle_pa.into_pyarray(py),
        )?;
        d.set_item(
            "cos_decay_angle_pb",
            self.cos_decay_angle_pb.into_pyarray(py),
        )?;
        d.set_item("e_lep_lab", self.e_lep_lab.into_pyarray(py))?;
        d.set_item("e_had_lab", self.e_had_lab.into_pyarray(py))?;
        d.set_item("e_l", self.e_l.into_pyarray(py))?;
        d.set_item("e_j", self.e_j.into_pyarray(py))?;
        d.set_item("e_l_boost_t", self.e_l_boost_t.into_pyarray(py))?;
        d.set_item("e_j_boost_t", self.e_j_boost_t.into_pyarray(py))?;
        Ok(d)
    }
}

struct T1Columns {
    valid: Vec<bool>,
    pt_isr: Vec<f64>,
    r_isr: Vec<f64>,
    m_perp: Vec<f64>,
    gamma_t: Vec<f64>,
    pt_cm: Vec<f64>,
    pz_cm: Vec<f64>,
    dphi_cm_i: Vec<f64>,
    dphi_met_v: Vec<f64>,
    m_s: Vec<f64>,
    m_pa: Vec<f64>,
    m_pb: Vec<f64>,
    m_va: Vec<f64>,
    m_vb: Vec<f64>,
    m_a_ratio: Vec<f64>,
    m_b_ratio: Vec<f64>,
    m_qv: Vec<f64>,
    gamma_v: Vec<f64>,
    m_perp0: Vec<f64>,
    gamma_t0: Vec<f64>,
    b_side_is_a: Vec<bool>,
    index_lep_a: PackedJagged,
    index_lep_b: PackedJagged,
    n_lep_a: Vec<i64>,
    n_lep_b: Vec<i64>,
}

impl T1Columns {
    fn with_capacity(n: usize) -> Self {
        Self {
            valid: Vec::with_capacity(n),
            pt_isr: Vec::with_capacity(n),
            r_isr: Vec::with_capacity(n),
            m_perp: Vec::with_capacity(n),
            gamma_t: Vec::with_capacity(n),
            pt_cm: Vec::with_capacity(n),
            pz_cm: Vec::with_capacity(n),
            dphi_cm_i: Vec::with_capacity(n),
            dphi_met_v: Vec::with_capacity(n),
            m_s: Vec::with_capacity(n),
            m_pa: Vec::with_capacity(n),
            m_pb: Vec::with_capacity(n),
            m_va: Vec::with_capacity(n),
            m_vb: Vec::with_capacity(n),
            m_a_ratio: Vec::with_capacity(n),
            m_b_ratio: Vec::with_capacity(n),
            m_qv: Vec::with_capacity(n),
            gamma_v: Vec::with_capacity(n),
            m_perp0: Vec::with_capacity(n),
            gamma_t0: Vec::with_capacity(n),
            b_side_is_a: Vec::with_capacity(n),
            index_lep_a: PackedJagged::with_events(n),
            index_lep_b: PackedJagged::with_events(n),
            n_lep_a: Vec::with_capacity(n),
            n_lep_b: Vec::with_capacity(n),
        }
    }

    fn push_valid(&mut self, o: &LepsIsrOutput) {
        self.valid.push(true);
        self.pt_isr.push(o.pt_isr);
        self.r_isr.push(o.r_isr);
        self.m_perp.push(o.m_perp);
        self.gamma_t.push(o.gamma_t);
        self.pt_cm.push(o.pt_cm);
        self.pz_cm.push(o.pz_cm);
        self.dphi_cm_i.push(o.dphi_cm_i);
        self.dphi_met_v.push(o.dphi_met_v);
        self.m_s.push(o.m_s);
        self.m_pa.push(o.m_pa);
        self.m_pb.push(o.m_pb);
        self.m_va.push(o.m_va);
        self.m_vb.push(o.m_vb);
        self.m_a_ratio.push(o.m_a_ratio);
        self.m_b_ratio.push(o.m_b_ratio);
        self.m_qv.push(o.m_qv);
        self.gamma_v.push(o.gamma_v);
        self.m_perp0.push(o.m_perp0);
        self.gamma_t0.push(o.gamma_t0);
        self.b_side_is_a.push(o.b_side_is_a);
        self.index_lep_a.push_slice(&o.index_lep_a);
        self.index_lep_b.push_slice(&o.index_lep_b);
        self.n_lep_a.push(o.n_lep_a as i64);
        self.n_lep_b.push(o.n_lep_b as i64);
    }

    fn push_invalid(&mut self) {
        self.valid.push(false);
        self.pt_isr.push(f64::NAN);
        self.r_isr.push(f64::NAN);
        self.m_perp.push(f64::NAN);
        self.gamma_t.push(f64::NAN);
        self.pt_cm.push(f64::NAN);
        self.pz_cm.push(f64::NAN);
        self.dphi_cm_i.push(f64::NAN);
        self.dphi_met_v.push(f64::NAN);
        self.m_s.push(f64::NAN);
        self.m_pa.push(f64::NAN);
        self.m_pb.push(f64::NAN);
        self.m_va.push(f64::NAN);
        self.m_vb.push(f64::NAN);
        self.m_a_ratio.push(f64::NAN);
        self.m_b_ratio.push(f64::NAN);
        self.m_qv.push(f64::NAN);
        self.gamma_v.push(f64::NAN);
        self.m_perp0.push(f64::NAN);
        self.gamma_t0.push(f64::NAN);
        self.b_side_is_a.push(false);
        self.index_lep_a.push_empty();
        self.index_lep_b.push_empty();
        self.n_lep_a.push(0);
        self.n_lep_b.push(0);
    }

    fn into_py_dict<'py>(self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("valid", self.valid.into_pyarray(py))?;
        d.set_item("pt_isr", self.pt_isr.into_pyarray(py))?;
        d.set_item("r_isr", self.r_isr.into_pyarray(py))?;
        d.set_item("m_perp", self.m_perp.into_pyarray(py))?;
        d.set_item("gamma_t", self.gamma_t.into_pyarray(py))?;
        d.set_item("pt_cm", self.pt_cm.into_pyarray(py))?;
        d.set_item("pz_cm", self.pz_cm.into_pyarray(py))?;
        d.set_item("dphi_cm_i", self.dphi_cm_i.into_pyarray(py))?;
        d.set_item("dphi_met_v", self.dphi_met_v.into_pyarray(py))?;
        d.set_item("m_s", self.m_s.into_pyarray(py))?;
        d.set_item("m_pa", self.m_pa.into_pyarray(py))?;
        d.set_item("m_pb", self.m_pb.into_pyarray(py))?;
        d.set_item("m_va", self.m_va.into_pyarray(py))?;
        d.set_item("m_vb", self.m_vb.into_pyarray(py))?;
        d.set_item("m_a_ratio", self.m_a_ratio.into_pyarray(py))?;
        d.set_item("m_b_ratio", self.m_b_ratio.into_pyarray(py))?;
        d.set_item("m_qv", self.m_qv.into_pyarray(py))?;
        d.set_item("gamma_v", self.gamma_v.into_pyarray(py))?;
        d.set_item("m_perp0", self.m_perp0.into_pyarray(py))?;
        d.set_item("gamma_t0", self.gamma_t0.into_pyarray(py))?;
        d.set_item("b_side_is_a", self.b_side_is_a.into_pyarray(py))?;
        d.set_item("index_lep_a", self.index_lep_a.into_py_tuple(py))?;
        d.set_item("index_lep_b", self.index_lep_b.into_py_tuple(py))?;
        d.set_item("n_lep_a", self.n_lep_a.into_pyarray(py))?;
        d.set_item("n_lep_b", self.n_lep_b.into_pyarray(py))?;
        Ok(d)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn solve_one_t0_event_into(
    ev: usize,
    j_off: &[usize],
    j_pt: FloatSlice<'_>,
    j_eta: FloatSlice<'_>,
    j_phi: FloatSlice<'_>,
    j_m: FloatSlice<'_>,
    j_btag: Option<&[bool]>,
    l_off: &[usize],
    l_pt: FloatSlice<'_>,
    l_eta: FloatSlice<'_>,
    l_phi: FloatSlice<'_>,
    l_m: FloatSlice<'_>,
    met_a: FloatSlice<'_>,
    met_b: FloatSlice<'_>,
    mask: Option<&[bool]>,
    cartesian: bool,
    cartesian_met: bool,
    solver: &mut JetsLepsIsrSolver,
    jets_buf: &mut Vec<FourVector>,
    leps_buf: &mut Vec<FourVector>,
    out_buf: &mut JetsLepsIsrOutput,
) -> Result<bool, RjrError> {
    if let Some(m) = mask {
        if !m[ev] {
            return Ok(false);
        }
    }
    let j_start = j_off[ev];
    let j_end = j_off[ev + 1];
    if j_start == j_end {
        return Ok(false);
    }
    let l_start = l_off[ev];
    let l_end = l_off[ev + 1];

    jets_buf.clear();
    jets_buf.reserve(j_end - j_start);
    for k in j_start..j_end {
        let v = if cartesian {
            FourVector::new(j_pt.get(k), j_eta.get(k), j_phi.get(k), j_m.get(k))
        } else {
            FourVector::from_pt_eta_phi_m(j_pt.get(k), j_eta.get(k), j_phi.get(k), j_m.get(k))
        };
        jets_buf.push(v);
    }

    leps_buf.clear();
    leps_buf.reserve(l_end - l_start);
    for k in l_start..l_end {
        let v = if cartesian {
            FourVector::new(l_pt.get(k), l_eta.get(k), l_phi.get(k), l_m.get(k))
        } else {
            FourVector::from_pt_eta_phi_m(l_pt.get(k), l_eta.get(k), l_phi.get(k), l_m.get(k))
        };
        leps_buf.push(v);
    }

    let btag_slice = j_btag.map_or(&[][..], |b| &b[j_start..j_end]);
    let met = if cartesian_met {
        Vec3::new(met_a.get(ev), met_b.get(ev), 0.0)
    } else {
        Vec3::from_pt_phi(met_a.get(ev), met_b.get(ev))
    };
    let input = EventInputRef::with_btags(jets_buf, btag_slice, leps_buf, met);
    solver.solve_ref_into_opt(input, out_buf)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn solve_one_t1_event_into(
    ev: usize,
    j_off: &[usize],
    j_pt: FloatSlice<'_>,
    j_eta: FloatSlice<'_>,
    j_phi: FloatSlice<'_>,
    j_m: FloatSlice<'_>,
    l_off: &[usize],
    l_pt: FloatSlice<'_>,
    l_eta: FloatSlice<'_>,
    l_phi: FloatSlice<'_>,
    l_m: FloatSlice<'_>,
    met_a: FloatSlice<'_>,
    met_b: FloatSlice<'_>,
    mask: Option<&[bool]>,
    cartesian: bool,
    cartesian_met: bool,
    solver: &mut LepsIsrSolver,
    jets_buf: &mut Vec<FourVector>,
    leps_buf: &mut Vec<FourVector>,
    out_buf: &mut LepsIsrOutput,
) -> Result<bool, RjrError> {
    if let Some(m) = mask {
        if !m[ev] {
            return Ok(false);
        }
    }
    let j_start = j_off[ev];
    let j_end = j_off[ev + 1];
    let l_start = l_off[ev];
    let l_end = l_off[ev + 1];
    if j_end == j_start || l_end - l_start < 2 {
        return Ok(false);
    }

    jets_buf.clear();
    jets_buf.reserve(j_end - j_start);
    for k in j_start..j_end {
        let v = if cartesian {
            FourVector::new(j_pt.get(k), j_eta.get(k), j_phi.get(k), j_m.get(k))
        } else {
            FourVector::from_pt_eta_phi_m(j_pt.get(k), j_eta.get(k), j_phi.get(k), j_m.get(k))
        };
        jets_buf.push(v);
    }

    leps_buf.clear();
    leps_buf.reserve(l_end - l_start);
    for k in l_start..l_end {
        let v = if cartesian {
            FourVector::new(l_pt.get(k), l_eta.get(k), l_phi.get(k), l_m.get(k))
        } else {
            FourVector::from_pt_eta_phi_m(l_pt.get(k), l_eta.get(k), l_phi.get(k), l_m.get(k))
        };
        leps_buf.push(v);
    }

    let met = if cartesian_met {
        Vec3::new(met_a.get(ev), met_b.get(ev), 0.0)
    } else {
        Vec3::from_pt_phi(met_a.get(ev), met_b.get(ev))
    };
    let input = EventInputRef::new(jets_buf, leps_buf, met);
    solver.solve_ref_into(input, out_buf)?;
    Ok(true)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    jet_offsets,
    jet_pt,
    jet_eta,
    jet_phi,
    jet_m,
    lep_offsets,
    lep_pt,
    lep_eta,
    lep_phi,
    lep_m,
    met_pt,
    met_phi,
    jet_is_btag = None,
    parallel = true,
    *,
    mask = None,
    cartesian = false,
    cartesian_met = false,
    on_error = "raise",
    max_trials = None
))]
pub fn jets_leps_isr_batch<'py>(
    py: Python<'py>,
    jet_offsets: &Bound<'py, PyAny>,
    jet_pt: &Bound<'py, PyAny>,
    jet_eta: &Bound<'py, PyAny>,
    jet_phi: &Bound<'py, PyAny>,
    jet_m: &Bound<'py, PyAny>,
    lep_offsets: &Bound<'py, PyAny>,
    lep_pt: &Bound<'py, PyAny>,
    lep_eta: &Bound<'py, PyAny>,
    lep_phi: &Bound<'py, PyAny>,
    lep_m: &Bound<'py, PyAny>,
    met_pt: &Bound<'py, PyAny>,
    met_phi: &Bound<'py, PyAny>,
    jet_is_btag: Option<&Bound<'py, PyAny>>,
    parallel: bool,
    mask: Option<&Bound<'py, PyAny>>,
    cartesian: bool,
    cartesian_met: bool,
    on_error: &str,
    max_trials: Option<u128>,
) -> PyResult<Bound<'py, PyDict>> {
    let lenient = parse_on_error(on_error)?;
    let max_trials = max_trials.unwrap_or(DEFAULT_MAX_TRIALS);

    let j_off = extract_offsets(jet_offsets, "jet_offsets")?;
    let j_pt = FloatInput::extract(jet_pt, "jet_pt")?;
    let j_eta = FloatInput::extract(jet_eta, "jet_eta")?;
    let j_phi = FloatInput::extract(jet_phi, "jet_phi")?;
    let j_m = FloatInput::extract(jet_m, "jet_m")?;

    let l_off = extract_offsets(lep_offsets, "lep_offsets")?;
    let l_pt = FloatInput::extract(lep_pt, "lep_pt")?;
    let l_eta = FloatInput::extract(lep_eta, "lep_eta")?;
    let l_phi = FloatInput::extract(lep_phi, "lep_phi")?;
    let l_m = FloatInput::extract(lep_m, "lep_m")?;

    let m_pt = FloatInput::extract(met_pt, "met_pt")?;
    let m_phi = FloatInput::extract(met_phi, "met_phi")?;
    let btag = jet_is_btag
        .map(|b| extract_bool_1d(b, "jet_is_btag"))
        .transpose()?;
    let mask_arr = mask.map(|m| extract_bool_1d(m, "mask")).transpose()?;

    let ctx = "jets_leps_isr_batch";
    check_same_len(j_pt.len(), j_eta.len(), ctx, "jet_pt", "jet_eta")?;
    check_same_len(j_pt.len(), j_phi.len(), ctx, "jet_pt", "jet_phi")?;
    check_same_len(j_pt.len(), j_m.len(), ctx, "jet_pt", "jet_m")?;
    if let Some(ref b) = btag {
        check_same_len(j_pt.len(), b.len(), ctx, "jet_pt", "jet_is_btag")?;
    }
    check_same_len(l_pt.len(), l_eta.len(), ctx, "lep_pt", "lep_eta")?;
    check_same_len(l_pt.len(), l_phi.len(), ctx, "lep_pt", "lep_phi")?;
    check_same_len(l_pt.len(), l_m.len(), ctx, "lep_pt", "lep_m")?;

    let n_events = j_off.events();
    check_same_len(n_events, l_off.events(), ctx, "jet_offsets", "lep_offsets")?;
    check_same_len(n_events, m_pt.len(), ctx, "jet_offsets", "met_pt")?;
    check_same_len(n_events, m_phi.len(), ctx, "jet_offsets", "met_phi")?;
    if let Some(ref m) = mask_arr {
        check_same_len(n_events, m.len(), ctx, "jet_offsets", "mask")?;
    }

    let j_off_s = j_off.as_slice();
    let l_off_s = l_off.as_slice();
    validate_offsets_bound(j_off_s, j_pt.len(), ctx)?;
    validate_offsets_bound(l_off_s, l_pt.len(), ctx)?;

    let j_pt_s = j_pt.as_float_slice();
    let j_eta_s = j_eta.as_float_slice();
    let j_phi_s = j_phi.as_float_slice();
    let j_m_s = j_m.as_float_slice();
    let btag_s = btag.as_ref().map(|b| b.as_slice());
    let mask_s = mask_arr.as_ref().map(|m| m.as_slice());

    let l_pt_s = l_pt.as_float_slice();
    let l_eta_s = l_eta.as_float_slice();
    let l_phi_s = l_phi.as_float_slice();
    let l_m_s = l_m.as_float_slice();

    let m_pt_s = m_pt.as_float_slice();
    let m_phi_s = m_phi.as_float_slice();

    let cols = py
        .detach(move || -> Result<T0Columns, RjrError> {
            let mut cols = T0Columns::with_capacity(n_events);
            if parallel {
                // Collect per-event Results first, then scan in ascending event order
                // so parallel error reporting is 100% deterministic (lowest failing index).
                let per_event: Vec<Result<Option<JetsLepsIsrOutput>, RjrError>> = (0..n_events)
                    .into_par_iter()
                    .map_init(
                        || {
                            (
                                JetsLepsIsrSolver::with_max_trials(max_trials),
                                Vec::new(),
                                Vec::new(),
                                JetsLepsIsrOutput::default(),
                            )
                        },
                        |(solver, jbuf, lbuf, obuf), ev| {
                            if solve_one_t0_event_into(
                                ev,
                                j_off_s,
                                j_pt_s,
                                j_eta_s,
                                j_phi_s,
                                j_m_s,
                                btag_s,
                                l_off_s,
                                l_pt_s,
                                l_eta_s,
                                l_phi_s,
                                l_m_s,
                                m_pt_s,
                                m_phi_s,
                                mask_s,
                                cartesian,
                                cartesian_met,
                                solver,
                                jbuf,
                                lbuf,
                                obuf,
                            )? {
                                Ok(Some(obuf.clone()))
                            } else {
                                Ok(None)
                            }
                        },
                    )
                    .collect();
                for (ev, res) in per_event.into_iter().enumerate() {
                    match res {
                        Ok(Some(o)) => cols.push_valid(&o),
                        Ok(None) => cols.push_invalid(),
                        Err(e) => {
                            if lenient {
                                cols.push_invalid();
                            } else {
                                return Err(e.in_event(ev));
                            }
                        }
                    }
                }
            } else {
                let mut solver = JetsLepsIsrSolver::with_max_trials(max_trials);
                let mut jbuf = Vec::new();
                let mut lbuf = Vec::new();
                let mut obuf = JetsLepsIsrOutput::default();
                for ev in 0..n_events {
                    match solve_one_t0_event_into(
                        ev,
                        j_off_s,
                        j_pt_s,
                        j_eta_s,
                        j_phi_s,
                        j_m_s,
                        btag_s,
                        l_off_s,
                        l_pt_s,
                        l_eta_s,
                        l_phi_s,
                        l_m_s,
                        m_pt_s,
                        m_phi_s,
                        mask_s,
                        cartesian,
                        cartesian_met,
                        &mut solver,
                        &mut jbuf,
                        &mut lbuf,
                        &mut obuf,
                    ) {
                        Ok(true) => cols.push_valid(&obuf),
                        Ok(false) => cols.push_invalid(),
                        Err(e) => {
                            if lenient {
                                cols.push_invalid();
                            } else {
                                return Err(e.in_event(ev));
                            }
                        }
                    }
                }
            }
            Ok(cols)
        })
        .map_err(rjr_err_to_py)?;

    cols.into_py_dict(py)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    jet_offsets,
    jet_pt,
    jet_eta,
    jet_phi,
    jet_m,
    lep_offsets,
    lep_pt,
    lep_eta,
    lep_phi,
    lep_m,
    met_pt,
    met_phi,
    parallel = true,
    *,
    mask = None,
    cartesian = false,
    cartesian_met = false,
    on_error = "raise",
    max_trials = None
))]
pub fn leps_isr_batch<'py>(
    py: Python<'py>,
    jet_offsets: &Bound<'py, PyAny>,
    jet_pt: &Bound<'py, PyAny>,
    jet_eta: &Bound<'py, PyAny>,
    jet_phi: &Bound<'py, PyAny>,
    jet_m: &Bound<'py, PyAny>,
    lep_offsets: &Bound<'py, PyAny>,
    lep_pt: &Bound<'py, PyAny>,
    lep_eta: &Bound<'py, PyAny>,
    lep_phi: &Bound<'py, PyAny>,
    lep_m: &Bound<'py, PyAny>,
    met_pt: &Bound<'py, PyAny>,
    met_phi: &Bound<'py, PyAny>,
    parallel: bool,
    mask: Option<&Bound<'py, PyAny>>,
    cartesian: bool,
    cartesian_met: bool,
    on_error: &str,
    max_trials: Option<u128>,
) -> PyResult<Bound<'py, PyDict>> {
    let lenient = parse_on_error(on_error)?;
    let max_trials = max_trials.unwrap_or(DEFAULT_MAX_TRIALS);

    let j_off = extract_offsets(jet_offsets, "jet_offsets")?;
    let j_pt = FloatInput::extract(jet_pt, "jet_pt")?;
    let j_eta = FloatInput::extract(jet_eta, "jet_eta")?;
    let j_phi = FloatInput::extract(jet_phi, "jet_phi")?;
    let j_m = FloatInput::extract(jet_m, "jet_m")?;

    let l_off = extract_offsets(lep_offsets, "lep_offsets")?;
    let l_pt = FloatInput::extract(lep_pt, "lep_pt")?;
    let l_eta = FloatInput::extract(lep_eta, "lep_eta")?;
    let l_phi = FloatInput::extract(lep_phi, "lep_phi")?;
    let l_m = FloatInput::extract(lep_m, "lep_m")?;

    let m_pt = FloatInput::extract(met_pt, "met_pt")?;
    let m_phi = FloatInput::extract(met_phi, "met_phi")?;
    let mask_arr = mask.map(|m| extract_bool_1d(m, "mask")).transpose()?;

    let ctx = "leps_isr_batch";
    check_same_len(j_pt.len(), j_eta.len(), ctx, "jet_pt", "jet_eta")?;
    check_same_len(j_pt.len(), j_phi.len(), ctx, "jet_pt", "jet_phi")?;
    check_same_len(j_pt.len(), j_m.len(), ctx, "jet_pt", "jet_m")?;
    check_same_len(l_pt.len(), l_eta.len(), ctx, "lep_pt", "lep_eta")?;
    check_same_len(l_pt.len(), l_phi.len(), ctx, "lep_pt", "lep_phi")?;
    check_same_len(l_pt.len(), l_m.len(), ctx, "lep_pt", "lep_m")?;

    let n_events = j_off.events();
    check_same_len(n_events, l_off.events(), ctx, "jet_offsets", "lep_offsets")?;
    check_same_len(n_events, m_pt.len(), ctx, "jet_offsets", "met_pt")?;
    check_same_len(n_events, m_phi.len(), ctx, "jet_offsets", "met_phi")?;
    if let Some(ref m) = mask_arr {
        check_same_len(n_events, m.len(), ctx, "jet_offsets", "mask")?;
    }

    let j_off_s = j_off.as_slice();
    let l_off_s = l_off.as_slice();
    validate_offsets_bound(j_off_s, j_pt.len(), ctx)?;
    validate_offsets_bound(l_off_s, l_pt.len(), ctx)?;

    let j_pt_s = j_pt.as_float_slice();
    let j_eta_s = j_eta.as_float_slice();
    let j_phi_s = j_phi.as_float_slice();
    let j_m_s = j_m.as_float_slice();
    let mask_s = mask_arr.as_ref().map(|m| m.as_slice());

    let l_pt_s = l_pt.as_float_slice();
    let l_eta_s = l_eta.as_float_slice();
    let l_phi_s = l_phi.as_float_slice();
    let l_m_s = l_m.as_float_slice();

    let m_pt_s = m_pt.as_float_slice();
    let m_phi_s = m_phi.as_float_slice();

    let cols = py
        .detach(move || -> Result<T1Columns, RjrError> {
            let mut cols = T1Columns::with_capacity(n_events);
            if parallel {
                let per_event: Vec<Result<Option<LepsIsrOutput>, RjrError>> = (0..n_events)
                    .into_par_iter()
                    .map_init(
                        || {
                            (
                                LepsIsrSolver::with_max_trials(max_trials),
                                Vec::new(),
                                Vec::new(),
                                LepsIsrOutput::default(),
                            )
                        },
                        |(solver, jbuf, lbuf, obuf), ev| {
                            if solve_one_t1_event_into(
                                ev,
                                j_off_s,
                                j_pt_s,
                                j_eta_s,
                                j_phi_s,
                                j_m_s,
                                l_off_s,
                                l_pt_s,
                                l_eta_s,
                                l_phi_s,
                                l_m_s,
                                m_pt_s,
                                m_phi_s,
                                mask_s,
                                cartesian,
                                cartesian_met,
                                solver,
                                jbuf,
                                lbuf,
                                obuf,
                            )? {
                                Ok(Some(obuf.clone()))
                            } else {
                                Ok(None)
                            }
                        },
                    )
                    .collect();
                for (ev, res) in per_event.into_iter().enumerate() {
                    match res {
                        Ok(Some(o)) => cols.push_valid(&o),
                        Ok(None) => cols.push_invalid(),
                        Err(e) => {
                            if lenient {
                                cols.push_invalid();
                            } else {
                                return Err(e.in_event(ev));
                            }
                        }
                    }
                }
            } else {
                let mut solver = LepsIsrSolver::with_max_trials(max_trials);
                let mut jbuf = Vec::new();
                let mut lbuf = Vec::new();
                let mut obuf = LepsIsrOutput::default();
                for ev in 0..n_events {
                    match solve_one_t1_event_into(
                        ev,
                        j_off_s,
                        j_pt_s,
                        j_eta_s,
                        j_phi_s,
                        j_m_s,
                        l_off_s,
                        l_pt_s,
                        l_eta_s,
                        l_phi_s,
                        l_m_s,
                        m_pt_s,
                        m_phi_s,
                        mask_s,
                        cartesian,
                        cartesian_met,
                        &mut solver,
                        &mut jbuf,
                        &mut lbuf,
                        &mut obuf,
                    ) {
                        Ok(true) => cols.push_valid(&obuf),
                        Ok(false) => cols.push_invalid(),
                        Err(e) => {
                            if lenient {
                                cols.push_invalid();
                            } else {
                                return Err(e.in_event(ev));
                            }
                        }
                    }
                }
            }
            Ok(cols)
        })
        .map_err(rjr_err_to_py)?;

    cols.into_py_dict(py)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(jets_leps_isr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(leps_isr_batch, m)?)?;
    Ok(())
}
