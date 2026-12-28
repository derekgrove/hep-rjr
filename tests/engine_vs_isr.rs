//! Bit-for-bit (`0 ULP`) cross-layer equivalence tests between Layer 1
//! (`hep_rjr::engine::LabTree`) and Layer 2 (`hep_rjr::isr`).

use hep_rjr::engine::{
    EngineTraceOptions, EventData, JetsLepsIsrHandles, JigsawOverride, LabTree, LepsIsrHandles,
    SolvedTree,
};
use hep_rjr::isr::{
    jets_leps_isr, leps_isr, solve_traced, solve_with_override, CandidateOverride, EventInput,
    SplitBranch, TraceOptions,
};
use hep_rjr::lorentz::{clamp_nonneg, FourVector, Vec3};

const GOLDEN_JSON: &str = include_str!("fixtures/golden_events.json");

fn assert_bits_eq(got: f64, want: f64, label: &str) {
    if got.is_nan() && want.is_nan() {
        return;
    }
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{label}: 0-ULP mismatch got={got:.17e} (0x{:016x}) want={want:.17e} (0x{:016x}) diff={:.3e}",
        got.to_bits(),
        want.to_bits(),
        (got - want).abs()
    );
}

#[inline]
fn remove_parallel_boost(v: FourVector, b: Vec3) -> FourVector {
    let mag = b.mag();
    if !mag.is_nan() && mag < 1.0 {
        v.boost(-b)
    } else {
        FourVector::from_vect_m(Vec3::ZERO, clamp_nonneg(v.m()))
    }
}

/// Evaluates all `JetsLeps_ISR` observables directly from a Layer 1 `SolvedTree`.
struct EngineT0Observables {
    b_side_is_a: bool,
    index_jet_isr: Vec<usize>,
    index_jet_s: Vec<usize>,
    index_jet_a: Vec<usize>,
    index_jet_b: Vec<usize>,
    index_lep_a: Vec<usize>,
    index_lep_b: Vec<usize>,
    pt_cm: f64,
    pz_cm: f64,
    eta_cm: f64,
    phi_cm: f64,
    m_cm: f64,
    cos_cm: f64,
    dphi_cm: f64,
    dphi_cm_i: f64,
    dphi_met_v: f64,
    p_s: f64,
    m_s: f64,
    cos_s: f64,
    dphi_s: f64,
    dphi_si: f64,
    m_x2a: f64,
    m_x2b: f64,
    m_v: f64,
    m_va: f64,
    m_vb: f64,
    m_ja: f64,
    m_jb: f64,
    m_la: f64,
    m_lb: f64,
    p_isr: f64,
    m_isr: f64,
    pt_isr: f64,
    r_isr: f64,
    r_isr_t: f64,
    p_x2: f64,
    p_x2_boost_t: f64,
    m_x2a_boost_t: f64,
    m_x2b_boost_t: f64,
    m_perp: f64,
    gamma_t: f64,
    cos_decay_angle_pa: f64,
    cos_decay_angle_pb: f64,
    e_l: f64,
    e_j: f64,
    e_l_boost_t: f64,
    e_j_boost_t: f64,
}

fn extract_engine_t0(
    solved: &SolvedTree,
    h: &JetsLepsIsrHandles,
    met: Vec3,
    n_jet: usize,
    n_lep: usize,
) -> EngineT0Observables {
    let ja_lab = solved.four_vector(h.ja).unwrap();
    let jb_lab = solved.four_vector(h.jb).unwrap();
    let la_lab = solved.four_vector(h.la).unwrap();
    let lb_lab = solved.four_vector(h.lb).unwrap();
    let b_side_is_a = (lb_lab + jb_lab).m() > (la_lab + ja_lab).m();

    let mut index_jet_isr = Vec::new();
    let mut index_jet_s = Vec::new();
    let mut index_jet_a = Vec::new();
    let mut index_jet_b = Vec::new();
    for i in 0..n_jet {
        let f = solved.element_frame(h.comb_j, i).unwrap().unwrap();
        if f == h.isr {
            index_jet_isr.push(i);
        } else if f == h.ja {
            index_jet_s.push(i);
            if b_side_is_a {
                index_jet_b.push(i);
            } else {
                index_jet_a.push(i);
            }
        } else if f == h.jb {
            index_jet_s.push(i);
            if b_side_is_a {
                index_jet_a.push(i);
            } else {
                index_jet_b.push(i);
            }
        } else {
            panic!("unexpected jet frame {f:?}");
        }
    }

    let mut index_lep_a = Vec::new();
    let mut index_lep_b = Vec::new();
    for i in 0..n_lep {
        let f = solved.element_frame(h.comb_l, i).unwrap().unwrap();
        if f == h.la {
            if b_side_is_a {
                index_lep_b.push(i);
            } else {
                index_lep_a.push(i);
            }
        } else if f == h.lb {
            if b_side_is_a {
                index_lep_a.push(i);
            } else {
                index_lep_b.push(i);
            }
        } else {
            panic!("unexpected lep frame {f:?}");
        }
    }

    let cm_lab = solved.four_vector(h.cm).unwrap();
    let vp_s_cm = solved.four_vector_in(h.s, h.cm).unwrap();
    let s_vis_lab = solved.visible_four_vector(h.s).unwrap();

    let (m_x2a, m_x2b) = if b_side_is_a {
        (solved.mass(h.x2b).unwrap(), solved.mass(h.x2a).unwrap())
    } else {
        (solved.mass(h.x2a).unwrap(), solved.mass(h.x2b).unwrap())
    };
    let (m_va, m_vb) = if b_side_is_a {
        (
            solved.visible_four_vector(h.x2b).unwrap().m(),
            solved.visible_four_vector(h.x2a).unwrap().m(),
        )
    } else {
        (
            solved.visible_four_vector(h.x2a).unwrap().m(),
            solved.visible_four_vector(h.x2b).unwrap().m(),
        )
    };
    let (m_ja, m_jb, m_la, m_lb) = if b_side_is_a {
        (
            solved.mass(h.jb).unwrap(),
            solved.mass(h.ja).unwrap(),
            solved.mass(h.lb).unwrap(),
            solved.mass(h.la).unwrap(),
        )
    } else {
        (
            solved.mass(h.ja).unwrap(),
            solved.mass(h.jb).unwrap(),
            solved.mass(h.la).unwrap(),
            solved.mass(h.lb).unwrap(),
        )
    };

    let mut vp_ja_s = solved.four_vector_in(h.ja, h.s).unwrap();
    let mut vp_jb_s = solved.four_vector_in(h.jb, h.s).unwrap();
    let mut vp_la_s = solved.four_vector_in(h.la, h.s).unwrap();
    let mut vp_lb_s = solved.four_vector_in(h.lb, h.s).unwrap();
    let mut vp_ia_s = solved.four_vector_in(h.x1a, h.s).unwrap();
    let mut vp_ib_s = solved.four_vector_in(h.x1b, h.s).unwrap();

    let e_j = (vp_ja_s + vp_jb_s).e;
    let e_l = (vp_la_s + vp_lb_s).e;

    let p_x2 = (vp_ja_s + vp_la_s + vp_ia_s).p();
    let da_boost = vp_s_cm.vect().unit();
    let boost_vis = da_boost.scale(
        (vp_ja_s + vp_la_s + vp_jb_s + vp_lb_s)
            .boost_vector()
            .dot(da_boost),
    );
    let boost_inv = da_boost.scale((vp_ia_s + vp_ib_s).boost_vector().dot(da_boost));

    vp_ja_s = remove_parallel_boost(vp_ja_s, boost_vis);
    vp_jb_s = remove_parallel_boost(vp_jb_s, boost_vis);
    vp_la_s = remove_parallel_boost(vp_la_s, boost_vis);
    vp_lb_s = remove_parallel_boost(vp_lb_s, boost_vis);
    vp_ia_s = remove_parallel_boost(vp_ia_s, boost_inv);
    vp_ib_s = remove_parallel_boost(vp_ib_s, boost_inv);

    let e_j_boost_t = (vp_ja_s + vp_jb_s).e;
    let e_l_boost_t = (vp_la_s + vp_lb_s).e;

    let raw_a = vp_ja_s + vp_la_s + vp_ia_s;
    let raw_b = vp_jb_s + vp_lb_s + vp_ib_s;
    let p_x2_boost_t = raw_a.p();
    let (m_x2a_boost_t, m_x2b_boost_t) = if b_side_is_a {
        (raw_b.m(), raw_a.m())
    } else {
        (raw_a.m(), raw_b.m())
    };
    let m_perp =
        (m_x2a_boost_t * m_x2a_boost_t + m_x2b_boost_t * m_x2b_boost_t).sqrt() / 2.0_f64.sqrt();
    let gamma_t = 2.0 * m_perp
        / ((m_x2a_boost_t * m_x2a_boost_t + p_x2_boost_t * p_x2_boost_t).sqrt()
            + (m_x2b_boost_t * m_x2b_boost_t + p_x2_boost_t * p_x2_boost_t).sqrt());

    let v_p_isr = vp_s_cm.vect();
    let v_p_inv = (solved.four_vector_in(h.x1a, h.cm).unwrap()
        + solved.four_vector_in(h.x1b, h.cm).unwrap())
    .vect();
    let r_isr = v_p_inv.dot(v_p_isr.unit()).abs() / v_p_isr.mag();
    let v_pt_isr = solved
        .transverse_four_vector(h.s, h.cm, h.lab, Vec3::Z_AXIS)
        .unwrap()
        .vect();
    let v_pt_inv = (solved
        .transverse_four_vector(h.x1a, h.cm, h.lab, Vec3::Z_AXIS)
        .unwrap()
        + solved
            .transverse_four_vector(h.x1b, h.cm, h.lab, Vec3::Z_AXIS)
            .unwrap())
    .vect();
    let pt_isr = v_pt_isr.mag();
    let r_isr_t = v_pt_inv.dot(v_pt_isr.unit()).abs() / v_pt_isr.mag();

    let (cos_decay_angle_pa, cos_decay_angle_pb) = if b_side_is_a {
        (
            solved.cos_decay_angle(h.x2b, None).unwrap(),
            solved.cos_decay_angle(h.x2a, None).unwrap(),
        )
    } else {
        (
            solved.cos_decay_angle(h.x2a, None).unwrap(),
            solved.cos_decay_angle(h.x2b, None).unwrap(),
        )
    };

    EngineT0Observables {
        b_side_is_a,
        index_jet_isr,
        index_jet_s,
        index_jet_a,
        index_jet_b,
        index_lep_a,
        index_lep_b,
        pt_cm: cm_lab.pt(),
        pz_cm: cm_lab.pz,
        eta_cm: cm_lab.eta(),
        phi_cm: cm_lab.phi(),
        m_cm: cm_lab.m(),
        cos_cm: solved.cos_decay_angle(h.cm, None).unwrap(),
        dphi_cm: solved
            .delta_phi_decay_angle(h.cm, Vec3::Z_AXIS, h.lab)
            .unwrap(),
        dphi_cm_i: solved
            .delta_phi_boost_visible(h.cm, Vec3::Z_AXIS, h.lab)
            .unwrap(),
        dphi_met_v: s_vis_lab.vect().delta_phi(met),
        p_s: vp_s_cm.p(),
        m_s: solved.mass(h.s).unwrap(),
        cos_s: solved.cos_decay_angle(h.s, None).unwrap(),
        dphi_s: solved
            .delta_phi_decay_angle(h.s, Vec3::Z_AXIS, h.lab)
            .unwrap(),
        dphi_si: solved
            .delta_phi_boost_visible(h.s, Vec3::Z_AXIS, h.lab)
            .unwrap(),
        m_x2a,
        m_x2b,
        m_v: s_vis_lab.m(),
        m_va,
        m_vb,
        m_ja,
        m_jb,
        m_la,
        m_lb,
        p_isr: v_p_isr.mag(),
        m_isr: solved.mass(h.isr).unwrap(),
        pt_isr,
        r_isr,
        r_isr_t,
        p_x2,
        p_x2_boost_t,
        m_x2a_boost_t,
        m_x2b_boost_t,
        m_perp,
        gamma_t,
        cos_decay_angle_pa,
        cos_decay_angle_pb,
        e_l,
        e_j,
        e_l_boost_t,
        e_j_boost_t,
    }
}

fn assert_t0_bit_exact(
    label: &str,
    eng: &EngineT0Observables,
    cas: &jets_leps_isr::JetsLepsIsrOutput,
) {
    assert_eq!(eng.b_side_is_a, cas.b_side_is_a, "{label} BSideIsA");
    assert_eq!(
        eng.index_jet_isr, cas.index_jet_isr,
        "{label} index_jet_isr"
    );
    assert_eq!(eng.index_jet_s, cas.index_jet_s, "{label} index_jet_s");
    assert_eq!(eng.index_jet_a, cas.index_jet_a, "{label} index_jet_a");
    assert_eq!(eng.index_jet_b, cas.index_jet_b, "{label} index_jet_b");
    assert_eq!(eng.index_lep_a, cas.index_lep_a, "{label} index_lep_a");
    assert_eq!(eng.index_lep_b, cas.index_lep_b, "{label} index_lep_b");

    assert_bits_eq(eng.pt_cm, cas.pt_cm, &format!("{label} PTCM"));
    assert_bits_eq(eng.pz_cm, cas.pz_cm, &format!("{label} PzCM"));
    assert_bits_eq(eng.eta_cm, cas.eta_cm, &format!("{label} EtaCM"));
    assert_bits_eq(eng.phi_cm, cas.phi_cm, &format!("{label} PhiCM"));
    assert_bits_eq(eng.m_cm, cas.m_cm, &format!("{label} MCM"));
    assert_bits_eq(eng.cos_cm, cas.cos_cm, &format!("{label} cosCM"));
    assert_bits_eq(eng.dphi_cm, cas.dphi_cm, &format!("{label} dphiCM"));
    assert_bits_eq(eng.dphi_cm_i, cas.dphi_cm_i, &format!("{label} dphiCMI"));
    assert_bits_eq(
        eng.dphi_met_v,
        cas.dphi_met_v,
        &format!("{label} dphiMET_V"),
    );
    assert_bits_eq(eng.p_s, cas.p_s, &format!("{label} PS"));
    assert_bits_eq(eng.m_s, cas.m_s, &format!("{label} MS"));
    assert_bits_eq(eng.cos_s, cas.cos_s, &format!("{label} cosS"));
    assert_bits_eq(eng.dphi_s, cas.dphi_s, &format!("{label} dphiS"));
    assert_bits_eq(eng.dphi_si, cas.dphi_si, &format!("{label} dphiSI"));
    assert_bits_eq(eng.m_x2a, cas.m_x2a, &format!("{label} MX2a"));
    assert_bits_eq(eng.m_x2b, cas.m_x2b, &format!("{label} MX2b"));
    assert_bits_eq(eng.m_v, cas.m_v, &format!("{label} MV"));
    assert_bits_eq(eng.m_va, cas.m_va, &format!("{label} MVa"));
    assert_bits_eq(eng.m_vb, cas.m_vb, &format!("{label} MVb"));
    assert_bits_eq(eng.m_ja, cas.m_ja, &format!("{label} MJa"));
    assert_bits_eq(eng.m_jb, cas.m_jb, &format!("{label} MJb"));
    assert_bits_eq(eng.m_la, cas.m_la, &format!("{label} MLa"));
    assert_bits_eq(eng.m_lb, cas.m_lb, &format!("{label} MLb"));
    assert_bits_eq(eng.p_isr, cas.p_isr, &format!("{label} PISR"));
    assert_bits_eq(eng.m_isr, cas.m_isr, &format!("{label} MISR"));
    assert_bits_eq(eng.pt_isr, cas.pt_isr, &format!("{label} PTISR"));
    assert_bits_eq(eng.r_isr, cas.r_isr, &format!("{label} RISR"));
    assert_bits_eq(eng.r_isr_t, cas.r_isr_t, &format!("{label} RISRT"));
    assert_bits_eq(eng.p_x2, cas.p_x2, &format!("{label} PX2"));
    assert_bits_eq(
        eng.p_x2_boost_t,
        cas.p_x2_boost_t,
        &format!("{label} PX2_BoostT"),
    );
    assert_bits_eq(
        eng.m_x2a_boost_t,
        cas.m_x2a_boost_t,
        &format!("{label} MX2a_BoostT"),
    );
    assert_bits_eq(
        eng.m_x2b_boost_t,
        cas.m_x2b_boost_t,
        &format!("{label} MX2b_BoostT"),
    );
    assert_bits_eq(eng.m_perp, cas.m_perp, &format!("{label} Mperp"));
    assert_bits_eq(eng.gamma_t, cas.gamma_t, &format!("{label} gammaT"));
    assert_bits_eq(
        eng.cos_decay_angle_pa,
        cas.cos_decay_angle_pa,
        &format!("{label} CosDecayAngle_Pa"),
    );
    assert_bits_eq(
        eng.cos_decay_angle_pb,
        cas.cos_decay_angle_pb,
        &format!("{label} CosDecayAngle_Pb"),
    );
    assert_bits_eq(eng.e_l, cas.e_l, &format!("{label} EL"));
    assert_bits_eq(eng.e_j, cas.e_j, &format!("{label} EJ"));
    assert_bits_eq(
        eng.e_l_boost_t,
        cas.e_l_boost_t,
        &format!("{label} EL_BoostT"),
    );
    assert_bits_eq(
        eng.e_j_boost_t,
        cas.e_j_boost_t,
        &format!("{label} EJ_BoostT"),
    );
}

fn load_golden_inputs() -> Vec<(String, EventInput, bool)> {
    let doc: serde_json::Value = serde_json::from_str(GOLDEN_JSON).unwrap();
    let mut out = Vec::new();
    for ev in doc["events"].as_array().unwrap() {
        let id = ev["id"].as_str().unwrap().to_string();
        let has_t1 = ev.get("ref_t1_lep").is_some_and(|v| v.is_object());
        let repr = ev["input_repr"].as_str().unwrap();
        let input = if repr == "cartesian" {
            let jets: Vec<FourVector> = ev["jets_xyze"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| {
                    let a = r.as_array().unwrap();
                    FourVector::new(
                        a[0].as_f64().unwrap(),
                        a[1].as_f64().unwrap(),
                        a[2].as_f64().unwrap(),
                        a[3].as_f64().unwrap(),
                    )
                })
                .collect();
            let leptons: Vec<FourVector> = ev["leptons_xyze"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| {
                    let a = r.as_array().unwrap();
                    FourVector::new(
                        a[0].as_f64().unwrap(),
                        a[1].as_f64().unwrap(),
                        a[2].as_f64().unwrap(),
                        a[3].as_f64().unwrap(),
                    )
                })
                .collect();
            let m = ev["met_xyz"].as_array().unwrap();
            let met = Vec3::new(
                m[0].as_f64().unwrap(),
                m[1].as_f64().unwrap(),
                m[2].as_f64().unwrap(),
            );
            EventInput::new(jets, leptons, met)
        } else {
            let jets: Vec<FourVector> = ev["jets"]
                .as_array()
                .unwrap()
                .iter()
                .map(|j| {
                    FourVector::from_pt_eta_phi_m(
                        j["pt"].as_f64().unwrap(),
                        j["eta"].as_f64().unwrap(),
                        j["phi"].as_f64().unwrap(),
                        j["m"].as_f64().unwrap(),
                    )
                })
                .collect();
            let leptons: Vec<FourVector> = ev["leptons"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| {
                    FourVector::from_pt_eta_phi_m(
                        l["pt"].as_f64().unwrap(),
                        l["eta"].as_f64().unwrap(),
                        l["phi"].as_f64().unwrap(),
                        l["m"].as_f64().unwrap(),
                    )
                })
                .collect();
            let met = Vec3::from_pt_phi(
                ev["met"]["pt"].as_f64().unwrap(),
                ev["met"]["phi"].as_f64().unwrap(),
            );
            EventInput::new(jets, leptons, met)
        };
        out.push((id, input, has_t1));
    }
    out
}

#[test]
fn engine_vs_isr_t0_all_31_golden_bit_exact() {
    let (tree, h) = LabTree::jets_leps_isr();
    let mut fast = jets_leps_isr::JetsLepsIsrSolver::new();
    let events = load_golden_inputs();
    assert_eq!(events.len(), 31);

    for (id, input, _) in &events {
        let mut ev = EventData::new();
        ev.set_combinatoric(h.comb_j, &input.jets)
            .set_combinatoric(h.comb_l, &input.leptons)
            .set_invisible_met(h.inv, input.met);

        let solved = tree.analyze(&ev).unwrap();
        let eng = extract_engine_t0(
            &solved,
            &h,
            input.met,
            input.jets.len(),
            input.leptons.len(),
        );
        let cas = fast.solve(input).unwrap();
        assert_t0_bit_exact(id, &eng, &cas);
    }
    eprintln!("[engine_vs_isr t=0] 31/31 golden events: 0 ULP bit-exact across 36 observables + all indices");
}

#[test]
fn engine_vs_isr_t0_synthetic_stress_suite() {
    let (tree, h) = LabTree::jets_leps_isr();
    let mut fast = jets_leps_isr::JetsLepsIsrSolver::new();

    // Empty-S case (1 jet, 0 leptons -> all jets in ISR, 0 visible objects in S):
    // Layer 1 `LabTree::jets_leps_isr()` stays faithful to raw RestFrames, while Layer 2
    // rejects empty `S` in `solve`/`solve_traced` and returns `Ok(false)` from `solve_ref_into_opt`.
    {
        let empty_s_input = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(240.0, 0.3, 0.5, 16.0)],
            vec![],
            Vec3::from_pt_phi(230.0, -2.6),
        );
        let mut ev = EventData::new();
        ev.set_combinatoric(h.comb_j, &empty_s_input.jets)
            .set_combinatoric(h.comb_l, &empty_s_input.leptons)
            .set_invisible_met(h.inv, empty_s_input.met);
        let solved = tree.analyze(&ev).unwrap();
        let eng = extract_engine_t0(&solved, &h, empty_s_input.met, 1, 0);
        assert!(eng.index_jet_s.is_empty());

        assert!(matches!(
            fast.solve(&empty_s_input),
            Err(hep_rjr::RjrError::InvalidInput { .. })
        ));
        assert!(matches!(
            solve_traced(&empty_s_input, TraceOptions::default()),
            Err(hep_rjr::RjrError::InvalidInput { .. })
        ));
        let mut out = jets_leps_isr::JetsLepsIsrOutput::default();
        assert!(!fast
            .solve_ref_into_opt(empty_s_input.as_ref(), &mut out)
            .unwrap());
    }

    let mut cases: Vec<(&str, EventInput, Option<SplitBranch>)> = vec![
        // Degenerate BranchA: 2 jets, 0 leptons with 1 jet in S -> one visible side empty.
        (
            "branch_a_2j_0l",
            EventInput::new(
                vec![
                    FourVector::from_pt_eta_phi_m(300.0, 0.1, 0.0, 20.0),
                    FourVector::from_pt_eta_phi_m(60.0, -0.4, 3.0, 8.0),
                ],
                vec![],
                Vec3::from_pt_phi(250.0, -3.1),
            ),
            Some(SplitBranch::BranchA),
        ),
        // Exact equal-mass tie: symmetric opposite-phi muons + identical jets.
        (
            "exact_tie_symmetric_muons",
            EventInput::new(
                vec![
                    FourVector::from_pt_eta_phi_m(150.0, 0.4, 0.5, 10.0),
                    FourVector::from_pt_eta_phi_m(150.0, 0.4, 0.5, 10.0),
                ],
                vec![
                    FourVector::from_pt_eta_phi_m(25.0, 0.2, -2.0, 0.105658),
                    FourVector::from_pt_eta_phi_m(25.0, -0.2, -2.5, 0.105658),
                ],
                Vec3::from_pt_phi(260.0, -2.6),
            ),
            Some(SplitBranch::BranchC),
        ),
        // Multi-object SelfAssembling: 8 jets + 4 leptons triggering 3/4/5-object subtrees.
        (
            "self_assembling_8j_4l",
            EventInput::new(
                vec![
                    FourVector::from_pt_eta_phi_m(310.0, 0.2, 0.1, 22.0),
                    FourVector::from_pt_eta_phi_m(95.0, -0.9, -2.7, 12.0),
                    FourVector::from_pt_eta_phi_m(72.0, -0.5, -2.4, 9.5),
                    FourVector::from_pt_eta_phi_m(58.0, -0.7, -2.9, 7.8),
                    FourVector::from_pt_eta_phi_m(44.0, -0.3, -2.2, 6.1),
                    FourVector::from_pt_eta_phi_m(36.0, 0.8, 2.5, 5.2),
                    FourVector::from_pt_eta_phi_m(29.0, 1.1, 2.2, 4.4),
                    FourVector::from_pt_eta_phi_m(23.0, 0.6, 2.8, 3.9),
                ],
                vec![
                    FourVector::from_pt_eta_phi_m(35.0, -0.6, -2.5, 0.105658),
                    FourVector::from_pt_eta_phi_m(24.0, 0.7, 2.4, 0.105658),
                    FourVector::from_pt_eta_phi_m(17.0, 0.9, 2.6, 0.000511),
                    FourVector::from_pt_eta_phi_m(11.0, 0.5, 2.1, 0.000511),
                ],
                Vec3::from_pt_phi(260.0, -3.0),
            ),
            Some(SplitBranch::BranchC),
        ),
    ];

    // Add a sweep over 1..=7 jets with 0..=3 leptons.
    for nj in 1..=7usize {
        let nl = nj % 4;
        let jets: Vec<FourVector> = (0..nj)
            .map(|i| {
                let pt = 220.0 / (1.0 + 0.55 * (i as f64));
                let eta = if i % 2 == 0 { 0.35 } else { -0.45 } * (1.0 + 0.2 * (i as f64));
                let phi = if i == 0 {
                    0.15
                } else if i % 2 == 1 {
                    -2.5 + 0.18 * (i as f64)
                } else {
                    2.6 - 0.15 * (i as f64)
                };
                FourVector::from_pt_eta_phi_m(pt, eta, phi, 0.12 * pt)
            })
            .collect();
        let leps: Vec<FourVector> = (0..nl)
            .map(|i| {
                FourVector::from_pt_eta_phi_m(
                    35.0 - 7.0 * (i as f64),
                    -0.3 + 0.4 * (i as f64),
                    2.3 - 0.5 * (i as f64),
                    if i % 2 == 0 { 0.105658 } else { 0.000511 },
                )
            })
            .collect();
        let met = Vec3::from_pt_phi(190.0 + 15.0 * (nj as f64), -2.85);
        cases.push(("sweep_nj_nl", EventInput::new(jets, leps, met), None));
    }

    let mut saw_branch_a = false;
    let mut saw_branch_c = false;

    for (idx, (name, input, expected_branch)) in cases.iter().enumerate() {
        let label = format!("{name}[{idx}]");
        let mut ev = EventData::new();
        ev.set_combinatoric(h.comb_j, &input.jets)
            .set_combinatoric(h.comb_l, &input.leptons)
            .set_invisible_met(h.inv, input.met);

        let solved = tree.analyze(&ev).unwrap();
        let eng = extract_engine_t0(
            &solved,
            &h,
            input.met,
            input.jets.len(),
            input.leptons.len(),
        );
        let cas = fast.solve(input).unwrap();
        assert_t0_bit_exact(&label, &eng, &cas);

        let tr = solve_traced(input, TraceOptions::default()).unwrap();
        let branch = tr.phase2_invisible_split.split_branch;
        if let Some(want_b) = expected_branch {
            assert_eq!(branch, *want_b, "{label} split branch");
        }
        match branch {
            SplitBranch::BranchA => saw_branch_a = true,
            SplitBranch::BranchB => {}
            SplitBranch::BranchC => saw_branch_c = true,
        }
    }

    // Explicit BranchB stress test: two collinear massless leptons forced onto opposite hemispheres
    // via CandidateOverride so Va, Vb both have E > 1e-6 while (Va + Vb) is lightlike (M_I = 0),
    // yielding |beta_inv| == 1 inside S -> BranchB. Verify 0-ULP agreement between Layer 1 & Layer 2.
    {
        let branch_b_input = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(200.0, 0.0, 0.0, 12.0)],
            vec![
                FourVector::from_pt_eta_phi_m(30.0, 0.5, 3.0, 0.0),
                FourVector::from_pt_eta_phi_m(15.0, 0.5, 3.0, 0.0),
            ],
            Vec3::from_pt_phi(180.0, -0.5),
        );
        let cand = CandidateOverride {
            isr_mask: 0,
            lep_mask: 1, // l0 -> Lb, l1 -> La
            sjet_mask: 0,
        };
        let cas_tr = solve_with_override(&branch_b_input, cand, TraceOptions::default()).unwrap();
        assert_eq!(
            cas_tr.phase2_invisible_split.split_branch,
            SplitBranch::BranchB
        );

        let mut ev = EventData::new();
        ev.set_combinatoric(h.comb_j, &branch_b_input.jets)
            .set_combinatoric(h.comb_l, &branch_b_input.leptons)
            .set_invisible_met(h.inv, branch_b_input.met);
        let (eng_solved, _) = tree
            .analyze_with_override(
                &ev,
                &[
                    JigsawOverride {
                        jigsaw: h.comb_split_isr,
                        code: 0,
                    },
                    JigsawOverride {
                        jigsaw: h.comb_split_l,
                        code: 1,
                    },
                    JigsawOverride {
                        jigsaw: h.comb_split_j,
                        code: 0,
                    },
                ],
                EngineTraceOptions::default(),
            )
            .unwrap();
        let eng = extract_engine_t0(&eng_solved, &h, branch_b_input.met, 1, 2);
        assert_t0_bit_exact("branch_b_override", &eng, &cas_tr.phase4_observables.output);
    }

    assert!(saw_branch_a && saw_branch_c);
    eprintln!(
        "[engine_vs_isr stress] {}/{} synthetic cases + BranchB override (BranchA+BranchB+BranchC, ties, SelfAssembling 8j+4l): 0 ULP bit-exact",
        cases.len(),
        cases.len()
    );
}

fn extract_engine_t1_and_compare_bit_exact(
    label: &str,
    solved: &SolvedTree,
    h: &LepsIsrHandles,
    met: Vec3,
    nl: usize,
    cas: &leps_isr::LepsIsrOutput,
) {
    let la_lab = solved.four_vector(h.la).unwrap();
    let lb_lab = solved.four_vector(h.lb).unwrap();
    let b_side_is_a = lb_lab.m() > la_lab.m();
    assert_eq!(b_side_is_a, cas.b_side_is_a, "{label} BSideIsA");

    let mut idx_a = Vec::new();
    let mut idx_b = Vec::new();
    for i in 0..nl {
        let f = solved.element_frame(h.comb_l, i).unwrap().unwrap();
        let raw_is_b = f == h.lb;
        if raw_is_b == b_side_is_a {
            idx_a.push(i);
        } else {
            idx_b.push(i);
        }
    }
    assert_eq!(idx_a, cas.index_lep_a, "{label} index_lep_a");
    assert_eq!(idx_b, cas.index_lep_b, "{label} index_lep_b");
    assert_eq!(idx_a.len(), cas.n_lep_a, "{label} Nlep_a_LEP");
    assert_eq!(idx_b.len(), cas.n_lep_b, "{label} Nlep_b_LEP");

    let cm_lab = solved.four_vector(h.cm).unwrap();
    let vp_s_cm = solved.four_vector_in(h.s, h.cm).unwrap();
    let v_p_isr = vp_s_cm.vect();
    let v_p_inv = (solved.four_vector_in(h.x1a, h.cm).unwrap()
        + solved.four_vector_in(h.x1b, h.cm).unwrap())
    .vect();

    assert_bits_eq(cm_lab.pt(), cas.pt_cm, &format!("{label} PTCM_LEP"));
    assert_bits_eq(cm_lab.pz, cas.pz_cm, &format!("{label} PzCM_LEP"));
    assert_bits_eq(
        solved
            .delta_phi_boost_visible(h.cm, Vec3::Z_AXIS, h.lab)
            .unwrap(),
        cas.dphi_cm_i,
        &format!("{label} dphiCMI_LEP"),
    );
    assert_bits_eq(
        solved
            .visible_four_vector(h.s)
            .unwrap()
            .vect()
            .delta_phi(met),
        cas.dphi_met_v,
        &format!("{label} dphiMET_V_LEP"),
    );
    assert_bits_eq(v_p_isr.perp(), cas.pt_isr, &format!("{label} PTISR_LEP"));
    assert_bits_eq(
        v_p_inv.dot(v_p_isr.unit()).abs() / v_p_isr.mag(),
        cas.r_isr,
        &format!("{label} RISR_LEP"),
    );
    assert_bits_eq(
        solved.four_vector(h.s).unwrap().m(),
        cas.m_s,
        &format!("{label} MS_LEP"),
    );

    let x2a_lab = solved.four_vector(h.x2a).unwrap();
    let x2b_lab = solved.four_vector(h.x2b).unwrap();
    let (mut m_pa, m_pb) = if b_side_is_a {
        (x2b_lab.m(), x2a_lab.m())
    } else {
        (x2a_lab.m(), x2b_lab.m())
    };
    let (mut m_va, m_vb) = if b_side_is_a {
        (lb_lab.m(), la_lab.m())
    } else {
        (la_lab.m(), lb_lab.m())
    };
    if nl == 2 {
        m_va = (la_lab + lb_lab).m();
        m_pa = (x2a_lab + x2b_lab).m();
    }
    assert_bits_eq(m_pa, cas.m_pa, &format!("{label} MPa_LEP"));
    assert_bits_eq(m_pb, cas.m_pb, &format!("{label} MPb_LEP"));
    assert_bits_eq(m_va, cas.m_va, &format!("{label} MVa_LEP"));
    assert_bits_eq(m_vb, cas.m_vb, &format!("{label} MVb_LEP"));
    assert_bits_eq(m_va / m_pa, cas.m_a_ratio, &format!("{label} MaRatio_LEP"));
    assert_bits_eq(m_vb / m_pb, cas.m_b_ratio, &format!("{label} MbRatio_LEP"));

    let la_s = solved.four_vector_in(h.la, h.s).unwrap();
    let lb_s = solved.four_vector_in(h.lb, h.s).unwrap();
    let ia_s = solved.four_vector_in(h.x1a, h.s).unwrap();
    let ib_s = solved.four_vector_in(h.x1b, h.s).unwrap();

    let ia_s0 = FourVector::from_pt_eta_phi_m(ia_s.pt(), ia_s.eta(), ia_s.phi(), 0.0);
    let ib_s0 = FourVector::from_pt_eta_phi_m(ib_s.pt(), ib_s.eta(), ib_s.phi(), 0.0);
    let la_s0 = FourVector::from_pt_eta_phi_m(la_s.pt(), la_s.eta(), la_s.phi(), 0.0);
    let lb_s0 = FourVector::from_pt_eta_phi_m(lb_s.pt(), lb_s.eta(), lb_s.phi(), 0.0);
    let m_s_s0 = (ia_s0 + ib_s0 + la_s0 + lb_s0).m();
    let m_la_mass = solved.mass(h.la).unwrap();
    let m_lb_mass = solved.mass(h.lb).unwrap();
    let m_qv = ((m_la_mass * m_la_mass + m_lb_mass * m_lb_mass) / 2.0).sqrt();
    let gamma_v = 2.0 * m_qv / m_s_s0;
    assert_bits_eq(m_qv, cas.m_qv, &format!("{label} MQV_LEP"));
    assert_bits_eq(gamma_v, cas.gamma_v, &format!("{label} gammaV_LEP"));

    let (mut vp_la, mut vp_lb, mut vp_ia, mut vp_ib) = if b_side_is_a {
        (lb_s, la_s, ib_s, ia_s)
    } else {
        (la_s, lb_s, ia_s, ib_s)
    };
    let da = v_p_isr.unit();
    let bv = da.scale((vp_la + vp_lb).boost_vector().dot(da));
    let bi = da.scale((vp_ia + vp_ib).boost_vector().dot(da));
    vp_la = remove_parallel_boost(vp_la, bv);
    vp_lb = remove_parallel_boost(vp_lb, bv);
    vp_ia = remove_parallel_boost(vp_ia, bi);
    vp_ib = remove_parallel_boost(vp_ib, bi);
    let px2 = (vp_la + vp_ia).p();
    let (ma, mb) = if b_side_is_a {
        ((vp_lb + vp_ib).m(), (vp_la + vp_ia).m())
    } else {
        ((vp_la + vp_ia).m(), (vp_lb + vp_ib).m())
    };
    let m_perp = (ma * ma + mb * mb).sqrt() / 2.0_f64.sqrt();
    let gamma_t = 2.0 * m_perp / ((ma * ma + px2 * px2).sqrt() + (mb * mb + px2 * px2).sqrt());
    assert_bits_eq(m_perp, cas.m_perp, &format!("{label} Mperp_LEP"));
    assert_bits_eq(gamma_t, cas.gamma_t, &format!("{label} gammaT_LEP"));

    let vp_la0 = FourVector::from_pt_eta_phi_m(vp_la.pt(), vp_la.eta(), vp_la.phi(), 0.0);
    let vp_lb0 = FourVector::from_pt_eta_phi_m(vp_lb.pt(), vp_lb.eta(), vp_lb.phi(), 0.0);
    let vp_ia0 = FourVector::from_pt_eta_phi_m(vp_ia.pt(), vp_ia.eta(), vp_ia.phi(), 0.0);
    let vp_ib0 = FourVector::from_pt_eta_phi_m(vp_ib.pt(), vp_ib.eta(), vp_ib.phi(), 0.0);
    let px20 = (vp_la0 + vp_ia0).p();
    let ma0 = (vp_la0 + vp_ia0).m();
    let mb0 = (vp_lb0 + vp_ib0).m();
    let m_perp0 = (ma0 * ma0 + mb0 * mb0).sqrt() / 2.0_f64.sqrt();
    let gamma_t0 =
        2.0 * m_perp0 / ((ma0 * ma0 + px20 * px20).sqrt() + (mb0 * mb0 + px20 * px20).sqrt());
    assert_bits_eq(m_perp0, cas.m_perp0, &format!("{label} Mperp0_LEP"));
    assert_bits_eq(gamma_t0, cas.gamma_t0, &format!("{label} gammaT0_LEP"));
}

#[test]
fn engine_vs_isr_t1_lep_all_19_golden() {
    let (tree, h) = LabTree::leps_isr();
    let mut fast = leps_isr::LepsIsrSolver::new();
    let events = load_golden_inputs();

    let mut tested = 0usize;
    for (id, input, has_t1) in &events {
        if !has_t1 {
            continue;
        }
        let mut tlv_isr = FourVector::ZERO;
        for &j in &input.jets {
            tlv_isr += FourVector::from_pt_eta_phi_m(j.pt(), j.eta(), j.phi(), clamp_nonneg(j.m()));
        }

        let mut ev = EventData::new();
        ev.set_visible(h.isr, tlv_isr)
            .set_combinatoric(h.comb_l, &input.leptons)
            .set_invisible_met(h.inv, input.met);

        let solved = tree.analyze(&ev).unwrap();
        let cas = fast.solve(input).unwrap();
        extract_engine_t1_and_compare_bit_exact(
            id,
            &solved,
            &h,
            input.met,
            input.leptons.len(),
            &cas,
        );
        tested += 1;
    }

    assert_eq!(tested, 19);
    eprintln!("[engine_vs_isr t=1 Leps_ISR] 19/19 golden events: 0 ULP bit-exact across all 19 LEP observables + indices");
}

#[test]
fn engine_vs_isr_t1_lep_random_300_bit_exact() {
    let (tree, h) = LabTree::leps_isr();
    let mut ws = tree.new_workspace();
    let mut fast = leps_isr::LepsIsrSolver::new();

    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut next_f64 = || (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);

    for ev_idx in 0..300usize {
        let nj = 1 + (ev_idx % 6);
        let nl = 2 + ((ev_idx / 6) % 5);

        let mut jets = Vec::with_capacity(nj);
        for _ in 0..nj {
            let pt = 25.0 + 380.0 * next_f64();
            let eta = 4.6 * next_f64() - 2.3;
            let phi = core::f64::consts::TAU * next_f64() - core::f64::consts::PI;
            let m = 2.0 + 28.0 * next_f64();
            jets.push(FourVector::from_pt_eta_phi_m(pt, eta, phi, m));
        }

        let mut leptons = Vec::with_capacity(nl);
        for l_idx in 0..nl {
            let pt = 8.0 + 110.0 * next_f64();
            let eta = 4.4 * next_f64() - 2.2;
            let phi = core::f64::consts::TAU * next_f64() - core::f64::consts::PI;
            let m = match (ev_idx + l_idx) % 3 {
                0 => 0.105_658_375_5,
                1 => 0.000_510_998_95,
                _ => 0.0,
            };
            leptons.push(FourVector::from_pt_eta_phi_m(pt, eta, phi, m));
        }

        let met_pt = 15.0 + 450.0 * next_f64();
        let met_phi = core::f64::consts::TAU * next_f64() - core::f64::consts::PI;
        let met = Vec3::from_pt_phi(met_pt, met_phi);

        let mut tlv_isr = FourVector::ZERO;
        for &j in &jets {
            tlv_isr += FourVector::from_pt_eta_phi_m(j.pt(), j.eta(), j.phi(), clamp_nonneg(j.m()));
        }

        let mut ev = EventData::new();
        ev.set_visible(h.isr, tlv_isr)
            .set_combinatoric(h.comb_l, &leptons)
            .set_invisible_met(h.inv, met);

        let solved = tree.analyze_with(&mut ws, &ev).unwrap();
        let input = EventInput::new(jets, leptons, met);
        let cas = fast.solve(&input).unwrap();
        extract_engine_t1_and_compare_bit_exact(
            &format!("rand_t1[{ev_idx}:nj={nj},nl={nl}]"),
            &solved,
            &h,
            met,
            nl,
            &cas,
        );
    }

    eprintln!("[engine_vs_isr t=1 Leps_ISR stress] 300/300 random events (1-6 jets, 2-6 leptons): 0 ULP bit-exact across all 19 observables + indices");
}

#[test]
fn engine_vs_isr_override_parity() {
    let (tree, h) = LabTree::jets_leps_isr();
    let events = load_golden_inputs();

    let mut checked = 0usize;
    for (id, input, _) in &events {
        if input.jets.len() < 2 || input.jets.len() > 6 {
            continue;
        }
        let natural = solve_traced(input, TraceOptions::default()).unwrap();
        let runner_up = &natural.phase1_search.candidates[1];

        // Override outer ISR mask + inner lep/sjet masks to non-winning valid choices.
        let n_s = runner_up.isr_mask.count_ones() as usize;
        let alt_lep = runner_up.best_lep_mask ^ 1;
        let alt_sjet = if n_s > 0 {
            runner_up.best_sjet_mask ^ 1
        } else {
            0
        };
        let cand = CandidateOverride {
            isr_mask: runner_up.isr_mask,
            lep_mask: alt_lep,
            sjet_mask: alt_sjet,
        };

        let cas_tr = solve_with_override(input, cand, TraceOptions::default()).unwrap();

        let mut ev = EventData::new();
        ev.set_combinatoric(h.comb_j, &input.jets)
            .set_combinatoric(h.comb_l, &input.leptons)
            .set_invisible_met(h.inv, input.met);
        let overrides = [
            JigsawOverride {
                jigsaw: h.comb_split_isr,
                code: cand.isr_mask as usize,
            },
            JigsawOverride {
                jigsaw: h.comb_split_l,
                code: cand.lep_mask as usize,
            },
            JigsawOverride {
                jigsaw: h.comb_split_j,
                code: cand.sjet_mask as usize,
            },
        ];
        let (eng_solved, _) = tree
            .analyze_with_override(&ev, &overrides, EngineTraceOptions::default())
            .unwrap();
        let eng = extract_engine_t0(
            &eng_solved,
            &h,
            input.met,
            input.jets.len(),
            input.leptons.len(),
        );
        assert_t0_bit_exact(
            &format!("{id}:override"),
            &eng,
            &cas_tr.phase4_observables.output,
        );
        checked += 1;
    }

    assert!(checked >= 10);
    eprintln!("[engine_vs_isr override] {checked}/{checked} non-winning (ISR, L, J) overrides: 0 ULP bit-exact");
}
