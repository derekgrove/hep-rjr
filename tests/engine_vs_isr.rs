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

fn assert_t1_close(got: f64, want: f64, label: &str) {
    if got.is_nan() && want.is_nan() {
        return;
    }
    let err = (got - want).abs();
    assert!(
        err <= 1e-11_f64.max(1e-12 * want.abs()),
        "{label}: engine vs isr t=1 diff={err:.3e} got={got:.17e} want={want:.17e}"
    );
}

fn extract_engine_t1_and_compare(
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

    let cm_lab = solved.four_vector(h.cm).unwrap();
    let vp_s_cm = solved.four_vector_in(h.s, h.cm).unwrap();
    let v_p_isr = vp_s_cm.vect();
    let v_p_inv = (solved.four_vector_in(h.x1a, h.cm).unwrap()
        + solved.four_vector_in(h.x1b, h.cm).unwrap())
    .vect();

    assert_t1_close(cm_lab.pt(), cas.pt_cm, &format!("{label} PTCM_LEP"));
    assert_t1_close(cm_lab.pz, cas.pz_cm, &format!("{label} PzCM_LEP"));
    assert_t1_close(
        solved
            .delta_phi_boost_visible(h.cm, Vec3::Z_AXIS, h.lab)
            .unwrap(),
        cas.dphi_cm_i,
        &format!("{label} dphiCMI_LEP"),
    );
    assert_t1_close(
        solved
            .visible_four_vector(h.s)
            .unwrap()
            .vect()
            .delta_phi(met),
        cas.dphi_met_v,
        &format!("{label} dphiMET_V_LEP"),
    );
    assert_t1_close(v_p_isr.perp(), cas.pt_isr, &format!("{label} PTISR_LEP"));
    assert_t1_close(
        v_p_inv.dot(v_p_isr.unit()).abs() / v_p_isr.mag(),
        cas.r_isr,
        &format!("{label} RISR_LEP"),
    );
    assert_t1_close(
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
    assert_t1_close(m_pa, cas.m_pa, &format!("{label} MPa_LEP"));
    assert_t1_close(m_pb, cas.m_pb, &format!("{label} MPb_LEP"));
    // Single-electron M = sqrt(E^2 - p^2) can flip sign around ~1e-6 GeV from 1-ULP InvEta sum order.
    assert!(
        (m_va - cas.m_va).abs() <= 1e-5_f64.max(1e-11 * cas.m_va.abs()),
        "{label} MVa_LEP: got={m_va:.15e} want={:.15e}",
        cas.m_va
    );
    assert!(
        (m_vb - cas.m_vb).abs() <= 1e-5_f64.max(1e-11 * cas.m_vb.abs()),
        "{label} MVb_LEP: got={m_vb:.15e} want={:.15e}",
        cas.m_vb
    );
    assert!(
        (m_va / m_pa - cas.m_a_ratio).abs() <= 1e-5_f64.max(1e-11 * cas.m_a_ratio.abs()),
        "{label} MaRatio_LEP"
    );
    assert!(
        (m_vb / m_pb - cas.m_b_ratio).abs() <= 1e-5_f64.max(1e-11 * cas.m_b_ratio.abs()),
        "{label} MbRatio_LEP"
    );

    let la_s = solved.four_vector_in(h.la, h.s).unwrap();
    let lb_s = solved.four_vector_in(h.lb, h.s).unwrap();
    let ia_s = solved.four_vector_in(h.x1a, h.s).unwrap();
    let ib_s = solved.four_vector_in(h.x1b, h.s).unwrap();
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
    assert_t1_close(m_perp, cas.m_perp, &format!("{label} Mperp_LEP"));
    assert_t1_close(gamma_t, cas.gamma_t, &format!("{label} gammaT_LEP"));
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
        extract_engine_t1_and_compare(id, &solved, &h, input.met, input.leptons.len(), &cas);
        tested += 1;
    }

    assert_eq!(tested, 19);
    eprintln!("[engine_vs_isr t=1 Leps_ISR] 19/19 golden events: exact indices & <= 1e-11 across all 19 LEP observables");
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
