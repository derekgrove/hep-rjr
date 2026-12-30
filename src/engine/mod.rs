//! General composable RJR / `RestFrames` decay-tree, group, and jigsaw graph engine.
//!
//! This module implements Layer 1 of `hep-rjr`: a full pure-Rust reconstruction
//! engine supporting arbitrary decay topologies (`Lab`, `Decay`, `Visible`,
//! `Invisible`, `SelfAssembling`), combinatoric and invisible frame groups,
//! automatic unknown resolution, dependency-state collapse, cycle-breaking
//! jigsaw scheduling, exact `RestFrames` numerical clamping/boost transport,
//! phase-by-phase tracing, and combinatoric candidate overrides.

mod builder;
pub(crate) mod errors;
mod execute;
pub mod frame;
pub mod group;
pub(crate) mod isr_trees;
pub mod jigsaw;
pub(crate) mod query;
mod reconstruct;
mod schedule;
pub mod solve;
mod spec;
pub mod state;
mod viz;
#[cfg(feature = "serde")]
mod wire;

pub use frame::{FrameId, FrameInfo, FrameKind, JigsawInfo, LabTree, SolvedFrame, TreeBuilder};
pub use group::{CombinatoricGroup, ElementConstraint, Group, GroupId, GroupKind, InvisibleGroup};
#[cfg(feature = "serde")]
pub use jigsaw::RuleRegistry;
pub use jigsaw::{
    CombinatoricCandidateTrace, CombinatoricJigsawTrace, CombinatoricMetric,
    CombinatoricMetricHandle, CombinatoricObject, CombinatoricRule, CombinatoricRuleContext,
    CombinatoricRuleHandle, CombinatoricSearchMode, CombinatoricSolveContext, InvisibleJigsawTrace,
    InvisibleRule, InvisibleRuleContext, InvisibleRuleHandle, InvisibleSplitBranch, JigsawId,
    JigsawKind, JigsawOverride, DEFAULT_MAX_COMBINATORIC_TRIALS, MAX_JIGSAW_SLOTS,
};
pub use solve::{
    EngineTrace, EngineTraceOptions, EngineWorkspace, EventData, FrameTraceNode,
    JetsLepsIsrHandles, LepsIsrHandles, SolvedTree,
};
pub use spec::*;
pub use state::{Charge, StateId, StateKind};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::state::StateStore;
    use crate::error::RjrError;
    use crate::kernels::svd_3x3;
    use crate::lorentz::{FourVector, Vec3};

    #[test]
    fn state_clamping_and_combinatoric_boost_semantics() {
        let mut store = StateStore::new();
        let e0 = store.allocate("e0", StateKind::Visible);
        let e1 = store.allocate("e1", StateKind::Visible);
        let comb = store.allocate("comb", StateKind::Combinatoric);

        // Spacelike input clamps to m = 0.
        store.set_four_vector(e0, FourVector::new(30.0, 0.0, 0.0, 10.0));
        assert_eq!(store.four_vector(e0).m(), 0.0);
        assert!((store.four_vector(e0).e - 30.0).abs() < 1e-12);

        let v1 = FourVector::from_pt_eta_phi_m(50.0, 0.5, 1.2, 5.0);
        store.set_four_vector(e1, v1);

        store.get_mut(comb).add_elements(&[e0, e1]);
        let sum_before = store.four_vector(comb);
        assert_eq!(sum_before, store.four_vector(e0) + store.four_vector(e1));

        // Boosting combinatoric state boosts elements in order and reads sum them.
        let beta = Vec3::new(0.2, -0.1, 0.3);
        store.boost(comb, beta);
        let expected0 = FourVector::new(30.0, 0.0, 0.0, 30.0)
            .boost(beta)
            .state_clamped();
        let expected1 = v1.state_clamped().boost(beta).state_clamped();
        assert_eq!(store.four_vector(e0), expected0);
        assert_eq!(store.four_vector(e1), expected1);
        assert_eq!(store.four_vector(comb), expected0 + expected1);

        // Superluminal boost is a no-op.
        let snapshot = store.four_vector(comb);
        store.boost(comb, Vec3::new(0.8, 0.8, 0.0));
        assert_eq!(store.four_vector(comb), snapshot);
    }

    #[test]
    fn jets_leps_isr_scheduling_and_state_collapse() {
        let (tree, h) = LabTree::jets_leps_isr();

        // Top-level execution order must be [CombSplitSq_ISR, InvSplit].
        assert_eq!(tree.execution_order(), &[h.comb_split_isr, h.inv_split]);

        // CombSplitSq_ISR nests [CombSplit_L], CombSplit_L nests [CombSplitSq_J],
        // and CombSplitSq_J nests [InvM, InvEta] (exact C++ RestFrames ISR ⊃ L ⊃ J ⊃ {InvM, InvEta}).
        assert_eq!(
            tree.jigsaw_specs()[h.comb_split_isr.0].execute_jigsaws,
            vec![h.comb_split_l]
        );
        assert_eq!(
            tree.jigsaw_specs()[h.comb_split_l.0].execute_jigsaws,
            vec![h.comb_split_j]
        );
        assert_eq!(
            tree.jigsaw_specs()[h.comb_split_j.0].execute_jigsaws,
            vec![h.inv_m, h.inv_eta]
        );

        // CombSplitSq_ISR object slot 1 (S) must collapse to exactly 3 states:
        // [S-jets (CombSplitSq_ISR_1), all-leps (COMB_L_parent), unsplit inv (InvEta_0)].
        let dep1 = &tree.jigsaw_specs()[h.comb_split_isr.0].dep_states[1];
        assert_eq!(dep1.len(), 3);
        assert_eq!(tree.template_states.get(dep1[0]).name, "CombSplitSq_ISR_1");
        assert_eq!(tree.template_states.get(dep1[1]).name, "COMB_L_parent");
        assert_eq!(tree.template_states.get(dep1[2]).name, "InvEta_0");

        // InvEta visible slot 0 must collapse to [CombSplitSq_ISR_1, COMB_L_parent].
        let eta_dep = &tree.jigsaw_specs()[h.inv_eta.0].dep_states[0];
        assert_eq!(eta_dep.len(), 2);
        assert_eq!(
            tree.template_states.get(eta_dep[0]).name,
            "CombSplitSq_ISR_1"
        );
        assert_eq!(tree.template_states.get(eta_dep[1]).name, "COMB_L_parent");
    }

    #[test]
    fn jets_leps_isr_smoke_trace_override_and_lca_queries() {
        let (tree, h) = LabTree::jets_leps_isr();

        let jets = [
            FourVector::from_pt_eta_phi_m(220.0, 0.3, 0.1, 12.0),
            FourVector::from_pt_eta_phi_m(65.0, -0.8, 2.8, 8.0),
            FourVector::from_pt_eta_phi_m(45.0, 0.9, -2.5, 6.0),
        ];
        let leps = [
            FourVector::from_pt_eta_phi_m(32.0, -0.4, 2.9, 0.10566),
            FourVector::from_pt_eta_phi_m(24.0, 0.7, -2.3, 0.10566),
        ];
        let met = Vec3::new(-160.0, -40.0, 0.0);

        let mut ev = EventData::new();
        ev.set_combinatoric(h.comb_j, &jets)
            .set_combinatoric(h.comb_l, &leps)
            .set_invisible_met(h.inv, met);

        let (solved, trace) = tree
            .analyze_traced(&ev, EngineTraceOptions::default())
            .expect("solve JetsLeps_ISR");

        // 3 jets with min 1 in ISR -> 2^3 - 1 = 7 valid ISR candidates.
        let isr_trace = trace
            .combinatoric_jigsaws
            .iter()
            .find(|t| t.jigsaw == h.comb_split_isr)
            .expect("CombSplitSq_ISR trace");
        assert_eq!(isr_trace.candidates.len(), 7);
        assert!(!isr_trace.overridden);

        // Rest-frame check: S in S has zero spatial momentum!
        let s_in_s = solved.four_vector_in(h.s, h.s).expect("S in S");
        assert!(
            s_in_s.p() < 1e-10,
            "expected |p(S in S)| ~ 0, got {}",
            s_in_s.p()
        );
        assert!((s_in_s.e - solved.mass(h.s).expect("m_S")).abs() < 1e-10);

        // CM conservation: S + ISR in CM has ~0 spatial momentum.
        let s_in_cm = solved.four_vector_in(h.s, h.cm).expect("S in CM");
        let isr_in_cm = solved.four_vector_in(h.isr, h.cm).expect("ISR in CM");
        assert!((s_in_cm.vect() + isr_in_cm.vect()).mag() < 1e-9);

        // Arbitrary sibling LCA query: X2a in X2b matches boosting X2a(S) by -beta(X2b in S).
        let x2a_in_x2b = solved.four_vector_in(h.x2a, h.x2b).expect("X2a in X2b");
        let x2a_in_s = solved.four_vector_in(h.x2a, h.s).expect("X2a in S");
        let (beta_x2b, gamma_x2b) = solved.edge_boost(h.x2b).expect("edge boost X2b");
        assert!(gamma_x2b >= 1.0);
        let manual = x2a_in_s.boost(-beta_x2b);
        assert!((x2a_in_x2b.e - manual.e).abs() < 1e-11);
        assert!((x2a_in_x2b.vect() - manual.vect()).mag() < 1e-11);

        // Transverse four-vector, cos_decay_angle, delta_phi_decay_angle, delta_phi_boost_visible.
        let x2a_perp = solved
            .transverse_four_vector(h.x2a, h.s, h.lab, Vec3::Z_AXIS)
            .expect("x2a_perp");
        assert!(x2a_perp.pz.abs() < 1e-12);
        let cos_s = solved.cos_decay_angle(h.s, None).expect("cos_s");
        assert!((-1.0 - 1e-12..=1.0 + 1e-12).contains(&cos_s));
        let dphi_decay = solved
            .delta_phi_decay_angle(h.s, Vec3::Z_AXIS, h.lab)
            .expect("dphi_decay");
        assert!((0.0..=core::f64::consts::PI + 1e-12).contains(&dphi_decay));
        let dphi_bv = solved
            .delta_phi_boost_visible(h.cm, Vec3::Z_AXIS, h.lab)
            .expect("dphi_bv");
        assert!((0.0..=core::f64::consts::PI + 1e-12).contains(&dphi_bv));

        // Override CombSplitSq_ISR to an alternative non-winning valid code and verify downstream changes.
        let alt_code = isr_trace
            .candidates
            .iter()
            .find(|c| !c.is_winner)
            .expect("at least one non-winner")
            .code;
        let (ov_solved, ov_trace) = tree
            .analyze_with_override(
                &ev,
                &[JigsawOverride {
                    jigsaw: h.comb_split_isr,
                    code: alt_code,
                }],
                EngineTraceOptions::default(),
            )
            .expect("override solve");
        let ov_isr = ov_trace
            .combinatoric_jigsaws
            .iter()
            .find(|t| t.jigsaw == h.comb_split_isr)
            .expect("override trace");
        assert!(ov_isr.overridden);
        assert_eq!(ov_isr.winner_code, alt_code);
        assert_ne!(
            solved.four_vector(h.isr).expect("isr"),
            ov_solved.four_vector(h.isr).expect("ov_isr")
        );

        // Code 7 puts all 3 jets on side 1 (S) -> 0 jets in ISR -> violates min 1!
        let err = tree
            .analyze_with_override(
                &ev,
                &[JigsawOverride {
                    jigsaw: h.comb_split_isr,
                    code: 7,
                }],
                EngineTraceOptions::default(),
            )
            .expect_err("code 7 violates min 1 jet in ISR");
        assert!(matches!(err, RjrError::InvalidOverride { .. }));
    }

    #[test]
    fn leps_isr_smoke_test() {
        let (tree, h) = LabTree::leps_isr();
        assert_eq!(
            tree.execution_order(),
            &[h.comb_split_l, h.inv_m, h.inv_eta, h.inv_split]
        );

        let isr_p = FourVector::from_pt_eta_phi_m(180.0, -0.2, 0.4, 25.0);
        let leps = [
            FourVector::from_pt_eta_phi_m(40.0, 0.5, -2.5, 0.10566),
            FourVector::from_pt_eta_phi_m(25.0, -0.3, 2.9, 0.10566),
            FourVector::from_pt_eta_phi_m(18.0, 0.1, -2.9, 0.000511),
        ];
        let met = Vec3::new(-140.0, -60.0, 0.0);

        let mut ev = EventData::new();
        ev.set_visible(h.isr, isr_p)
            .set_combinatoric(h.comb_l, &leps)
            .set_invisible_met(h.inv, met);

        let solved = tree.analyze(&ev).expect("solve Leps_ISR");
        assert!((solved.four_vector(h.isr).expect("isr").pt() - 180.0).abs() < 1e-9);
        assert!(solved.mass(h.s).expect("m_S") > 0.0);
        let x1a = solved.four_vector(h.x1a).expect("X1a");
        let x1b = solved.four_vector(h.x1b).expect("X1b");
        assert!(((x1a + x1b).px - met.x).abs() < 1e-9);
        assert!(((x1a + x1b).py - met.y).abs() < 1e-9);
    }

    #[test]
    fn min_masses_sq_inv_branches_and_three_body_svd() {
        // 1. Test 3x3 SVD reconstruction accuracy directly.
        let h_mat = [[1.5, -2.3, 0.7], [0.4, 3.1, -1.2], [-0.9, 0.2, 2.4]];
        let (u, s, v) = svd_3x3(h_mat);
        for i in 0..3 {
            for j in 0..3 {
                let mut recon = 0.0;
                let mut utu = 0.0;
                let mut vtv = 0.0;
                for k in 0..3 {
                    recon += u[i][k] * s[k] * v[j][k];
                    utu += u[k][i] * u[k][j];
                    vtv += v[k][i] * v[k][j];
                }
                assert!((recon - h_mat[i][j]).abs() < 1e-12);
                let delta = if i == j { 1.0 } else { 0.0 };
                assert!((utu - delta).abs() < 1e-12);
                assert!((vtv - delta).abs() < 1e-12);
            }
        }

        // 2. Build a 3-body decay tree with MinMassesSqInvJigsaw(3): S -> (V0,I0) + (V1,I1) + (V2,I2).
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let s = b.add_decay_frame("S", lab).unwrap();
        let d0 = b.add_decay_frame("D0", s).unwrap();
        let d1 = b.add_decay_frame("D1", s).unwrap();
        let d2 = b.add_decay_frame("D2", s).unwrap();
        let v0 = b.add_visible_frame("V0", d0).unwrap();
        let v1 = b.add_visible_frame("V1", d1).unwrap();
        let v2 = b.add_visible_frame("V2", d2).unwrap();
        let i0 = b.add_invisible_frame("I0", d0).unwrap();
        let i1 = b.add_invisible_frame("I1", d1).unwrap();
        let i2 = b.add_invisible_frame("I2", d2).unwrap();
        b.set_invisible_min_mass(i0, 10.0).unwrap();
        b.set_invisible_min_mass(i1, 15.0).unwrap();
        b.set_invisible_min_mass(i2, 20.0).unwrap();

        let inv = b.add_invisible_group("INV");
        b.add_frame_to_group(inv, i0).unwrap();
        b.add_frame_to_group(inv, i1).unwrap();
        b.add_frame_to_group(inv, i2).unwrap();

        let _inv_m = b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
        let inv_eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
        b.add_inv_visible_frame(inv_eta, s, 0).unwrap();
        let inv_split = b.add_min_masses_sq_inv_jigsaw("InvSplit3", inv, 3).unwrap();
        b.add_inv_visible_frame(inv_split, v0, 0).unwrap();
        b.add_inv_visible_frame(inv_split, v1, 1).unwrap();
        b.add_inv_visible_frame(inv_split, v2, 2).unwrap();
        b.add_inv_invisible_frame(inv_split, i0, 0).unwrap();
        b.add_inv_invisible_frame(inv_split, i1, 1).unwrap();
        b.add_inv_invisible_frame(inv_split, i2, 2).unwrap();

        let tree = b.build().expect("3-body tree");

        // 3D non-coplanar event (exercises 3D SVD + Newton-Raphson GetPScale).
        let mut ev = EventData::new();
        ev.set_visible(v0, FourVector::from_pt_eta_phi_m(80.0, 0.8, 0.2, 5.0))
            .set_visible(v1, FourVector::from_pt_eta_phi_m(70.0, -0.6, 2.3, 4.0))
            .set_visible(v2, FourVector::from_pt_eta_phi_m(60.0, 0.3, -1.9, 6.0))
            .set_invisible_met(inv, Vec3::new(-45.0, 35.0, 0.0));

        let (solved, trace) = tree
            .analyze_traced(&ev, EngineTraceOptions::default())
            .expect("solve 3-body");

        let split_tr = trace
            .invisible_jigsaws
            .iter()
            .find(|t| t.jigsaw == inv_split)
            .expect("InvSplit3 trace");
        assert_eq!(split_tr.branch, InvisibleSplitBranch::MinMassesSqMultiBody);

        let pi0 = solved.four_vector(i0).unwrap();
        let pi1 = solved.four_vector(i1).unwrap();
        let pi2 = solved.four_vector(i2).unwrap();
        let sum_i = pi0 + pi1 + pi2;

        // Child masses match configured minimum masses; total invisible 4-vector is conserved!
        assert!((pi0.m() - 10.0).abs() < 1e-8);
        assert!((pi1.m() - 15.0).abs() < 1e-8);
        assert!((pi2.m() - 20.0).abs() < 1e-8);
        assert!((sum_i.px - (-45.0)).abs() < 1e-8);
        assert!((sum_i.py - 35.0).abs() < 1e-8);
        assert!((sum_i.m() - split_tr.parent_p.m()).abs() < 1e-7);

        // 2D coplanar event (pz = 0 for all visible + MET) exercises 2D rotation branch.
        let mut ev_2d = EventData::new();
        ev_2d
            .set_visible(v0, FourVector::new(70.0, 10.0, 0.0, 75.0))
            .set_visible(v1, FourVector::new(-40.0, 50.0, 0.0, 68.0))
            .set_visible(v2, FourVector::new(-20.0, -65.0, 0.0, 72.0))
            .set_invisible_met(inv, Vec3::new(30.0, -20.0, 0.0));
        let solved_2d = tree.analyze(&ev_2d).expect("solve 2D 3-body");
        let s2 = solved_2d.four_vector(i0).unwrap()
            + solved_2d.four_vector(i1).unwrap()
            + solved_2d.four_vector(i2).unwrap();
        assert!((s2.px - 30.0).abs() < 1e-8);
        assert!((s2.py - (-20.0)).abs() < 1e-8);

        // Branch A degenerate test: one empty visible slot (V2 = ZERO).
        let mut ev_deg = EventData::new();
        ev_deg
            .set_visible(v0, FourVector::from_pt_eta_phi_m(60.0, 0.2, 0.5, 5.0))
            .set_visible(v1, FourVector::from_pt_eta_phi_m(50.0, -0.3, -1.2, 5.0))
            .set_visible(v2, FourVector::ZERO)
            .set_invisible_met(inv, Vec3::new(-40.0, 20.0, 0.0));
        let (_s_deg, tr_deg) = tree
            .analyze_traced(&ev_deg, EngineTraceOptions::default())
            .expect("solve Branch A");
        let deg_split = tr_deg
            .invisible_jigsaws
            .iter()
            .find(|t| t.jigsaw == inv_split)
            .unwrap();
        assert_eq!(
            deg_split.branch,
            InvisibleSplitBranch::MinMassesSqDegenerateCmOrEmpty
        );
    }

    #[test]
    fn contra_boost_and_combined_cb_inv_jigsaws() {
        // 1. Single ContraBoostInvJigsaw (massive visible + massive invisible).
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let x = b.add_decay_frame("X", lab).unwrap();
        let xa = b.add_decay_frame("Xa", x).unwrap();
        let xb = b.add_decay_frame("Xb", x).unwrap();
        let va = b.add_visible_frame("Va", xa).unwrap();
        let vb = b.add_visible_frame("Vb", xb).unwrap();
        let ia = b.add_invisible_frame("Ia", xa).unwrap();
        let ib = b.add_invisible_frame("Ib", xb).unwrap();
        b.set_invisible_min_mass(ia, 10.0).unwrap();
        b.set_invisible_min_mass(ib, 10.0).unwrap();

        let inv = b.add_invisible_group("INV");
        b.add_frame_to_group(inv, ia).unwrap();
        b.add_frame_to_group(inv, ib).unwrap();

        let inv_m = b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
        let inv_eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
        b.add_inv_visible_frame(inv_eta, x, 0).unwrap();
        let cb = b.add_contra_boost_inv_jigsaw("CB", inv).unwrap();
        b.add_inv_visible_frame(cb, va, 0).unwrap();
        b.add_inv_visible_frame(cb, vb, 1).unwrap();
        b.add_inv_invisible_frame(cb, ia, 0).unwrap();
        b.add_inv_invisible_frame(cb, ib, 1).unwrap();

        let tree = b.build().expect("ContraBoost tree");
        assert_eq!(tree.execution_order(), &[inv_m, inv_eta, cb]);

        let mut ev = EventData::new();
        ev.set_visible(va, FourVector::from_pt_eta_phi_m(90.0, 0.4, 0.3, 25.0))
            .set_visible(vb, FourVector::from_pt_eta_phi_m(85.0, -0.5, -2.4, 30.0))
            .set_invisible_met(inv, Vec3::new(-50.0, 40.0, 0.0));

        let (solved, trace) = tree
            .analyze_traced(&ev, EngineTraceOptions::default())
            .expect("solve ContraBoost");

        let cb_tr = trace
            .invisible_jigsaws
            .iter()
            .find(|t| t.jigsaw == cb)
            .unwrap();
        assert_eq!(cb_tr.branch, InvisibleSplitBranch::ContraBoost);

        let pia = solved.four_vector(ia).unwrap();
        let pib = solved.four_vector(ib).unwrap();
        assert!(((pia + pib).px - (-50.0)).abs() < 1e-8);
        assert!(((pia + pib).py - 40.0).abs() < 1e-8);
        assert!(pia.m() >= 10.0 - 1e-8);
        assert!(pib.m() >= 10.0 - 1e-8);
        // ContraBoost equalizes parent masses M(Xa) == M(Xb) in the symmetric case!
        let m_xa = solved.mass(xa).unwrap();
        let m_xb = solved.mass(xb).unwrap();
        assert!(
            (m_xa - m_xb).abs() < 1e-7,
            "ContraBoost should equalize parent masses: m_xa={m_xa}, m_xb={m_xb}"
        );

        // 2. CombinedCBInvJigsaw with n_cb = 2 (4 visible + 4 invisible frames).
        let mut b2 = TreeBuilder::new("LAB");
        let lab2 = b2.lab_frame();
        let root = b2.add_decay_frame("ROOT", lab2).unwrap();
        let mut vis_f = Vec::new();
        let mut inv_f = Vec::new();
        for k in 0..4 {
            let d = b2.add_decay_frame(format!("D{k}"), root).unwrap();
            vis_f.push(b2.add_visible_frame(format!("V{k}"), d).unwrap());
            inv_f.push(b2.add_invisible_frame(format!("I{k}"), d).unwrap());
        }
        let inv2 = b2.add_invisible_group("INV2");
        for &f in &inv_f {
            b2.add_frame_to_group(inv2, f).unwrap();
        }
        b2.add_set_mass_inv_jigsaw("InvM2", inv2).unwrap();
        let eta2 = b2.add_set_rapidity_inv_jigsaw("InvEta2", inv2).unwrap();
        b2.add_inv_visible_frame(eta2, root, 0).unwrap();
        let ccb = b2.add_combined_cb_inv_jigsaw("CCB", inv2, 2).unwrap();
        for k in 0..4 {
            b2.add_inv_visible_frame(ccb, vis_f[k], k).unwrap();
            b2.add_inv_invisible_frame(ccb, inv_f[k], k).unwrap();
        }
        let tree2 = b2.build().expect("CombinedCB tree");

        let mut ev2 = EventData::new();
        ev2.set_visible(
            vis_f[0],
            FourVector::from_pt_eta_phi_m(70.0, 0.5, 0.2, 15.0),
        )
        .set_visible(
            vis_f[1],
            FourVector::from_pt_eta_phi_m(65.0, -0.3, 1.8, 12.0),
        )
        .set_visible(
            vis_f[2],
            FourVector::from_pt_eta_phi_m(55.0, 0.7, -1.4, 18.0),
        )
        .set_visible(
            vis_f[3],
            FourVector::from_pt_eta_phi_m(60.0, -0.6, -2.8, 14.0),
        )
        .set_invisible_met(inv2, Vec3::new(-40.0, -25.0, 0.0));

        let (solved2, trace2) = tree2
            .analyze_traced(&ev2, EngineTraceOptions::default())
            .expect("solve CombinedCB");
        let ccb_tr = trace2
            .invisible_jigsaws
            .iter()
            .find(|t| t.jigsaw == ccb)
            .unwrap();
        assert_eq!(ccb_tr.branch, InvisibleSplitBranch::CombinedContraBoost);

        let sum_inv = inv_f.iter().fold(FourVector::ZERO, |acc, &f| {
            acc + solved2.four_vector(f).unwrap()
        });
        assert!((sum_inv.px - (-40.0)).abs() < 1e-8);
        assert!((sum_inv.py - (-25.0)).abs() < 1e-8);
    }

    #[test]
    fn min_masses_comb_n3_and_fallback_and_self_assembling() {
        // 1. O(N^3) hemisphere mode + SelfAssembling 4-jet clustering.
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let cm = b.add_decay_frame("CM", lab).unwrap();
        let sa = b.add_self_assembling_frame("Sa", cm).unwrap();
        let sb = b.add_self_assembling_frame("Sb", cm).unwrap();
        let ja = b.add_visible_frame("Ja", sa).unwrap();
        let jb = b.add_visible_frame("Jb", sb).unwrap();

        let comb = b.add_combinatoric_group("JETS");
        b.add_frame_to_group(comb, ja).unwrap();
        b.set_min_elements(comb, ja, 1, false).unwrap();
        b.add_frame_to_group(comb, jb).unwrap();
        b.set_min_elements(comb, jb, 1, false).unwrap();

        let mmc = b.add_min_masses_comb_jigsaw("Hemi", comb).unwrap();
        b.add_min_masses_comb_frame(mmc, sa, 0).unwrap();
        b.add_min_masses_comb_frame(mmc, sb, 1).unwrap();

        let tree = b.build().expect("MinMassesComb N^3 tree");

        // 4 jets: 3 clustered on +x side, 1 recoiling on -x side -> 3-object SelfAssembling!
        let jets = [
            FourVector::from_pt_eta_phi_m(90.0, 0.2, 0.1, 10.0),
            FourVector::from_pt_eta_phi_m(75.0, -0.3, 0.35, 8.0),
            FourVector::from_pt_eta_phi_m(60.0, 0.5, -0.25, 7.0),
            FourVector::from_pt_eta_phi_m(210.0, -0.1, core::f64::consts::PI, 12.0),
        ];
        let mut ev = EventData::new();
        ev.set_combinatoric(comb, &jets);

        let (solved, trace) = tree
            .analyze_traced(&ev, EngineTraceOptions::default())
            .expect("solve N^3");

        let mmc_tr = &trace.combinatoric_jigsaws[0];
        assert!(mmc_tr.used_n3_hemisphere);

        // Verify the 3 +x jets landed on one hemisphere and the single -x jet on the other.
        let el_a = solved.frame_elements(comb, ja).unwrap();
        let el_b = solved.frame_elements(comb, jb).unwrap();
        assert_eq!(el_a.len() + el_b.len(), 4);
        assert!(
            (el_a == vec![0, 1, 2] && el_b == vec![3])
                || (el_b == vec![0, 1, 2] && el_a == vec![3]),
            "unexpected hemisphere partition: a={el_a:?}, b={el_b:?}"
        );

        // The 3-jet SelfAssembling frame must have generated an intermediate Decay frame
        // and placed the heavier sub-hemisphere child FIRST!
        let big_sa = if el_a.len() == 3 { sa } else { sb };
        let big_children = &solved.frame(big_sa).unwrap().children;
        assert_eq!(big_children.len(), 2);
        let m0 = solved.mass(big_children[0]).unwrap();
        let m1 = solved.mass(big_children[1]).unwrap();
        assert!(m0 >= m1 - 1e-12, "heavier child first: m0={m0}, m1={m1}");

        // Generated frames exist and sum of visible leaves equals total momentum of the 3 jets.
        assert!(solved.frames().iter().any(|f| f.is_generated));
        let vis_big = solved.visible_four_vector(big_sa).unwrap();
        let orig_big = solved
            .four_vector(if big_sa == sa { ja } else { jb })
            .unwrap();
        assert!((vis_big.vect() - orig_big.vect()).mag() < 1e-9);
        assert!((vis_big.e - orig_big.e).abs() < 1e-9);
        assert!(solved
            .assembled_element_frame(big_sa, comb, 0)
            .unwrap()
            .is_some());

        // 2. Fallback 1/get_p mode (triggered by exclusive=true constraint).
        let mut b2 = TreeBuilder::new("LAB");
        let lab2 = b2.lab_frame();
        let cm2 = b2.add_decay_frame("CM", lab2).unwrap();
        let a2 = b2.add_visible_frame("A", cm2).unwrap();
        let b2f = b2.add_visible_frame("B", cm2).unwrap();
        let g2 = b2.add_combinatoric_group("G");
        b2.add_frame_to_group(g2, a2).unwrap();
        b2.set_min_elements(g2, a2, 2, true).unwrap(); // exclusive! forces fallback
        b2.add_frame_to_group(g2, b2f).unwrap();
        b2.set_min_elements(g2, b2f, 2, true).unwrap();
        let mmc2 = b2.add_min_masses_comb_jigsaw("Fallback", g2).unwrap();
        b2.add_min_masses_comb_frame(mmc2, a2, 0).unwrap();
        b2.add_min_masses_comb_frame(mmc2, b2f, 1).unwrap();

        let tree2 = b2.build().expect("fallback tree");
        let mut ev2 = EventData::new();
        ev2.set_combinatoric(g2, &jets);
        let (_s2, tr2) = tree2
            .analyze_traced(&ev2, EngineTraceOptions::default())
            .expect("solve fallback");
        assert!(!tr2.combinatoric_jigsaws[0].used_n3_hemisphere);
        assert_eq!(tr2.combinatoric_jigsaws[0].candidates.len(), 6); // C(4, 2) = 6
    }

    #[test]
    fn jets_leps_isr_near_tie_relabel_precision() {
        // High-boost dimuon event where post-reconstruction hemisphere masses
        // differ by ~1.5e-10 GeV, testing exact RestFrames boost-chain and
        // state-clamping precision.
        let met = Vec3::new(
            -280.3463571207651,
            34.999106839314386,
            1.7300408403851432e-14,
        );
        let jets = [
            FourVector::new(
                70.57086928829793,
                -83.46235883707928,
                43.40108121086575,
                119.3547351854704,
            ),
            FourVector::new(
                85.88320378599944,
                66.18993759059983,
                -27.882448529817925,
                112.56649938644539,
            ),
        ];
        let leps = [
            FourVector::new(
                -171.23526094577105,
                -10.683152771167128,
                113.98253249173226,
                205.97978840833497,
            ),
            FourVector::new(
                112.74319108119592,
                3.17497213582534,
                -13.450366609883883,
                113.58710807301084,
            ),
        ];

        let (tree, h) = LabTree::jets_leps_isr();
        let mut ev = EventData::new();
        ev.set_combinatoric(h.comb_j, &jets)
            .set_combinatoric(h.comb_l, &leps)
            .set_invisible_met(h.inv, met);

        let solved = tree.analyze(&ev).expect("solve near-tie dimuon event");

        let la = solved.four_vector(h.la).unwrap();
        let lb = solved.four_vector(h.lb).unwrap();
        let ja = solved.four_vector(h.ja).unwrap();
        let jb = solved.four_vector(h.jb).unwrap();

        let exp_la = FourVector::new(
            112.7431910808221,
            3.1749721358147154,
            -13.450366609839136,
            113.58710807263432,
        );
        let exp_lb = FourVector::new(
            -171.23526094629966,
            -10.683152771199751,
            113.982532492085,
            205.9797884089713,
        );
        let exp_mass_a = 0.10571289074544818_f64;
        let exp_mass_b = 0.10571289059058624_f64;

        let mass_a = (la + ja).m();
        let mass_b = (lb + jb).m();
        let b_side_is_a = mass_b > mass_a;

        // Bit-for-bit equality against RestFrames on the near-tie muon mass ordering.
        assert!(!b_side_is_a);
        assert_eq!(la.to_array(), exp_la.to_array(), "La not bit-identical");
        assert_eq!(lb.to_array(), exp_lb.to_array(), "Lb not bit-identical");
        assert_eq!(
            mass_a.to_bits(),
            exp_mass_a.to_bits(),
            "mass_a not bit-identical"
        );
        assert_eq!(
            mass_b.to_bits(),
            exp_mass_b.to_bits(),
            "mass_b not bit-identical"
        );
    }

    #[test]
    fn topology_validation_and_input_error_handling() {
        // Empty non-terminal frame fails build.
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        b.add_decay_frame("EMPTY_DECAY", lab).unwrap();
        assert!(matches!(b.build(), Err(RjrError::InvalidTopology { .. })));

        // Invisible frame without group fails build.
        let mut b2 = TreeBuilder::new("LAB");
        let lab2 = b2.lab_frame();
        b2.add_invisible_frame("UNGROUPED_INV", lab2).unwrap();
        assert!(matches!(
            b2.build(),
            Err(RjrError::InvalidConfiguration { .. })
        ));

        // Non-finite input fails analyze.
        let (tree, h) = LabTree::jets_leps_isr();
        let mut ev = EventData::new();
        ev.add_combinatoric(h.comb_j, FourVector::new(f64::NAN, 0.0, 0.0, 10.0))
            .set_invisible_met(h.inv, Vec3::ZERO);
        assert!(matches!(
            tree.analyze(&ev),
            Err(RjrError::InvalidInput { .. })
        ));

        // Zero jets violates min_elements = 1 for ISR.
        let mut ev_empty = EventData::new();
        ev_empty.set_invisible_met(h.inv, Vec3::new(10.0, 0.0, 0.0));
        assert!(matches!(
            tree.analyze(&ev_empty),
            Err(RjrError::InvalidInput { .. })
        ));
    }

    #[test]
    fn custom_rapidity_axis_tachyonic_contraboost_and_charge_constraints() {
        // 1. Custom rapidity axis (X_AXIS) + tachyonic ContraBoost (min_mass = -1.0).
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let s = b.add_decay_frame("S", lab).unwrap();
        let xa = b.add_decay_frame("Xa", s).unwrap();
        let xb = b.add_decay_frame("Xb", s).unwrap();
        let va = b.add_visible_frame("Va", xa).unwrap();
        let vb = b.add_visible_frame("Vb", xb).unwrap();
        let ia = b.add_invisible_frame("Ia", xa).unwrap();
        let ib = b.add_invisible_frame("Ib", xb).unwrap();
        b.set_invisible_min_mass(ia, -1.0).unwrap();
        b.set_invisible_min_mass(ib, -1.0).unwrap();

        let inv = b.add_invisible_group("INV");
        b.add_frame_to_group(inv, ia).unwrap();
        b.add_frame_to_group(inv, ib).unwrap();
        b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
        let eta = b.add_set_rapidity_inv_jigsaw("InvEtaX", inv).unwrap();
        b.set_rapidity_axis(eta, Vec3::X_AXIS).unwrap();
        b.add_inv_visible_frame(eta, s, 0).unwrap();
        let cb = b.add_contra_boost_inv_jigsaw("CB", inv).unwrap();
        b.add_inv_visible_frame(cb, va, 0).unwrap();
        b.add_inv_visible_frame(cb, vb, 1).unwrap();
        b.add_inv_invisible_frame(cb, ia, 0).unwrap();
        b.add_inv_invisible_frame(cb, ib, 1).unwrap();

        let tree = b.build().expect("custom rapidity + tachyonic CB");
        let mut ev = EventData::new();
        ev.set_visible(va, FourVector::new(60.0, 50.0, 20.0, 85.0))
            .set_visible(vb, FourVector::new(30.0, -40.0, -15.0, 60.0))
            .set_invisible_met(inv, Vec3::new(0.0, -10.0, 25.0));
        let (solved, trace) = tree
            .analyze_traced(&ev, EngineTraceOptions::default())
            .expect("solve custom rapidity");
        // InvEtaX should preserve py, pz and set px via boost along X_AXIS!
        let eta_out = trace
            .invisible_jigsaws
            .iter()
            .find(|t| t.jigsaw == eta)
            .unwrap()
            .child_outputs[0];
        assert!((eta_out.py - (-10.0)).abs() < 1e-10);
        assert!((eta_out.pz - 25.0).abs() < 1e-10);
        let vis_tot = solved.visible_four_vector(s).unwrap();
        assert!((eta_out.px / eta_out.e - vis_tot.px / vis_tot.e).abs() < 1e-10);

        // 2. MinMassesSqCombJigsaw with charge constraints (forces neutral pairs).
        let mut bc = TreeBuilder::new("LAB");
        let labc = bc.lab_frame();
        let z = bc.add_decay_frame("Z", labc).unwrap();
        let za = bc.add_visible_frame("Za", z).unwrap();
        let zb = bc.add_visible_frame("Zb", z).unwrap();
        let cg = bc.add_combinatoric_group("LEPS");
        bc.add_frame_to_group(cg, za).unwrap();
        bc.set_min_elements(cg, za, 2, true).unwrap();
        bc.add_frame_to_group(cg, zb).unwrap();
        bc.set_min_elements(cg, zb, 2, true).unwrap();
        let cj = bc.add_min_masses_sq_comb_jigsaw("PairZ", cg, 2, 2).unwrap();
        bc.add_comb_frame(cj, za, 0).unwrap();
        bc.add_comb_frame(cj, zb, 1).unwrap();
        bc.add_object_frame(cj, za, 0).unwrap();
        bc.add_object_frame(cj, zb, 1).unwrap();
        bc.set_comb_charge(cj, 0, 0).unwrap();
        bc.set_comb_charge(cj, 1, 0).unwrap();

        let treec = bc.build().expect("charge-constrained tree");
        let mut evc = EventData::new();
        evc.add_combinatoric_with_charge(cg, FourVector::from_pt_eta_phi_m(40.0, 0.2, 0.1, 0.1), 1)
            .add_combinatoric_with_charge(
                cg,
                FourVector::from_pt_eta_phi_m(38.0, 0.25, 0.15, 0.1),
                1,
            )
            .add_combinatoric_with_charge(
                cg,
                FourVector::from_pt_eta_phi_m(35.0, -0.3, 3.0, 0.1),
                -1,
            )
            .add_combinatoric_with_charge(
                cg,
                FourVector::from_pt_eta_phi_m(30.0, -0.35, 3.05, 0.1),
                -1,
            );
        let (sc, trc) = treec
            .analyze_traced(&evc, EngineTraceOptions::default())
            .expect("solve charged pairs");
        // Without charge constraint, (0,1) collinear pair would win; with Q=0, only 4 valid pairings exist!
        assert_eq!(trc.combinatoric_jigsaws[0].candidates.len(), 4);
        assert_eq!(sc.frame(za).unwrap().charge, 0);
        assert_eq!(sc.frame(zb).unwrap().charge, 0);
    }

    #[test]
    fn min_masses_sq_inv_branch_b_degenerate_guard() {
        // Trigger Branch B: VIS + INV has |BoostCM| < 1 and both visible slots have E > 1e-6,
        // but INV itself is massless (min_mass=0, parent mass=0 -> |BoostINV| == 1 in CM!).
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let s = b.add_decay_frame("S", lab).unwrap();
        let da = b.add_decay_frame("Da", s).unwrap();
        let db = b.add_decay_frame("Db", s).unwrap();
        let va = b.add_visible_frame("Va", da).unwrap();
        let vb = b.add_visible_frame("Vb", db).unwrap();
        let ia = b.add_invisible_frame("Ia", da).unwrap();
        let ib = b.add_invisible_frame("Ib", db).unwrap();

        let inv = b.add_invisible_group("INV");
        b.add_frame_to_group(inv, ia).unwrap();
        b.add_frame_to_group(inv, ib).unwrap();
        // Omit SetMassInv so parent invisible state keeps m = 0 -> |BoostINV| = 1 in CM!
        let split = b.add_min_masses_sq_inv_jigsaw("Split", inv, 2).unwrap();
        b.add_inv_visible_frame(split, va, 0).unwrap();
        b.add_inv_visible_frame(split, vb, 1).unwrap();
        b.add_inv_invisible_frame(split, ia, 0).unwrap();
        b.add_inv_invisible_frame(split, ib, 1).unwrap();

        let tree = b.build().expect("Branch B tree");
        let mut ev = EventData::new();
        ev.set_visible(va, FourVector::from_pt_eta_phi_m(50.0, 0.3, 0.2, 5.0))
            .set_visible(vb, FourVector::from_pt_eta_phi_m(45.0, -0.4, 2.5, 5.0))
            .set_invisible_met(inv, Vec3::new(-30.0, 20.0, 0.0));

        let (solved, trace) = tree
            .analyze_traced(&ev, EngineTraceOptions::default())
            .expect("solve Branch B");
        assert_eq!(
            trace.invisible_jigsaws[0].branch,
            InvisibleSplitBranch::MinMassesSqDegenerateInvOrVis
        );
        assert_eq!(solved.four_vector(ib).unwrap(), FourVector::ZERO);
    }

    #[test]
    fn layer1_engine_matches_layer2_isr_bit_for_bit() {
        use crate::isr::jets_leps_isr::{self, EventInput};
        use crate::isr::leps_isr;

        let jets = vec![
            FourVector::from_pt_eta_phi_m(185.0, 0.45, -0.3, 14.0),
            FourVector::from_pt_eta_phi_m(72.0, -0.9, 2.1, 9.0),
            FourVector::from_pt_eta_phi_m(48.0, 0.6, 2.8, 7.0),
            FourVector::from_pt_eta_phi_m(34.0, -0.2, -2.5, 5.5),
        ];
        let leps = vec![
            FourVector::from_pt_eta_phi_m(36.0, -0.5, 2.4, 0.10566),
            FourVector::from_pt_eta_phi_m(22.0, 0.7, -2.6, 0.10566),
            FourVector::from_pt_eta_phi_m(14.0, 0.1, 2.9, 0.000511),
        ];
        let met = Vec3::new(-135.0, 42.0, 0.0);

        // Layer 2 fast solver (t = 0)
        let input = EventInput::new(jets.clone(), leps.clone(), met);
        let l2 = jets_leps_isr::solve(&input).expect("Layer 2 t=0");

        // Layer 1 general engine (t = 0)
        let (tree0, h0) = LabTree::jets_leps_isr();
        let mut ev0 = EventData::new();
        ev0.set_combinatoric(h0.comb_j, &jets)
            .set_combinatoric(h0.comb_l, &leps)
            .set_invisible_met(h0.inv, met);
        let s0 = tree0.analyze(&ev0).expect("Layer 1 t=0");

        let cm = s0.four_vector(h0.cm).unwrap();
        let s_cm = s0.four_vector_in(h0.s, h0.cm).unwrap();
        let s_cm_t = s0
            .transverse_four_vector(h0.s, h0.cm, h0.lab, Vec3::Z_AXIS)
            .unwrap();
        let inv_cm =
            s0.four_vector_in(h0.x1a, h0.cm).unwrap() + s0.four_vector_in(h0.x1b, h0.cm).unwrap();
        let pt_isr = s_cm_t.vect().mag();
        let p_isr = s_cm.p();
        let r_isr = inv_cm.vect().dot(s_cm.vect().unit()) / p_isr;
        let dphi_cm_i = s0
            .delta_phi_boost_visible(h0.cm, Vec3::Z_AXIS, h0.lab)
            .unwrap();
        let dphi_s = s0
            .delta_phi_decay_angle(h0.s, Vec3::Z_AXIS, h0.lab)
            .unwrap();
        let cos_s = s0.cos_decay_angle(h0.s, None).unwrap();

        assert_eq!(cm.pt().to_bits(), l2.pt_cm.to_bits(), "PTCM bit mismatch");
        assert_eq!(cm.pz.to_bits(), l2.pz_cm.to_bits(), "PzCM bit mismatch");
        assert_eq!(pt_isr.to_bits(), l2.pt_isr.to_bits(), "PTISR bit mismatch");
        assert_eq!(p_isr.to_bits(), l2.p_isr.to_bits(), "PISR bit mismatch");
        assert_eq!(r_isr.to_bits(), l2.r_isr.to_bits(), "RISR bit mismatch");
        assert_eq!(
            s0.mass(h0.s).unwrap().to_bits(),
            l2.m_s.to_bits(),
            "MS bit mismatch"
        );
        assert_eq!(
            s0.mass(h0.isr).unwrap().to_bits(),
            l2.m_isr.to_bits(),
            "MISR bit mismatch"
        );
        assert_eq!(
            dphi_cm_i.to_bits(),
            l2.dphi_cm_i.to_bits(),
            "dphiCMI bit mismatch"
        );
        assert_eq!(dphi_s.to_bits(), l2.dphi_s.to_bits(), "dphiS bit mismatch");
        assert_eq!(cos_s.to_bits(), l2.cos_s.to_bits(), "cosS bit mismatch");
        assert_eq!(
            s0.frame_elements(h0.comb_j, h0.isr).unwrap(),
            l2.index_jet_isr
        );

        // Layer 1 vs Layer 2 (t = 1 Leps_ISR)
        let l2_lep = leps_isr::solve(&input).expect("Layer 2 t=1");
        let (tree1, h1) = LabTree::leps_isr();
        let mut tlv_isr = FourVector::ZERO;
        for &j in &jets {
            tlv_isr += FourVector::from_pt_eta_phi_m(j.pt(), j.eta(), j.phi(), j.m().max(0.0));
        }
        let mut ev1 = EventData::new();
        ev1.set_visible(h1.isr, tlv_isr)
            .set_combinatoric(h1.comb_l, &leps)
            .set_invisible_met(h1.inv, met);
        let s1 = tree1.analyze(&ev1).expect("Layer 1 t=1");
        let cm1 = s1.four_vector(h1.cm).unwrap();
        let s_cm1 = s1.four_vector_in(h1.s, h1.cm).unwrap();
        let inv_cm1 =
            s1.four_vector_in(h1.x1a, h1.cm).unwrap() + s1.four_vector_in(h1.x1b, h1.cm).unwrap();
        let pt_isr1 = s_cm1.vect().perp();
        let r_isr1 = inv_cm1.vect().dot(s_cm1.vect().unit()).abs() / s_cm1.vect().mag();
        let dphi_cm_i1 = s1
            .delta_phi_boost_visible(h1.cm, Vec3::Z_AXIS, h1.lab)
            .unwrap();
        assert!(
            (cm1.pt() - l2_lep.pt_cm).abs() <= 1e-13,
            "t=1 PTCM mismatch"
        );
        assert!((cm1.pz - l2_lep.pz_cm).abs() <= 1e-13, "t=1 PzCM mismatch");
        assert!(
            (pt_isr1 - l2_lep.pt_isr).abs() <= 1e-13,
            "t=1 PTISR mismatch"
        );
        assert!((r_isr1 - l2_lep.r_isr).abs() <= 1e-14, "t=1 RISR mismatch");
        assert!(
            (s1.mass(h1.s).unwrap() - l2_lep.m_s).abs() <= 1e-13,
            "t=1 MS mismatch"
        );
        assert!(
            (dphi_cm_i1 - l2_lep.dphi_cm_i).abs() <= 1e-12,
            "t=1 dphiCMI mismatch: l1={dphi_cm_i1}, l2={}",
            l2_lep.dphi_cm_i
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn engine_trace_serde_json_round_trip() {
        let (tree, h) = LabTree::jets_leps_isr();
        let mut ev = EventData::new();
        ev.add_combinatoric(
            h.comb_j,
            FourVector::from_pt_eta_phi_m(150.0, 0.2, 0.1, 10.0),
        )
        .add_combinatoric(
            h.comb_j,
            FourVector::from_pt_eta_phi_m(60.0, -0.5, 2.5, 8.0),
        )
        .add_combinatoric(
            h.comb_l,
            FourVector::from_pt_eta_phi_m(30.0, 0.3, -2.8, 0.1),
        )
        .add_combinatoric(
            h.comb_l,
            FourVector::from_pt_eta_phi_m(20.0, -0.2, 2.9, 0.1),
        )
        .set_invisible_met(h.inv, Vec3::new(-120.0, -25.0, 0.0));

        let (_solved, trace) = tree
            .analyze_traced(
                &ev,
                EngineTraceOptions {
                    include_nested_trials: true,
                },
            )
            .expect("traced solve");
        let json = trace.to_json_string().expect("serialize");
        let pretty = trace.to_json_pretty().expect("serialize pretty");
        assert!(pretty.len() >= json.len());
        let decoded: EngineTrace = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded.execution_order, trace.execution_order);
        assert_eq!(decoded.frames.len(), trace.frames.len());
        assert_eq!(
            decoded.combinatoric_jigsaws.len(),
            trace.combinatoric_jigsaws.len()
        );
    }
}
