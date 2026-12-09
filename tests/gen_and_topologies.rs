use core::f64::consts::PI;

use hep_rjr::engine::{
    CombinatoricMetric, CombinatoricRuleContext, EventData, FrameConstraintSpec, FrameKind,
    FrameSpecEntry, GroupKind, GroupSpecEntry, JigsawKindSpec, JigsawSpecEntry, LabTree,
    TreeBuilder, TreeSpec,
};
use hep_rjr::gen::{EventMapping, GenFrameKind, GenTreeBuilder, MomentumSpec, SeededRng};
use hep_rjr::topologies;
use hep_rjr::{Charge, FourVector, RjrError, Vec3};

fn assert_vec4_close(a: FourVector, b: FourVector, tol: f64, ctx: &str) {
    assert!(
        (a.px - b.px).abs() <= tol
            && (a.py - b.py).abs() <= tol
            && (a.pz - b.pz).abs() <= tol
            && (a.e - b.e).abs() <= tol,
        "{ctx}: expected {b:?}, got {a:?} (tol={tol})"
    );
}

#[test]
fn seeded_rng_determinism_and_distributions() {
    let mut r1 = SeededRng::new(0x1234_5678_9abc_def0);
    let mut r2 = SeededRng::new(0x1234_5678_9abc_def0);
    let mut r3 = SeededRng::new(0x1234_5678_9abc_def1);

    let mut diff_u64 = false;
    for _ in 0..64 {
        let a = r1.next_u64();
        let b = r2.next_u64();
        let c = r3.next_u64();
        assert_eq!(a, b);
        if a != c {
            diff_u64 = true;
        }
    }
    assert!(diff_u64);

    // Check bit-exactness across continuous samplers.
    for _ in 0..64 {
        assert_eq!(r1.uniform01().to_bits(), r2.uniform01().to_bits());
        assert_eq!(
            r1.uniform(-3.0, 7.0).to_bits(),
            r2.uniform(-3.0, 7.0).to_bits()
        );
        assert_eq!(
            r1.normal(10.0, 2.5).to_bits(),
            r2.normal(10.0, 2.5).to_bits()
        );
        assert_eq!(
            r1.exponential(42.0).to_bits(),
            r2.exponential(42.0).to_bits()
        );
        assert_eq!(
            r1.breit_wigner(91.2, 2.5, 60.0, Some(120.0))
                .unwrap()
                .to_bits(),
            r2.breit_wigner(91.2, 2.5, 60.0, Some(120.0))
                .unwrap()
                .to_bits()
        );
    }

    // Statistical moments check.
    let mut rng = SeededRng::new(42);
    let n = 4000;
    let mut norm_sum = 0.0;
    let mut norm_sq = 0.0;
    let mut exp_sum = 0.0;
    for _ in 0..n {
        let z = rng.normal(5.0, 2.0);
        norm_sum += z;
        norm_sq += (z - 5.0) * (z - 5.0);

        let e = rng.exponential(3.5);
        assert!(e >= 0.0 && e.is_finite());
        exp_sum += e;

        let u = rng.uniform(-2.0, 4.0);
        assert!((-2.0..4.0).contains(&u));
    }
    let norm_mean = norm_sum / (n as f64);
    let norm_sd = (norm_sq / (n as f64)).sqrt();
    let exp_mean = exp_sum / (n as f64);
    assert!((norm_mean - 5.0).abs() < 0.15, "norm_mean={norm_mean}");
    assert!((norm_sd - 2.0).abs() < 0.15, "norm_sd={norm_sd}");
    assert!((exp_mean - 3.5).abs() < 0.2, "exp_mean={exp_mean}");
}

#[test]
fn lab_gen_2body_cascade_conservation_and_angles() {
    let mut b = GenTreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let x = b.add_decay_frame("X", lab, 1000.0).unwrap();
    let xa = b.add_decay_frame("Xa", x, 400.0).unwrap();
    let xb = b.add_decay_frame("Xb", x, 400.0).unwrap();
    let va = b.add_visible_frame("Va", xa, 25.0).unwrap();
    let ia = b.add_invisible_frame("Ia", xa, 100.0).unwrap();
    let vb = b.add_visible_frame("Vb", xb, 30.0).unwrap();
    let ib = b.add_invisible_frame("Ib", xb, 100.0).unwrap();

    b.set_visible_charge(va, Charge::new(2, 3)).unwrap();
    b.set_visible_charge(vb, Charge::new(-2, 3)).unwrap();
    b.set_lab_pt(MomentumSpec::Exponential { mean: 120.0 })
        .unwrap();
    b.set_lab_pz(MomentumSpec::Gaussian {
        mean: 0.0,
        sigma: 300.0,
    })
    .unwrap();
    b.set_decay_cos_theta(xa, MomentumSpec::Fixed(0.6)).unwrap();

    let tree = b.build().unwrap();
    assert_eq!(tree.n_frames(), 8);
    assert_eq!(tree.frame_by_name("Xa"), Some(xa));
    assert_eq!(tree.frame(lab).unwrap().kind(), GenFrameKind::LabGen);

    let batch1 = tree.generate_batch(50, 999).unwrap();
    let batch2 = tree.generate_batch(50, 999).unwrap();

    for (ev1, ev2) in batch1.iter().zip(&batch2) {
        // Bit-exact reproducibility.
        for f in [lab, x, xa, xb, va, ia, vb, ib] {
            assert_eq!(
                ev1.four_vector(f).unwrap().to_array().map(f64::to_bits),
                ev2.four_vector(f).unwrap().to_array().map(f64::to_bits)
            );
        }

        // Exact 4-momentum conservation in Lab frame.
        let p_x = ev1.four_vector(x).unwrap();
        let p_xa = ev1.four_vector(xa).unwrap();
        let p_xb = ev1.four_vector(xb).unwrap();
        let p_va = ev1.four_vector(va).unwrap();
        let p_ia = ev1.four_vector(ia).unwrap();
        let p_vb = ev1.four_vector(vb).unwrap();
        let p_ib = ev1.four_vector(ib).unwrap();

        assert_vec4_close(p_xa + p_xb, p_x, 1e-9, "X -> Xa + Xb");
        assert_vec4_close(p_va + p_ia, p_xa, 1e-9, "Xa -> Va + Ia");
        assert_vec4_close(p_vb + p_ib, p_xb, 1e-9, "Xb -> Vb + Ib");
        assert_vec4_close(p_va + p_ia + p_vb + p_ib, p_x, 1e-9, "all leaves == X");

        // Exact invariant masses.
        assert!((p_x.m() - 1000.0).abs() < 1e-8);
        assert!((p_xa.m() - 400.0).abs() < 1e-8);
        assert!((p_va.m() - 25.0).abs() < 1e-8);
        assert!((p_ia.m() - 100.0).abs() < 1e-8);

        // Rest-frame evaluation: frame in itself has |p| ~ 0, E == M.
        let xa_in_xa = ev1.four_vector_in(xa, xa).unwrap();
        assert!(xa_in_xa.p() < 1e-9);
        assert!((xa_in_xa.e - 400.0).abs() < 1e-9);

        // Configured cos_theta = 0.6 recovered exactly!
        let cos_xa = ev1.cos_decay_angle(xa).unwrap();
        assert!(
            (cos_xa - 0.6).abs() < 1e-11,
            "expected cos_decay_angle(Xa) == 0.6, got {cos_xa}"
        );

        // MET & charges.
        let met = ev1.met();
        assert_eq!(met.z, 0.0);
        assert!((met.x - (p_ia.px + p_ib.px)).abs() < 1e-12);
        assert!((met.y - (p_ia.py + p_ib.py)).abs() < 1e-12);
        assert_eq!(ev1.charge(va).unwrap(), Charge::new(2, 3));
        assert_eq!(ev1.charge(x).unwrap(), Charge::ZERO);
        assert_eq!(ev1.visible_four_vectors().len(), 2);
        assert_eq!(ev1.invisible_four_vectors().len(), 2);
    }

    #[cfg(feature = "rayon")]
    {
        let batch_par = tree.generate_batch_par(50, 999).unwrap();
        assert_eq!(batch1.len(), batch_par.len());
        for (ev_s, ev_p) in batch1.iter().zip(&batch_par) {
            for f in [lab, x, xa, xb, va, ia, vb, ib] {
                assert_eq!(
                    ev_s.four_vector(f).unwrap().to_array().map(f64::to_bits),
                    ev_p.four_vector(f).unwrap().to_array().map(f64::to_bits),
                    "generate_batch_par must be bit-identical to generate_batch"
                );
            }
        }
    }
}

#[test]
fn raubold_lynch_3body_and_4body_conservation_in_lab_and_pp() {
    // 1. 3-body decay (massive + massless cases) in LabGen.
    {
        let mut b = GenTreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let g = b.add_decay_frame("Gluino", lab, 1200.0).unwrap();
        let q1 = b.add_visible_frame("q1", g, 5.0).unwrap();
        let q2 = b.add_visible_frame("q2", g, 0.0).unwrap();
        let lsp = b.add_invisible_frame("LSP", g, 200.0).unwrap();
        b.set_lab_pt(MomentumSpec::Uniform {
            min: 20.0,
            max: 250.0,
        })
        .unwrap();
        b.set_lab_pz(MomentumSpec::Uniform {
            min: -400.0,
            max: 400.0,
        })
        .unwrap();
        let tree = b.build().unwrap();

        for ev in tree.generate_batch(60, 101).unwrap() {
            let pg = ev.four_vector(g).unwrap();
            let p1 = ev.four_vector(q1).unwrap();
            let p2 = ev.four_vector(q2).unwrap();
            let pl = ev.four_vector(lsp).unwrap();
            assert_vec4_close(p1 + p2 + pl, pg, 1e-8, "3-body Lab conservation");
            assert!((p1.m() - 5.0).abs() < 1e-8);
            assert!(
                p2.m2().abs() < 1e-8 && p2.m().abs() < 1e-4,
                "massless particle off-shell: m2={}, m={}",
                p2.m2(),
                p2.m()
            );
            assert!((pl.m() - 200.0).abs() < 1e-8);

            // In Gluino rest frame, sum of child 3-momenta is 0 and sum of energies is 1200.
            let sum_rest = ev.four_vector_in(q1, g).unwrap()
                + ev.four_vector_in(q2, g).unwrap()
                + ev.four_vector_in(lsp, g).unwrap();
            assert!(sum_rest.p() < 1e-8);
            assert!((sum_rest.e - 1200.0).abs() < 1e-8);
        }
    }

    // 2. All-massless 3-body decay (tests k=1 massless boost avoidance!).
    {
        let mut b = GenTreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let x = b.add_decay_frame("X", lab, 500.0).unwrap();
        let g1 = b.add_visible_frame("g1", x, 0.0).unwrap();
        let g2 = b.add_visible_frame("g2", x, 0.0).unwrap();
        let g3 = b.add_visible_frame("g3", x, 0.0).unwrap();
        let tree = b.build().unwrap();
        for ev in tree.generate_batch(40, 202).unwrap() {
            let sum = ev.four_vector(g1).unwrap()
                + ev.four_vector(g2).unwrap()
                + ev.four_vector(g3).unwrap();
            assert_vec4_close(
                sum,
                FourVector::new(0.0, 0.0, 0.0, 500.0),
                1e-9,
                "massless 3-body",
            );
        }
    }

    // 3. 4-body Raubold-Lynch in PpLabGen with PDF default, rapidity, Feynman-x, and variable mass.
    for mode in 0..4 {
        let ecm = 13_600.0;
        let mut b = GenTreeBuilder::new_pp("PP_LAB", ecm);
        let lab = b.lab_frame();
        let x = b.add_decay_frame("X", lab, 800.0).unwrap();
        let j1 = b.add_visible_frame("j1", x, 5.0).unwrap();
        let j2 = b.add_visible_frame("j2", x, 10.0).unwrap();
        let j3 = b.add_visible_frame("j3", x, 0.0).unwrap();
        let inv = b.add_invisible_frame("inv", x, 50.0).unwrap();
        b.set_lab_pt(MomentumSpec::Exponential { mean: 80.0 })
            .unwrap();

        match mode {
            0 => {} // PdfDefault
            1 => {
                b.set_pp_rapidity(MomentumSpec::Gaussian {
                    mean: 0.0,
                    sigma: 1.5,
                })
                .unwrap();
            }
            2 => {
                b.set_pp_feynman_x(MomentumSpec::Uniform {
                    min: -0.4,
                    max: 0.4,
                })
                .unwrap();
            }
            _ => {
                b.set_pp_invariant_mass(MomentumSpec::Uniform {
                    min: 600.0,
                    max: 2000.0,
                })
                .unwrap();
            }
        }

        let tree = b.build().unwrap();
        assert_eq!(tree.pp_sqrt_s(), Some(ecm));

        for ev in tree.generate_batch(40, 303 + mode).unwrap() {
            let px = ev.four_vector(x).unwrap();
            let sum = ev.four_vector(j1).unwrap()
                + ev.four_vector(j2).unwrap()
                + ev.four_vector(j3).unwrap()
                + ev.four_vector(inv).unwrap();
            assert_vec4_close(sum, px, 1e-8, "4-body PpLab conservation");
            assert!(
                px.e <= ecm + 1e-6,
                "pp energy exceeded sqrt(s): E={} > {ecm}",
                px.e
            );
            let mx = ev.mass(x).unwrap();
            assert!((px.m() - mx).abs() < 1e-7);
            if mode == 3 {
                assert!((600.0..=2000.0).contains(&mx));
            }
        }
    }
}

#[test]
fn resonance_gen_breit_wigner_lineshape_and_nested_resonances() {
    // 1. Z -> l+ l- Breit-Wigner lineshape check.
    let m0 = 91.1876;
    let gamma = 2.4952;
    let mut b = GenTreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let z = b.add_resonance_frame("Z", lab, m0, gamma).unwrap();
    b.set_resonance_mass_range(z, 60.0, 130.0).unwrap();
    let lp = b.add_visible_frame("lp", z, 0.10566).unwrap();
    let lm = b.add_visible_frame("lm", z, 0.10566).unwrap();
    let tree = b.build().unwrap();

    let n = 4000;
    let events = tree.generate_batch(n, 777).unwrap();
    let mut masses: Vec<f64> = Vec::with_capacity(n);
    for ev in &events {
        let mz = ev.mass(z).unwrap();
        assert!((60.0..=130.0).contains(&mz), "mass out of bounds: {mz}");
        let sum = ev.four_vector(lp).unwrap() + ev.four_vector(lm).unwrap();
        assert!((sum.m() - mz).abs() < 1e-9);
        masses.push(mz);
    }
    masses.sort_by(f64::total_cmp);
    let q25 = masses[n / 4];
    let median = masses[n / 2];
    let q75 = masses[3 * n / 4];
    let iqr = q75 - q25;

    assert!(
        (median - m0).abs() < 0.25,
        "BW median {median} too far from pole mass {m0}"
    );
    assert!(
        (iqr - gamma).abs() < 0.35,
        "BW IQR {iqr} inconsistent with width {gamma}"
    );

    // 2. Nested resonance chain: t(Res) -> b + W(Res) -> l + nu.
    let mut bt = GenTreeBuilder::new("LAB");
    let labt = bt.lab_frame();
    let top = bt.add_resonance_frame("t", labt, 172.5, 1.4).unwrap();
    let bq = bt.add_visible_frame("b", top, 4.18).unwrap();
    let w = bt.add_resonance_frame("W", top, 80.4, 2.1).unwrap();
    let lep = bt.add_visible_frame("l", w, 0.10566).unwrap();
    let nu = bt.add_invisible_frame("nu", w, 0.0).unwrap();
    let treet = bt.build().unwrap();

    let mut mt_vals = Vec::new();
    let mut mw_vals = Vec::new();
    for ev in treet.generate_batch(500, 888).unwrap() {
        let pt = ev.four_vector(top).unwrap();
        let pb = ev.four_vector(bq).unwrap();
        let pw = ev.four_vector(w).unwrap();
        let pl = ev.four_vector(lep).unwrap();
        let pn = ev.four_vector(nu).unwrap();
        assert_vec4_close(pl + pn, pw, 1e-9, "W -> l nu");
        assert_vec4_close(pb + pw, pt, 1e-9, "t -> b W");
        mt_vals.push(ev.mass(top).unwrap());
        mw_vals.push(ev.mass(w).unwrap());
    }
    mt_vals.sort_by(f64::total_cmp);
    mw_vals.sort_by(f64::total_cmp);
    assert!((mt_vals[250] - 172.5).abs() < 0.3);
    assert!((mw_vals[250] - 80.4).abs() < 0.4);

    // 3. Constrained sibling resonances under fixed-mass parent: H(125) -> Z1* + Z2*.
    let mut bh = GenTreeBuilder::new("LAB");
    let labh = bh.lab_frame();
    let h = bh.add_decay_frame("H", labh, 125.0).unwrap();
    let z1 = bh.add_resonance_frame("Z1", h, 91.2, 2.5).unwrap();
    let z2 = bh.add_resonance_frame("Z2", h, 91.2, 2.5).unwrap();
    bh.set_resonance_mass_range(z1, 5.0, 115.0).unwrap();
    bh.set_resonance_mass_range(z2, 5.0, 115.0).unwrap();
    let l1 = bh.add_visible_frame("l1", z1, 0.105).unwrap();
    let l2 = bh.add_visible_frame("l2", z1, 0.105).unwrap();
    let l3 = bh.add_visible_frame("l3", z2, 0.105).unwrap();
    let l4 = bh.add_visible_frame("l4", z2, 0.105).unwrap();
    let treeh = bh.build().unwrap();
    for ev in treeh.generate_batch(20, 444).unwrap() {
        assert_eq!(ev.frame_name(h).unwrap(), "H");
        assert_eq!(ev.frame_by_name("Z1"), Some(z1));
        assert!(ev.mass(z1).unwrap() + ev.mass(z2).unwrap() <= 125.0 + 1e-9);
        let sum = ev.four_vector(l1).unwrap()
            + ev.four_vector(l2).unwrap()
            + ev.four_vector(l3).unwrap()
            + ev.four_vector(l4).unwrap();
        assert_vec4_close(sum, FourVector::new(0.0, 0.0, 0.0, 125.0), 1e-9, "H -> 4l");
    }
}

#[test]
fn gen_tree_builder_validation_errors() {
    // 0 children on Lab.
    let b0 = GenTreeBuilder::new("LAB");
    assert!(matches!(b0.build(), Err(RjrError::InvalidTopology { .. })));

    // 2 children on Lab.
    let mut b2 = GenTreeBuilder::new("LAB");
    let l2 = b2.lab_frame();
    b2.add_visible_frame("a", l2, 1.0).unwrap();
    b2.add_visible_frame("b", l2, 1.0).unwrap();
    assert!(matches!(b2.build(), Err(RjrError::InvalidTopology { .. })));

    // 1 child on DecayGen.
    let mut b1 = GenTreeBuilder::new("LAB");
    let l1 = b1.lab_frame();
    let d1 = b1.add_decay_frame("D", l1, 100.0).unwrap();
    b1.add_visible_frame("v", d1, 10.0).unwrap();
    assert!(matches!(b1.build(), Err(RjrError::InvalidTopology { .. })));

    // Parent mass < child mass sum.
    let mut bm = GenTreeBuilder::new("LAB");
    let lm = bm.lab_frame();
    let dm = bm.add_decay_frame("D", lm, 50.0).unwrap();
    bm.add_visible_frame("v1", dm, 30.0).unwrap();
    bm.add_visible_frame("v2", dm, 30.0).unwrap();
    assert!(matches!(
        bm.build(),
        Err(RjrError::InvalidConfiguration { .. })
    ));

    // Negative mass rejected immediately.
    let mut bn = GenTreeBuilder::new("LAB");
    let ln = bn.lab_frame();
    assert!(matches!(
        bn.add_visible_frame("bad", ln, -1.0),
        Err(RjrError::InvalidConfiguration { .. })
    ));

    // PpLabGen sqrt_s < child min mass.
    let mut bp = GenTreeBuilder::new_pp("PP", 100.0);
    let lp = bp.lab_frame();
    let dp = bp.add_decay_frame("X", lp, 200.0).unwrap();
    bp.add_visible_frame("v1", dp, 10.0).unwrap();
    bp.add_visible_frame("v2", dp, 10.0).unwrap();
    assert!(matches!(
        bp.build(),
        Err(RjrError::InvalidConfiguration { .. })
    ));
}

#[test]
fn end_to_end_truth_to_reco_pair_production() {
    let mut gb = GenTreeBuilder::new_pp("PP", 13_000.0);
    let glab = gb.lab_frame();
    let gx = gb.add_decay_frame("X", glab, 1000.0).unwrap();
    let gxa = gb.add_decay_frame("Xa", gx, 400.0).unwrap();
    let gxb = gb.add_decay_frame("Xb", gx, 400.0).unwrap();
    let gva = gb.add_visible_frame("Va", gxa, 20.0).unwrap();
    let gia = gb.add_invisible_frame("Ia", gxa, 100.0).unwrap();
    let gvb = gb.add_visible_frame("Vb", gxb, 20.0).unwrap();
    let gib = gb.add_invisible_frame("Ib", gxb, 100.0).unwrap();
    gb.set_lab_pt(MomentumSpec::Exponential { mean: 60.0 })
        .unwrap();
    let gtree = gb.build().unwrap();

    let (reco_cb, h_cb) = topologies::pair_production_contraboost(100.0, 100.0).unwrap();
    let (reco_sq, h_sq) = topologies::pair_production_min_masses_sq(100.0, 100.0).unwrap();

    let mut map_cb = EventMapping::new();
    map_cb
        .map_visible(gva, h_cb.va)
        .map_visible(gvb, h_cb.vb)
        .map_invisible(h_cb.inv, &[gia, gib]);

    let mut map_sq = EventMapping::new();
    map_sq
        .map_visible(gva, h_sq.va)
        .map_visible(gvb, h_sq.vb)
        .map_invisible(h_sq.inv, &[gia, gib]);

    for ev in gtree.generate_batch(100, 12345).unwrap() {
        let met = ev.met();

        let mapped_cb = ev.to_event_data(&map_cb).unwrap();
        let solved_cb = reco_cb.analyze(&mapped_cb.event).unwrap();
        let m_xa = solved_cb.mass(h_cb.xa).unwrap();
        let m_xb = solved_cb.mass(h_cb.xb).unwrap();
        assert!(m_xa.is_finite() && m_xa > 0.0);
        assert!(m_xb.is_finite() && m_xb > 0.0);
        assert!(
            (m_xa - m_xb).abs() < 1e-6,
            "ContraBoost should equalize M(Xa) and M(Xb): {m_xa} vs {m_xb}"
        );
        let p_inv =
            solved_cb.four_vector(h_cb.ia).unwrap() + solved_cb.four_vector(h_cb.ib).unwrap();
        assert!((p_inv.px - met.x).abs() < 1e-7);
        assert!((p_inv.py - met.y).abs() < 1e-7);

        let mapped_sq = ev.to_event_data(&map_sq).unwrap();
        let solved_sq = reco_sq.analyze(&mapped_sq.event).unwrap();
        let m_x_sq = solved_sq.mass(h_sq.x).unwrap();
        assert!(m_x_sq.is_finite() && m_x_sq > 0.0);
        assert!(solved_sq.mass(h_sq.ia).unwrap() >= 100.0 - 1e-6);
        assert!(solved_sq.mass(h_sq.ib).unwrap() >= 100.0 - 1e-6);
    }
}

#[test]
fn end_to_end_di_top_dileptonic_and_combinatoric_efficiency() {
    // Generate dileptonic t tbar events.
    let mut gb = GenTreeBuilder::new_pp("PP", 13_600.0);
    let glab = gb.lab_frame();
    let gtt = gb.add_decay_frame("TT", glab, 450.0).unwrap();
    let gta = gb.add_resonance_frame("Ta", gtt, 172.5, 1.4).unwrap();
    let gtb = gb.add_resonance_frame("Tb", gtt, 172.5, 1.4).unwrap();
    let gba = gb.add_visible_frame("Ba", gta, 4.8).unwrap();
    let gwa = gb.add_resonance_frame("Wa", gta, 80.4, 2.1).unwrap();
    let gla = gb.add_visible_frame("La", gwa, 0.10566).unwrap();
    let gnua = gb.add_invisible_frame("Nua", gwa, 0.0).unwrap();
    let gbb = gb.add_visible_frame("Bb", gtb, 4.8).unwrap();
    let gwb = gb.add_resonance_frame("Wb", gtb, 80.4, 2.1).unwrap();
    let glb = gb.add_visible_frame("Lb", gwb, 0.10566).unwrap();
    let gnub = gb.add_invisible_frame("Nub", gwb, 0.0).unwrap();

    gb.set_visible_charge(gla, 1).unwrap();
    gb.set_visible_charge(glb, -1).unwrap();
    gb.set_lab_pt(MomentumSpec::Exponential { mean: 50.0 })
        .unwrap();
    let gtree = gb.build().unwrap();

    // Charge-constrained dileptonic ttbar reconstruction.
    let (reco, h) = topologies::di_top_dileptonic(true).unwrap();

    let mut mapping = EventMapping::new();
    mapping
        .map_combinatoric(h.b_comb, &[(gba, h.ba), (gbb, h.bb)], true)
        .map_combinatoric(h.l_comb, &[(gla, h.la), (glb, h.lb)], true)
        .map_invisible(h.inv, &[gnua, gnub]);

    let n_events = 200;
    let mut n_correct_b = 0usize;
    let mut n_correct_l = 0usize;

    for ev in gtree.generate_batch(n_events, 2026).unwrap() {
        let mapped = ev.to_event_data(&mapping).unwrap();

        // Check descending pT ordering and permutation consistency.
        let b_assign = mapped.group_assignment(h.b_comb).unwrap();
        assert_eq!(b_assign.truth_to_input.len(), 2);
        assert_ne!(b_assign.truth_to_input[0], b_assign.truth_to_input[1]);

        let solved = reco.analyze(&mapped.event).unwrap();
        assert!(solved.mass(h.tt).unwrap().is_finite());
        assert!(solved.mass(h.ta).unwrap() > 0.0);
        assert!(solved.mass(h.tb).unwrap() > 0.0);
        assert_eq!(solved.charge(h.la).unwrap(), Charge::from_int(1));
        assert_eq!(solved.charge(h.lb).unwrap(), Charge::from_int(-1));

        if mapped.matches_group(&solved, h.l_comb).unwrap() {
            n_correct_l += 1;
        }
        if mapped.matches_group(&solved, h.b_comb).unwrap() {
            n_correct_b += 1;
        }
    }

    assert_eq!(
        n_correct_l, n_events,
        "charge-constrained leptons must match 100%"
    );
    let b_eff = (n_correct_b as f64) / (n_events as f64);
    assert!(
        b_eff > 0.70,
        "expected high b-l pairing efficiency (> 70%), got {:.1}%",
        100.0 * b_eff
    );

    // Same-sign leptons rejected when charge constraints enabled; accepted when disabled.
    let (reco_noq, h_noq) = topologies::di_top_dileptonic(false).unwrap();
    let mut ev_ss = EventData::new();
    ev_ss
        .add_combinatoric(h.b_comb, FourVector::from_pt_eta_phi_m(60.0, 0.5, 0.3, 5.0))
        .add_combinatoric(
            h.b_comb,
            FourVector::from_pt_eta_phi_m(55.0, -0.4, -2.5, 5.0),
        )
        .add_combinatoric_with_charge(
            h.l_comb,
            FourVector::from_pt_eta_phi_m(40.0, 0.2, 0.9, 0.1),
            1,
        )
        .add_combinatoric_with_charge(
            h.l_comb,
            FourVector::from_pt_eta_phi_m(35.0, -0.3, -1.9, 0.1),
            1,
        )
        .set_invisible_met(h.inv, Vec3::new(-25.0, 15.0, 0.0));
    assert!(matches!(
        reco.analyze(&ev_ss),
        Err(RjrError::InvalidInput { .. })
    ));
    let solved_noq = reco_noq.analyze(&ev_ss).unwrap();
    assert!(solved_noq.mass(h_noq.tt).unwrap() > 0.0);
}

#[test]
fn end_to_end_di_top_semileptonic() {
    let mut gb = GenTreeBuilder::new_pp("PP", 13_600.0);
    let glab = gb.lab_frame();
    let gtt = gb.add_decay_frame("TT", glab, 460.0).unwrap();
    let gth = gb.add_decay_frame("T_had", gtt, 172.5).unwrap();
    let gbh = gb.add_visible_frame("B_had", gth, 4.8).unwrap();
    let gwh = gb.add_decay_frame("W_had", gth, 80.4).unwrap();
    let gj1 = gb.add_visible_frame("J1", gwh, 1.0).unwrap();
    let gj2 = gb.add_visible_frame("J2", gwh, 1.0).unwrap();

    let gtl = gb.add_decay_frame("T_lep", gtt, 172.5).unwrap();
    let gbl = gb.add_visible_frame("B_lep", gtl, 4.8).unwrap();
    let gwl = gb.add_decay_frame("W_lep", gtl, 80.4).unwrap();
    let glep = gb.add_visible_frame("Lep", gwl, 0.10566).unwrap();
    let gnu = gb.add_invisible_frame("Nu", gwl, 0.0).unwrap();
    let gtree = gb.build().unwrap();

    let (reco, h) = topologies::di_top_semileptonic().unwrap();
    let mut mapping = EventMapping::new();
    mapping
        .map_visible(glep, h.lep)
        .map_combinatoric(
            h.j_comb,
            &[(gbh, h.b_had), (gbl, h.b_lep), (gj1, h.j1), (gj2, h.j2)],
            true,
        )
        .map_invisible(h.inv, &[gnu]);

    let n_events = 80;
    let mut exact_w_and_top_match = 0usize;
    for ev in gtree.generate_batch(n_events, 555).unwrap() {
        let mapped = ev.to_event_data(&mapping).unwrap();
        let solved = reco.analyze(&mapped.event).unwrap();
        let mw = solved.mass(h.w_had).unwrap();
        let mt_had = solved.mass(h.t_had).unwrap();
        assert!(mw.is_finite() && mw > 0.0);
        assert!(mt_had.is_finite() && mt_had > 0.0);
        if mapped
            .matches_group_up_to_swap(&solved, h.j_comb, &[(h.j1, h.j2)])
            .unwrap()
        {
            exact_w_and_top_match += 1;
        }
    }
    let eff = (exact_w_and_top_match as f64) / (n_events as f64);
    assert!(
        eff > 0.85,
        "expected > 85% exact semileptonic jet pairing with truth masses, got {:.1}%",
        100.0 * eff
    );
}

#[test]
fn canonical_higgs_tautau_gluino_4jet_and_isr_reexports() {
    // 1. Higgs -> tau tau without ISR and with ISR.
    let (h_no_isr, hh0) = topologies::higgs_to_tautau(false).unwrap();
    assert!(hh0.cm.is_none() && hh0.isr.is_none());
    let mut ev0 = EventData::new();
    ev0.set_visible(hh0.va, FourVector::from_pt_eta_phi_m(42.0, 0.3, 0.2, 0.5))
        .set_visible(hh0.vb, FourVector::from_pt_eta_phi_m(38.0, -0.4, -2.7, 0.5))
        .set_invisible_met(hh0.inv, Vec3::new(-18.0, 12.0, 0.0));
    let s0 = h_no_isr.analyze(&ev0).unwrap();
    assert!(s0.mass(hh0.h).unwrap() > 0.0);
    let inv0 = s0.four_vector(hh0.ia).unwrap() + s0.four_vector(hh0.ib).unwrap();
    assert!((inv0.px - (-18.0)).abs() < 1e-8);
    assert!((inv0.py - 12.0).abs() < 1e-8);

    let (h_with_isr, hh1) = topologies::higgs_to_tautau(true).unwrap();
    assert!(hh1.cm.is_some() && hh1.isr.is_some());
    let mut ev1 = EventData::new();
    ev1.set_visible(
        hh1.isr.unwrap(),
        FourVector::from_pt_eta_phi_m(110.0, 0.1, 1.4, 15.0),
    )
    .set_visible(hh1.va, FourVector::from_pt_eta_phi_m(55.0, -0.3, -1.2, 0.5))
    .set_visible(hh1.vb, FourVector::from_pt_eta_phi_m(40.0, 0.5, -2.1, 0.5))
    .set_invisible_met(hh1.inv, Vec3::new(-20.0, -55.0, 0.0));
    let s1 = h_with_isr.analyze(&ev1).unwrap();
    assert!(s1.mass(hh1.h).unwrap() > 0.0);
    assert!(s1.mass(hh1.cm.unwrap()).unwrap() > s1.mass(hh1.h).unwrap());

    // 2. Gluino pair 4-jet & 5-jet (exercising SelfAssembling clustering).
    let (g_tree, gh) = topologies::gluino_pair_4jet(100.0).unwrap();
    let jets5 = [
        FourVector::from_pt_eta_phi_m(180.0, 0.4, 0.2, 12.0),
        FourVector::from_pt_eta_phi_m(140.0, 0.1, 0.55, 10.0),
        FourVector::from_pt_eta_phi_m(95.0, -0.2, 0.35, 8.0),
        FourVector::from_pt_eta_phi_m(190.0, -0.5, -2.7, 14.0),
        FourVector::from_pt_eta_phi_m(130.0, 0.3, -2.3, 11.0),
    ];
    let mut ev_g = EventData::new();
    ev_g.set_combinatoric(gh.j_comb, &jets5)
        .set_invisible_met(gh.inv, Vec3::new(-90.0, 60.0, 0.0));
    let sg = g_tree.analyze(&ev_g).unwrap();
    assert!(sg.mass(gh.ga).unwrap() > 100.0);
    assert!((sg.mass(gh.ga).unwrap() - sg.mass(gh.gb).unwrap()).abs() < 1e-6);
    assert!(
        sg.frames().iter().any(|f| f.is_generated),
        "5 jets across two SelfAssembling hemispheres must generate clustered frames"
    );

    // 3. Re-exported ISR trees work identically to LabTree factories.
    let (jl, jl_h) = topologies::jets_leps_isr();
    let (lp, lp_h) = topologies::leps_isr();
    assert_eq!(jl.n_frames(), LabTree::jets_leps_isr().0.n_frames());
    assert_eq!(lp.n_frames(), LabTree::leps_isr().0.n_frames());
    assert_eq!(jl_h.lab, jl.lab_frame());
    assert_eq!(lp_h.lab, lp.lab_frame());
}

#[test]
fn viz_dot_mermaid_summary_and_solved_dot() {
    let (jl_tree, jl_h) = topologies::jets_leps_isr();

    // LabTree::to_dot()
    let dot = jl_tree.to_dot();
    assert!(dot.starts_with("digraph \"LAB\" {"));
    assert!(dot.trim_end().ends_with('}'));
    assert!(dot.contains("cluster_group_"));
    assert!(dot.contains("cluster_jigsaws"));
    assert!(dot.contains("CombSplitSq_ISR"));
    assert!(dot.contains("label=\"nested\""));
    assert!(dot.contains("shape=hexagon")); // SelfAssembling
    assert!(dot.contains("shape=doubleoctagon")); // Lab

    // LabTree::to_mermaid()
    let mmd = jl_tree.to_mermaid();
    assert!(mmd.starts_with("flowchart TD"));
    assert!(mmd.contains("subgraph g"));
    assert!(mmd.contains("subgraph jigsaws"));
    assert!(mmd.contains("CombSplitSq_ISR"));
    assert!(mmd.contains("==>")); // nested execution arrow

    // LabTree::summary()
    let summary = jl_tree.summary();
    assert!(summary.contains("LabTree 'LAB'"));
    assert!(summary.contains("Frames:"));
    assert!(summary.contains("Groups:"));
    assert!(summary.contains("Jigsaws:"));
    assert!(summary.contains("Execution Order:"));
    assert!(summary.contains("CombSplitSq_ISR"));
    assert!(summary.contains("1.1.")); // nested numbering

    // SolvedTree::to_dot() with dynamically generated SelfAssembling leaves.
    let mut ev = EventData::new();
    ev.set_combinatoric(
        jl_h.comb_j,
        &[
            FourVector::from_pt_eta_phi_m(220.0, 0.3, 0.1, 12.0),
            FourVector::from_pt_eta_phi_m(80.0, -0.5, 2.7, 8.0),
            FourVector::from_pt_eta_phi_m(65.0, 0.4, 2.9, 7.0),
            FourVector::from_pt_eta_phi_m(50.0, -0.2, -2.8, 6.0),
        ],
    )
    .set_combinatoric(
        jl_h.comb_l,
        &[
            FourVector::from_pt_eta_phi_m(30.0, 0.2, 2.8, 0.105),
            FourVector::from_pt_eta_phi_m(22.0, -0.4, -2.5, 0.105),
        ],
    )
    .set_invisible_met(jl_h.inv, Vec3::new(-160.0, -30.0, 0.0));
    let solved = jl_tree.analyze(&ev).unwrap();
    let solved_dot = solved.to_dot();
    assert!(solved_dot.starts_with("digraph \"LAB_solved\" {"));
    assert!(solved_dot.trim_end().ends_with('}'));
    assert!(solved_dot.contains("M = "));
    assert!(solved_dot.contains("pT = "));
    assert!(solved_dot.contains("gamma = "));
    assert!(
        solved_dot.contains(", gen]"),
        "expected dynamically assembled SelfAssembling leaves in SolvedTree::to_dot()"
    );
}

#[test]
fn tree_spec_round_trip_and_build_parity() {
    // 1. Round-trip every canonical topology through to_spec() -> build() (and JSON under serde)
    //    and verify bit-for-bit identical solve results!
    let (jl_tree, jl_h) = topologies::jets_leps_isr();
    let spec = jl_tree.to_spec().unwrap();
    #[cfg(feature = "serde")]
    let spec = {
        let json = spec.to_json_pretty().unwrap();
        TreeSpec::from_json_str(&json).unwrap()
    };
    let rebuilt = spec.build().unwrap();
    assert_eq!(rebuilt.n_frames(), jl_tree.n_frames());
    assert_eq!(rebuilt.n_groups(), jl_tree.n_groups());
    assert_eq!(rebuilt.n_jigsaws(), jl_tree.n_jigsaws());
    assert_eq!(
        rebuilt.execution_order().len(),
        jl_tree.execution_order().len()
    );

    let mut ev_orig = EventData::new();
    let jets = [
        FourVector::from_pt_eta_phi_m(210.0, 0.2, 0.1, 10.0),
        FourVector::from_pt_eta_phi_m(70.0, -0.7, 2.8, 8.0),
        FourVector::from_pt_eta_phi_m(45.0, 0.6, -2.6, 6.0),
    ];
    let leps = [
        FourVector::from_pt_eta_phi_m(35.0, -0.3, 2.9, 0.10566),
        FourVector::from_pt_eta_phi_m(20.0, 0.5, -2.4, 0.10566),
    ];
    let met = Vec3::new(-150.0, -35.0, 0.0);
    ev_orig
        .set_combinatoric(jl_h.comb_j, &jets)
        .set_combinatoric(jl_h.comb_l, &leps)
        .set_invisible_met(jl_h.inv, met);

    let mut ev_rebuilt = EventData::new();
    ev_rebuilt
        .set_combinatoric(rebuilt.group_by_name("COMB_J").unwrap(), &jets)
        .set_combinatoric(rebuilt.group_by_name("COMB_L").unwrap(), &leps)
        .set_invisible_met(rebuilt.group_by_name("INV").unwrap(), met);

    let s_orig = jl_tree.analyze(&ev_orig).unwrap();
    let s_rebuilt = rebuilt.analyze(&ev_rebuilt).unwrap();
    for name in ["CM", "S", "ISR", "X2a", "X2b", "X1a", "X1b"] {
        let p1 = s_orig
            .four_vector(jl_tree.frame_by_name(name).unwrap())
            .unwrap();
        let p2 = s_rebuilt
            .four_vector(rebuilt.frame_by_name(name).unwrap())
            .unwrap();
        assert_eq!(
            p1.to_array().map(f64::to_bits),
            p2.to_array().map(f64::to_bits),
            "TreeSpec round-trip mismatch on frame {name}"
        );
    }

    // Round-trip all other canonical topologies cleanly.
    let all_trees = vec![
        topologies::leps_isr().0,
        topologies::pair_production_contraboost(10.0, 15.0)
            .unwrap()
            .0,
        topologies::pair_production_min_masses_sq(0.0, 0.0)
            .unwrap()
            .0,
        topologies::di_top_dileptonic(true).unwrap().0,
        topologies::di_top_semileptonic().unwrap().0,
        topologies::higgs_to_tautau(false).unwrap().0,
        topologies::higgs_to_tautau(true).unwrap().0,
        topologies::gluino_pair_4jet(100.0).unwrap().0,
    ];
    for t in &all_trees {
        let sp = t.to_spec().unwrap();
        #[cfg(feature = "serde")]
        let sp = TreeSpec::from_json_str(&sp.to_json_string().unwrap()).unwrap();
        let rt = LabTree::from_spec(&sp).unwrap();
        assert_eq!(rt.n_frames(), t.n_frames());
        assert_eq!(rt.n_groups(), t.n_groups());
        assert_eq!(rt.n_jigsaws(), t.n_jigsaws());
    }

    // 2. Hand-authored declarative TreeSpec (with out-of-order frames and high-level names).
    let manual_spec = TreeSpec {
        lab: "LAB".to_owned(),
        lab_title: Some("Custom Lab".to_owned()),
        max_combinatoric_trials: Some(1024),
        frames: vec![
            // Child listed before parent X to verify topological insertion!
            FrameSpecEntry {
                name: "Va".to_owned(),
                title: None,
                kind: FrameKind::Visible,
                parent: "Xa".to_owned(),
                min_mass: 0.0,
                charge: Charge::ZERO,
            },
            FrameSpecEntry {
                name: "Ia".to_owned(),
                title: None,
                kind: FrameKind::Invisible,
                parent: "Xa".to_owned(),
                min_mass: 20.0,
                charge: Charge::ZERO,
            },
            FrameSpecEntry {
                name: "Xa".to_owned(),
                title: None,
                kind: FrameKind::Decay,
                parent: "X".to_owned(),
                min_mass: 0.0,
                charge: Charge::ZERO,
            },
            FrameSpecEntry {
                name: "X".to_owned(),
                title: None,
                kind: FrameKind::Decay,
                parent: "LAB".to_owned(),
                min_mass: 0.0,
                charge: Charge::ZERO,
            },
            FrameSpecEntry {
                name: "Xb".to_owned(),
                title: None,
                kind: FrameKind::Decay,
                parent: "X".to_owned(),
                min_mass: 0.0,
                charge: Charge::ZERO,
            },
            FrameSpecEntry {
                name: "Vb".to_owned(),
                title: None,
                kind: FrameKind::Visible,
                parent: "Xb".to_owned(),
                min_mass: 0.0,
                charge: Charge::ZERO,
            },
            FrameSpecEntry {
                name: "Ib".to_owned(),
                title: None,
                kind: FrameKind::Invisible,
                parent: "Xb".to_owned(),
                min_mass: 20.0,
                charge: Charge::ZERO,
            },
        ],
        groups: vec![GroupSpecEntry {
            name: "INV".to_owned(),
            kind: GroupKind::Invisible,
            frames: vec!["Ia".to_owned(), "Ib".to_owned()],
            constraints: Vec::new(),
        }],
        jigsaws: vec![
            JigsawSpecEntry {
                name: "InvM".to_owned(),
                group: "INV".to_owned(),
                kind: JigsawKindSpec::SetMassInv,
                visible_frames: Vec::new(),
                dependency_frames: Vec::new(),
                mass_frames: Vec::new(),
                invisible_frames: Vec::new(),
                comb_frames: Vec::new(),
                object_frames: Vec::new(),
                transverse: false,
                transverse_axis: None,
                comb_charges: Vec::new(),
                object_charges: Vec::new(),
                required_tags: Vec::new(),
                forbidden_tags: Vec::new(),
                search_mode: Default::default(),
            },
            JigsawSpecEntry {
                name: "InvEta".to_owned(),
                group: "INV".to_owned(),
                kind: JigsawKindSpec::SetRapidityInv { axis: None },
                visible_frames: vec![vec!["X".to_owned()]],
                dependency_frames: Vec::new(),
                mass_frames: Vec::new(),
                invisible_frames: Vec::new(),
                comb_frames: Vec::new(),
                object_frames: Vec::new(),
                transverse: false,
                transverse_axis: None,
                comb_charges: Vec::new(),
                object_charges: Vec::new(),
                required_tags: Vec::new(),
                forbidden_tags: Vec::new(),
                search_mode: Default::default(),
            },
            JigsawSpecEntry {
                name: "CB".to_owned(),
                group: "INV".to_owned(),
                kind: JigsawKindSpec::ContraBoostInv,
                visible_frames: vec![vec!["Va".to_owned()], vec!["Vb".to_owned()]],
                dependency_frames: Vec::new(),
                mass_frames: Vec::new(),
                invisible_frames: vec![vec!["Ia".to_owned()], vec!["Ib".to_owned()]],
                comb_frames: Vec::new(),
                object_frames: Vec::new(),
                transverse: false,
                transverse_axis: None,
                comb_charges: Vec::new(),
                object_charges: Vec::new(),
                required_tags: Vec::new(),
                forbidden_tags: Vec::new(),
                search_mode: Default::default(),
            },
        ],
    };
    let built_manual = manual_spec.build().unwrap();
    assert_eq!(built_manual.max_combinatoric_trials(), 1024);
    assert_eq!(
        built_manual
            .frame(built_manual.lab_frame())
            .unwrap()
            .title(),
        "Custom Lab"
    );

    // 3. Error cases: custom jigsaw rejected by to_spec(); unknown parent rejected by build().
    #[derive(Debug)]
    struct DummyMetric;
    impl CombinatoricMetric for DummyMetric {
        fn n_partitions(&self) -> usize {
            2
        }
        fn n_objects(&self) -> usize {
            2
        }
        fn evaluate(&self, ctx: &CombinatoricRuleContext<'_>) -> Option<f64> {
            Some(ctx.object(0)?.m2() + ctx.object(1)?.m2())
        }
    }
    let mut bc = TreeBuilder::new("LAB");
    let lc = bc.lab_frame();
    let cmc = bc.add_decay_frame("CM", lc).unwrap();
    let a = bc.add_visible_frame("A", cmc).unwrap();
    let b = bc.add_visible_frame("B", cmc).unwrap();
    let g = bc.add_combinatoric_group("G");
    bc.add_frame_to_group(g, a).unwrap();
    bc.set_min_elements(g, a, 1, false).unwrap();
    bc.add_frame_to_group(g, b).unwrap();
    bc.set_min_elements(g, b, 1, false).unwrap();
    let j = bc
        .add_combinatoric_jigsaw("Custom", g, DummyMetric)
        .unwrap();
    bc.add_comb_frame(j, a, 0).unwrap();
    bc.add_comb_frame(j, b, 1).unwrap();
    bc.add_object_frame(j, a, 0).unwrap();
    bc.add_object_frame(j, b, 1).unwrap();
    let custom_tree = bc.build().unwrap();
    assert!(matches!(
        custom_tree.to_spec(),
        Err(RjrError::InvalidConfiguration { .. })
    ));

    // Duplicate frame constraint spec & unknown parent test.
    let bad_spec = TreeSpec {
        lab: "LAB".to_owned(),
        lab_title: None,
        max_combinatoric_trials: None,
        frames: vec![FrameSpecEntry {
            name: "Orphan".to_owned(),
            title: None,
            kind: FrameKind::Visible,
            parent: "MissingParent".to_owned(),
            min_mass: 0.0,
            charge: Charge::ZERO,
        }],
        groups: vec![GroupSpecEntry {
            name: "G".to_owned(),
            kind: GroupKind::Combinatoric,
            frames: vec!["Orphan".to_owned()],
            constraints: vec![FrameConstraintSpec {
                frame: "Orphan".to_owned(),
                min_elements: 1,
                exclusive: true,
            }],
        }],
        jigsaws: Vec::new(),
    };
    assert!(matches!(
        bad_spec.build(),
        Err(RjrError::InvalidTopology { .. })
    ));

    // Also verify phi range constant is finite & used cleanly.
    let mut rng = SeededRng::new(1);
    let phi = rng.uniform(-PI, PI);
    assert!((-PI..PI).contains(&phi));
}
