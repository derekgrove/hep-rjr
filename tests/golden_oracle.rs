//! Deterministic offline integration tests against all 31 curated golden events
//! in `tests/fixtures/golden_events.json` (`schema: "hep-rjr.golden.v1"`).
//!
//! Uses Rust's exact stdlib `str::parse::<f64>()` to avoid `serde_json` 1-ULP decimal
//! parsing drift on 17-digit exact-Cartesian `RestFrames` reference vectors.

use hep_rjr::isr::{
    frame_idx, jets_leps_isr, leps_isr, solve_traced, solve_with_override, CandidateOverride,
    EventInput, FrameNodeKind, TraceOptions, TRACE_SCHEMA_VERSION,
};
use hep_rjr::lorentz::{FourVector, Vec3};

const GOLDEN_JSON: &str = include_str!("fixtures/golden_events.json");

/// Minimal exact JSON parser using `str::parse::<f64>()` for bit-exact float parsing.
enum ExactJson {
    Null,
    Bool(bool),
    Str(String),
    Num(f64),
    Arr(Vec<ExactJson>),
    Obj(Vec<(String, ExactJson)>),
}

impl ExactJson {
    fn parse(src: &str) -> Self {
        fn skip_ws(b: &[u8], i: &mut usize) {
            while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
                *i += 1;
            }
        }
        fn parse_str(b: &[u8], i: &mut usize) -> String {
            *i += 1; // opening '"'
            let mut out = String::new();
            while *i < b.len() && b[*i] != b'"' {
                if b[*i] == b'\\' {
                    *i += 1;
                    if *i < b.len() {
                        out.push(b[*i] as char);
                        *i += 1;
                    }
                } else {
                    let start = *i;
                    while *i < b.len() && b[*i] != b'"' && b[*i] != b'\\' {
                        *i += 1;
                    }
                    out.push_str(std::str::from_utf8(&b[start..*i]).unwrap());
                }
            }
            *i += 1; // closing '"'
            out
        }
        fn parse_val(b: &[u8], i: &mut usize) -> ExactJson {
            skip_ws(b, i);
            match b[*i] {
                b'"' => ExactJson::Str(parse_str(b, i)),
                b'[' => {
                    *i += 1;
                    let mut v = Vec::new();
                    skip_ws(b, i);
                    if b[*i] == b']' {
                        *i += 1;
                        return ExactJson::Arr(v);
                    }
                    loop {
                        v.push(parse_val(b, i));
                        skip_ws(b, i);
                        if b[*i] == b',' {
                            *i += 1;
                        } else {
                            *i += 1; // ']'
                            break;
                        }
                    }
                    ExactJson::Arr(v)
                }
                b'{' => {
                    *i += 1;
                    let mut m = Vec::new();
                    skip_ws(b, i);
                    if b[*i] == b'}' {
                        *i += 1;
                        return ExactJson::Obj(m);
                    }
                    loop {
                        skip_ws(b, i);
                        let k = parse_str(b, i);
                        skip_ws(b, i);
                        *i += 1; // ':'
                        let val = parse_val(b, i);
                        m.push((k, val));
                        skip_ws(b, i);
                        if b[*i] == b',' {
                            *i += 1;
                        } else {
                            *i += 1; // '}'
                            break;
                        }
                    }
                    ExactJson::Obj(m)
                }
                b'-' | b'0'..=b'9' => {
                    let start = *i;
                    while *i < b.len()
                        && matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                    {
                        *i += 1;
                    }
                    let s = std::str::from_utf8(&b[start..*i]).unwrap();
                    ExactJson::Num(s.parse::<f64>().unwrap())
                }
                b't' => {
                    *i += 4;
                    ExactJson::Bool(true)
                }
                b'f' => {
                    *i += 5;
                    ExactJson::Bool(false)
                }
                b'n' => {
                    *i += 4;
                    ExactJson::Null
                }
                other => panic!("unexpected JSON byte: {}", other as char),
            }
        }
        let mut i = 0;
        parse_val(src.as_bytes(), &mut i)
    }

    fn get(&self, key: &str) -> Option<&ExactJson> {
        let ExactJson::Obj(entries) = self else {
            return None;
        };
        entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn field(&self, key: &str) -> &ExactJson {
        self.get(key)
            .unwrap_or_else(|| panic!("missing field `{key}`"))
    }

    fn is_null(&self) -> bool {
        matches!(self, ExactJson::Null)
    }

    fn as_str(&self) -> &str {
        let ExactJson::Str(s) = self else {
            panic!("expected string");
        };
        s
    }

    fn as_bool(&self) -> bool {
        let ExactJson::Bool(b) = self else {
            panic!("expected bool");
        };
        *b
    }

    fn as_f64(&self) -> f64 {
        let ExactJson::Num(x) = self else {
            panic!("expected number");
        };
        *x
    }

    fn as_usize(&self) -> usize {
        self.as_f64() as usize
    }

    fn as_arr(&self) -> &[ExactJson] {
        let ExactJson::Arr(v) = self else {
            panic!("expected array");
        };
        v
    }

    fn as_usize_vec(&self) -> Vec<usize> {
        self.as_arr().iter().map(ExactJson::as_usize).collect()
    }

    fn as_vec3(&self) -> [f64; 3] {
        let v = self.as_arr();
        [v[0].as_f64(), v[1].as_f64(), v[2].as_f64()]
    }

    fn as_v4_vec(&self) -> Vec<[f64; 4]> {
        self.as_arr()
            .iter()
            .map(|r| {
                let c = r.as_arr();
                [c[0].as_f64(), c[1].as_f64(), c[2].as_f64(), c[3].as_f64()]
            })
            .collect()
    }
}

fn parse_golden_input(ev: &ExactJson) -> (EventInput, bool) {
    let repr = ev.field("input_repr").as_str();
    if repr == "cartesian" {
        let jets: Vec<FourVector> = ev
            .field("jets_xyze")
            .as_v4_vec()
            .into_iter()
            .map(FourVector::from_array)
            .collect();
        let leptons: Vec<FourVector> = ev
            .field("leptons_xyze")
            .as_v4_vec()
            .into_iter()
            .map(FourVector::from_array)
            .collect();
        let met = Vec3::from_array(ev.field("met_xyz").as_vec3());
        let btags = ev
            .get("jet_btag_med")
            .map(|a| a.as_arr().iter().map(ExactJson::as_bool).collect())
            .unwrap_or_default();
        (
            EventInput::with_btags(jets, btags, leptons, met).unwrap(),
            true,
        )
    } else {
        let jet_arr = ev.field("jets").as_arr();
        let lep_arr = ev.field("leptons").as_arr();
        let mut jets = Vec::with_capacity(jet_arr.len());
        let mut btags = Vec::with_capacity(jet_arr.len());
        for j in jet_arr {
            jets.push(FourVector::from_pt_eta_phi_m(
                j.field("pt").as_f64(),
                j.field("eta").as_f64(),
                j.field("phi").as_f64(),
                j.field("m").as_f64(),
            ));
            let is_b = j
                .get("btag_med")
                .map(ExactJson::as_bool)
                .unwrap_or_else(|| j.get("btag_id").map(|v| v.as_f64() >= 3.0).unwrap_or(false));
            btags.push(is_b);
        }
        let leptons: Vec<FourVector> = lep_arr
            .iter()
            .map(|l| {
                FourVector::from_pt_eta_phi_m(
                    l.field("pt").as_f64(),
                    l.field("eta").as_f64(),
                    l.field("phi").as_f64(),
                    l.field("m").as_f64(),
                )
            })
            .collect();
        let m = ev.field("met");
        let met = Vec3::from_pt_phi(m.field("pt").as_f64(), m.field("phi").as_f64());
        (
            EventInput::with_btags(jets, btags, leptons, met).unwrap(),
            false,
        )
    }
}

#[test]
fn golden_t0_all_31_events_exact() {
    let doc = ExactJson::parse(GOLDEN_JSON);
    assert_eq!(doc.field("schema").as_str(), "hep-rjr.golden.v1");
    let prov = doc.field("provenance");
    assert_eq!(prov.field("oracle").as_str(), "RestFrames v1.0.0");
    assert_eq!(prov.field("root_version").as_str(), "6.38.04");
    assert_eq!(prov.field("cartesian_events").as_usize(), 12);
    assert_eq!(prov.field("cylindrical_events").as_usize(), 19);
    assert_eq!(prov.field("total_events").as_usize(), 31);
    assert!(!prov.field("floating_point_note").as_str().is_empty());
    let events = doc.field("events").as_arr();
    assert_eq!(events.len(), 31);

    let mut solver = jets_leps_isr::JetsLepsIsrSolver::new();
    let mut n_cart = 0usize;
    let mut n_cyl = 0usize;
    let mut n_lephad = 0usize;
    let mut max_cart_alg_err = 0.0_f64;
    let mut max_cart_ang_err = 0.0_f64;
    let mut max_cyl_err = 0.0_f64;
    let mut max_cyl_rel_err = 0.0_f64;

    for ev in events {
        let id = ev.field("id").as_str();
        let (input, is_cart) = parse_golden_input(ev);
        let out = solver.solve(&input).expect("solve golden t=0");
        let r = ev.field("ref_t0");

        assert_eq!(
            out.index_jet_isr,
            r.field("index_jet_ISR").as_usize_vec(),
            "{id} jet_ISR"
        );
        assert_eq!(
            out.index_jet_s,
            r.field("index_jet_S").as_usize_vec(),
            "{id} jet_S"
        );
        assert_eq!(
            out.index_lep_s,
            r.field("index_lep_S").as_usize_vec(),
            "{id} lep_S"
        );
        assert_eq!(
            out.n_jet_isr,
            r.field("Njet_ISR").as_usize(),
            "{id} Njet_ISR"
        );
        assert_eq!(out.n_jet_s, r.field("Njet_S").as_usize(), "{id} Njet_S");
        assert_eq!(out.n_lep_s, r.field("Nlep_S").as_usize(), "{id} Nlep_S");
        assert_eq!(
            out.lead_sjet_pt45,
            r.field("leadSjet_Pt45").as_bool(),
            "{id} leadSjet_Pt45"
        );

        let want_ja = r.field("index_jet_a").as_usize_vec();
        let want_jb = r.field("index_jet_b").as_usize_vec();
        let want_la = r.field("index_lep_a").as_usize_vec();
        let want_lb = r.field("index_lep_b").as_usize_vec();
        let raw_mass_gap = ev
            .field("diagnostics")
            .field("raw_abs_ma_minus_mb")
            .as_f64();
        let exact_ab_swap = out.index_jet_a == want_jb
            && out.index_jet_b == want_ja
            && out.index_lep_a == want_lb
            && out.index_lep_b == want_la;

        if is_cart || raw_mass_gap >= 1e-5 {
            assert_eq!(out.index_jet_a, want_ja, "{id} jet_a");
            assert_eq!(out.index_jet_b, want_jb, "{id} jet_b");
            assert_eq!(out.index_lep_a, want_la, "{id} lep_a");
            assert_eq!(out.index_lep_b, want_lb, "{id} lep_b");
            assert_eq!(out.n_jet_a, r.field("Njet_a").as_usize(), "{id} Njet_a");
            assert_eq!(out.n_jet_b, r.field("Njet_b").as_usize(), "{id} Njet_b");
            assert_eq!(out.n_lep_a, r.field("Nlep_a").as_usize(), "{id} Nlep_a");
            assert_eq!(out.n_lep_b, r.field("Nlep_b").as_usize(), "{id} Nlep_b");
        } else {
            assert!(
                (out.index_jet_a == want_ja && out.index_lep_a == want_la) || exact_ab_swap,
                "{id}: unexpected cylindrical tie partition mismatch"
            );
        }

        if !is_cart {
            assert_eq!(
                out.n_bjet_isr,
                r.field("Nbjet_ISR").as_usize(),
                "{id} Nbjet_ISR"
            );
            assert_eq!(out.n_bjet_s, r.field("Nbjet_S").as_usize(), "{id} Nbjet_S");
            if !exact_ab_swap {
                assert_eq!(out.n_bjet_a, r.field("Nbjet_a").as_usize(), "{id} Nbjet_a");
                assert_eq!(out.n_bjet_b, r.field("Nbjet_b").as_usize(), "{id} Nbjet_b");
            }
        }

        // Exact algebraic observables (0 ULP on all 12 Cartesian C++ RestFrames oracles).
        let alg_checks = [
            ("PTCM", out.pt_cm, r.field("PTCM").as_f64()),
            ("PzCM", out.pz_cm, r.field("PzCM").as_f64()),
            ("PTISR", out.pt_isr, r.field("PTISR").as_f64()),
            ("RISR", out.r_isr, r.field("RISR").as_f64()),
            ("Mperp", out.m_perp, r.field("Mperp").as_f64()),
            ("gammaT", out.gamma_t, r.field("gammaT").as_f64()),
        ];
        for (name, got, want) in alg_checks {
            let err = (got - want).abs();
            let rel = err / want.abs().max(1.0);
            if is_cart {
                max_cart_alg_err = max_cart_alg_err.max(err);
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{id} (cartesian) {name} expected 0 ULP: got={got:.17e} want={want:.17e}"
                );
            } else {
                max_cyl_err = max_cyl_err.max(err);
                max_cyl_rel_err = max_cyl_rel_err.max(rel);
                assert!(
                    err <= 1e-7,
                    "{id} (cyl) {name}: got={got:.17e} want={want:.17e} err={err:.3e}"
                );
            }
        }

        // Angular observables (vendored libm acos/atan2 vs glibc: <= 1e-15 on Cartesian).
        for (name, got, want) in [
            ("dphiCMI", out.dphi_cm_i, r.field("dphiCMI").as_f64()),
            ("dphiMET_V", out.dphi_met_v, r.field("dphiMET_V").as_f64()),
        ] {
            let err = (got - want).abs();
            let rel = err / want.abs().max(1.0);
            if is_cart {
                max_cart_ang_err = max_cart_ang_err.max(err);
                assert!(
                    err <= 1e-14,
                    "{id} (cartesian) {name}: got={got:.17e} want={want:.17e} err={err:.3e}"
                );
            } else {
                max_cyl_err = max_cyl_err.max(err);
                max_cyl_rel_err = max_cyl_rel_err.max(rel);
                assert!(
                    err <= 1e-7,
                    "{id} (cyl) {name}: got={got:.17e} want={want:.17e} err={err:.3e}"
                );
            }
        }

        if let Some(lr) = r.get("lephad_E_ratio") {
            n_lephad += 1;
            let want = lr.as_f64();
            let err = (out.lephad_e_ratio - want).abs();
            if is_cart {
                assert_eq!(
                    out.lephad_e_ratio.to_bits(),
                    want.to_bits(),
                    "{id} lephad_E_ratio"
                );
            } else {
                assert!(err <= 1e-12, "{id} lephad_E_ratio err={err:.3e}");
            }
        }

        // Verify all extended t=0 outputs are finite and physically self-consistent.
        assert!(out.m_cm.is_finite() && out.m_cm > 0.0, "{id} m_cm");
        assert!(out.m_s.is_finite() && out.m_s >= 0.0, "{id} m_s");
        assert!(
            out.m_x2a.is_finite() && out.m_x2b.is_finite(),
            "{id} m_x2a/b"
        );
        assert!(
            out.m_va >= out.m_vb - 1e-9,
            "{id} BSideIsA ordering m_va >= m_vb"
        );
        assert!(
            out.cos_cm.is_finite() && out.cos_s.is_finite(),
            "{id} cos_cm/s"
        );
        assert!(
            out.m_s_perp_cm0.is_finite() && out.m_s_cm0.is_finite(),
            "{id} cm0"
        );

        if is_cart {
            n_cart += 1;
        } else {
            n_cyl += 1;
        }
    }

    assert_eq!(n_cart, 12);
    assert_eq!(n_cyl, 19);
    assert!(n_lephad >= 25);
    eprintln!(
        "[golden_oracle t=0] {n_cart} cartesian (0 ULP alg={max_cart_alg_err:.3e}, max ang={max_cart_ang_err:.3e}) + {n_cyl} cylindrical ({n_lephad} lephad_E_ratio checked, max abs={max_cyl_err:.3e}, max rel={max_cyl_rel_err:.3e}): ALL PASSED"
    );
}

#[test]
fn golden_t1_lep_all_19_cylindrical_events() {
    let doc = ExactJson::parse(GOLDEN_JSON);
    let events = doc.field("events").as_arr();
    let mut solver = leps_isr::LepsIsrSolver::new();

    let mut tested = 0usize;
    let mut tie_flips = 0usize;
    let mut max_macro_err = 0.0_f64;
    let mut max_all_err = 0.0_f64;

    for ev in events {
        let Some(r) = ev.get("ref_t1_lep").filter(|v| !v.is_null()) else {
            continue;
        };
        let id = ev.field("id").as_str();
        let (input, _) = parse_golden_input(ev);
        let out = solver.solve(&input).expect("solve golden t=1 Leps_ISR");

        let want_a = r.field("index_lep_a_LEP").as_usize_vec();
        let want_b = r.field("index_lep_b_LEP").as_usize_vec();
        let is_ab_swap = out.index_lep_a == want_b && out.index_lep_b == want_a;
        let same_flavor_dilep =
            input.leptons.len() == 2 && (input.leptons[0].m() - input.leptons[1].m()).abs() < 1e-6;

        if out.index_lep_a != want_a || out.index_lep_b != want_b {
            assert!(
                is_ab_swap && same_flavor_dilep,
                "{id}: unexpected t=1 index mismatch got a={:?} b={:?} want a={:?} b={:?}",
                out.index_lep_a,
                out.index_lep_b,
                want_a,
                want_b
            );
            tie_flips += 1;
        }
        assert_eq!(
            out.n_lep_a,
            r.field("Nlep_a_LEP").as_usize(),
            "{id} Nlep_a_LEP"
        );
        assert_eq!(
            out.n_lep_b,
            r.field("Nlep_b_LEP").as_usize(),
            "{id} Nlep_b_LEP"
        );

        for (name, got, want) in [
            ("PTISR_LEP", out.pt_isr, r.field("PTISR_LEP").as_f64()),
            ("RISR_LEP", out.r_isr, r.field("RISR_LEP").as_f64()),
            ("Mperp_LEP", out.m_perp, r.field("Mperp_LEP").as_f64()),
            ("gammaT_LEP", out.gamma_t, r.field("gammaT_LEP").as_f64()),
            ("PTCM_LEP", out.pt_cm, r.field("PTCM_LEP").as_f64()),
            ("PzCM_LEP", out.pz_cm, r.field("PzCM_LEP").as_f64()),
            (
                "dphiCMI_LEP",
                out.dphi_cm_i,
                r.field("dphiCMI_LEP").as_f64(),
            ),
            (
                "dphiMET_V_LEP",
                out.dphi_met_v,
                r.field("dphiMET_V_LEP").as_f64(),
            ),
            ("MS_LEP", out.m_s, r.field("MS_LEP").as_f64()),
            ("MQV_LEP", out.m_qv, r.field("MQV_LEP").as_f64()),
            ("gammaV_LEP", out.gamma_v, r.field("gammaV_LEP").as_f64()),
            ("Mperp0_LEP", out.m_perp0, r.field("Mperp0_LEP").as_f64()),
            ("gammaT0_LEP", out.gamma_t0, r.field("gammaT0_LEP").as_f64()),
        ] {
            let err = (got - want).abs();
            max_macro_err = max_macro_err.max(err);
            max_all_err = max_all_err.max(err);
            assert!(
                err <= 1e-6_f64.max(1e-7 * want.abs()),
                "{id} {name}: got={got:.15e} want={want:.15e} err={err:.3e}"
            );
        }

        if !is_ab_swap {
            for (name, got, want, tol) in [
                ("MPa_LEP", out.m_pa, r.field("MPa_LEP").as_f64(), 1e-6_f64),
                ("MPb_LEP", out.m_pb, r.field("MPb_LEP").as_f64(), 1e-6_f64),
                ("MVa_LEP", out.m_va, r.field("MVa_LEP").as_f64(), 1e-5_f64),
                ("MVb_LEP", out.m_vb, r.field("MVb_LEP").as_f64(), 1e-5_f64),
                (
                    "MaRatio_LEP",
                    out.m_a_ratio,
                    r.field("MaRatio_LEP").as_f64(),
                    1e-6_f64,
                ),
                (
                    "MbRatio_LEP",
                    out.m_b_ratio,
                    r.field("MbRatio_LEP").as_f64(),
                    1e-6_f64,
                ),
            ] {
                let err = (got - want).abs();
                max_all_err = max_all_err.max(err);
                assert!(
                    err <= tol.max(1e-6 * want.abs()),
                    "{id} {name}: got={got:.15e} want={want:.15e} err={err:.3e}"
                );
            }
        }
        tested += 1;
    }

    assert_eq!(tested, 19);
    eprintln!(
        "[golden_oracle t=1 Leps_ISR] {tested} real CMS events ({tie_flips} same-flavor 2L tie flips): max macro err={max_macro_err:.3e}, max all err={max_all_err:.3e}"
    );
}

#[test]
fn golden_five_phase_trace_lca_and_overrides() {
    let doc = ExactJson::parse(GOLDEN_JSON);
    let events = doc.field("events").as_arr();

    let mut overrides_tested = 0usize;
    let mut assembled_decay_events = 0usize;

    for ev in events {
        let id = ev.field("id").as_str();
        let (input, _) = parse_golden_input(ev);
        let fast = jets_leps_isr::solve(&input).unwrap();

        let opts = TraceOptions::new().with_inner_trials(input.jets.len() <= 5);
        let trace = solve_traced(&input, opts).unwrap();

        // Schema & Phase 4 bit-exact equality with fast solver.
        assert_eq!(trace.schema, TRACE_SCHEMA_VERSION);
        assert_eq!(trace.phase4_observables.output, fast, "{id} trace vs fast");

        // Phase 0 input counts.
        assert_eq!(trace.phase0_inputs.jets.len(), input.jets.len());
        assert_eq!(trace.phase0_inputs.leptons.len(), input.leptons.len());

        // Phase 1 search-space invariants.
        let p1 = &trace.phase1_search;
        assert!(!p1.is_overridden);
        assert_eq!(p1.total_isr_candidates, (1usize << input.jets.len()) - 1);
        assert_eq!(p1.candidates.len(), p1.total_isr_candidates);
        assert!(p1.candidates[0].is_winner, "{id} rank 0 must be winner");
        assert_eq!(p1.candidates[0].delta_outer_from_winner, 0.0);
        assert_eq!(p1.candidates[0].isr_mask, p1.winner_isr_mask);
        for (rank, cand) in p1.candidates.iter().enumerate() {
            assert_eq!(cand.rank, rank);
            assert!(cand.delta_outer_from_winner >= 0.0);
        }
        for w in p1.candidates.windows(2) {
            assert!(w[0].outer_metric <= w[1].outer_metric);
        }

        // Phase 3 frame-tree LCA & conservation invariants.
        let tree = &trace.phase3_frame_tree;
        assert_eq!(tree.display_order.len(), tree.nodes.len());
        for node in &tree.nodes {
            let p_lab = tree.four_vector_in(node.id, frame_idx::LAB).unwrap();
            assert_eq!(p_lab, node.p_in_lab, "{id} node {} lab cache", node.name);
        }
        // Rest-frame check for every massive decay frame.
        for f in [frame_idx::CM, frame_idx::S, frame_idx::X2A, frame_idx::X2B] {
            if tree.nodes[f].p_in_production_frame.m() > 1e-4 {
                let p_self = tree.four_vector_in(f, f).unwrap();
                assert!(
                    p_self.p() < 1e-9,
                    "{id} frame {} rest-frame |p|={}",
                    tree.nodes[f].name,
                    p_self.p()
                );
            }
        }
        // Momentum & energy conservation in S: X2a + X2b == S(S).
        let x2a_s = tree.four_vector_in(frame_idx::X2A, frame_idx::S).unwrap();
        let x2b_s = tree.four_vector_in(frame_idx::X2B, frame_idx::S).unwrap();
        let s_s = tree.four_vector_in(frame_idx::S, frame_idx::S).unwrap();
        assert!(
            (x2a_s.vect() + x2b_s.vect()).mag() < 1e-8,
            "{id} X2a+X2b spatial sum in S"
        );
        assert!(
            ((x2a_s.e + x2b_s.e) - s_s.e).abs() < 1e-8,
            "{id} X2a+X2b energy sum in S"
        );
        // Conservation in CM: S + ISR == CM(CM).
        let s_cm = tree.four_vector_in(frame_idx::S, frame_idx::CM).unwrap();
        let isr_cm = tree.four_vector_in(frame_idx::ISR, frame_idx::CM).unwrap();
        assert!(
            (s_cm.vect() + isr_cm.vect()).mag() < 1e-8,
            "{id} S+ISR spatial sum in CM"
        );

        let has_decay = tree
            .nodes
            .iter()
            .any(|n| n.kind == FrameNodeKind::AssembledDecay);
        if has_decay {
            assembled_decay_events += 1;
        }
        if fast.n_jet_a >= 3 || fast.n_jet_b >= 3 || fast.n_lep_a >= 3 || fast.n_lep_b >= 3 {
            assert!(
                has_decay,
                "{id}: hemisphere with >=3 objects must produce AssembledDecay node"
            );
        }

        // CandidateOverride to runner-up for every event with >= 2 ISR candidates.
        if p1.candidates.len() >= 2 {
            let runner_up = &p1.candidates[1];
            let alt = solve_with_override(
                &input,
                CandidateOverride {
                    isr_mask: runner_up.isr_mask,
                    lep_mask: runner_up.best_lep_mask,
                    sjet_mask: runner_up.best_sjet_mask,
                },
                TraceOptions::new().with_max_outer_candidates(Some(5)),
            )
            .unwrap();
            assert!(alt.phase1_search.is_overridden);
            assert_eq!(alt.phase1_search.selected_isr_mask, runner_up.isr_mask);
            assert!(runner_up.outer_metric >= p1.winner_outer_metric);
            assert_ne!(
                alt.phase4_observables.output.index_jet_isr, fast.index_jet_isr,
                "{id} override to runner-up must change ISR jet set"
            );
            overrides_tested += 1;
        }

        #[cfg(feature = "serde")]
        if id == "cyl_01_2j_3l" || id == "cart_09_5j_2l" {
            let json = trace.to_json_string().unwrap();
            assert!(json.contains("\"schema\":\"hep-rjr.trace.v1\""));
            let back: hep_rjr::isr::EventTrace = serde_json::from_str(&json).unwrap();
            assert_eq!(back.schema, TRACE_SCHEMA_VERSION);
            assert_eq!(
                back.phase4_observables.output.index_jet_isr,
                fast.index_jet_isr
            );
            assert_eq!(
                back.phase3_frame_tree.nodes.len(),
                trace.phase3_frame_tree.nodes.len()
            );
        }
    }

    assert!(overrides_tested >= 25);
    assert!(assembled_decay_events >= 5);
    eprintln!(
        "[golden_oracle trace/override] 31/31 events verified ({overrides_tested} runner-up overrides, {assembled_decay_events} SelfAssembling N>=3 events)"
    );
}
