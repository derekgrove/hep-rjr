//! Hardening, zero-allocation, bounded-work, deterministic-batch, override-bookkeeping,
//! and bit-exact JSON round-trip integration tests for Layer 2 (`hep_rjr::isr`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use hep_rjr::isr::{
    jets_leps_isr, leps_isr, solve_traced, solve_with_override, CandidateOverride, EventInput,
    JetsLepsIsrOutput, JetsLepsIsrSolver, LepsIsrOutput, LepsIsrSolver, ObjectSide, TraceOptions,
    DEFAULT_MAX_TRIALS,
};
use hep_rjr::lorentz::{FourVector, Vec3};
use hep_rjr::RjrError;

// ============================================================================
// Thread-local counting global allocator (isolates allocations per test thread)
// ============================================================================

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOC_COUNT.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOC_COUNT.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let res = f();
    COUNTING.with(|c| c.set(false));
    let n = ALLOC_COUNT.with(Cell::get);
    (res, n)
}

fn sample_event(nj: usize, nl: usize, seed: usize) -> EventInput {
    let jets: Vec<FourVector> = (0..nj)
        .map(|i| {
            let pt = 260.0 / (1.0 + 0.45 * (i as f64)) + (seed % 7) as f64;
            let eta = if i % 2 == 0 { 0.35 } else { -0.55 } * (1.0 + 0.12 * (i as f64));
            let phi = if i == 0 {
                0.15 + 0.01 * (seed as f64)
            } else if i % 2 == 1 {
                -2.6 + 0.14 * (i as f64)
            } else {
                2.5 - 0.13 * (i as f64)
            };
            FourVector::from_pt_eta_phi_m(pt, eta, phi, 0.11 * pt)
        })
        .collect();
    let btags: Vec<bool> = (0..nj).map(|i| i % 3 == 1).collect();
    let leptons: Vec<FourVector> = (0..nl)
        .map(|i| {
            FourVector::from_pt_eta_phi_m(
                38.0 - 4.5 * (i as f64),
                -0.3 + 0.28 * (i as f64),
                2.3 - 0.42 * (i as f64),
                if i % 2 == 0 { 0.105658 } else { 0.000511 },
            )
        })
        .collect();
    let met = Vec3::from_pt_phi(220.0 + 12.0 * (nj as f64), -2.9);
    EventInput::with_btags(jets, btags, leptons, met).unwrap()
}

// ============================================================================
// 1. Counting allocator: literally 0 heap allocations on warmed solve_ref_into
// ============================================================================

#[test]
fn zero_alloc_warmed_jets_leps_isr_and_leps_isr() {
    // Sanity-check that our counting allocator actually detects heap allocations.
    let (v, probe_allocs) = count_allocs(|| {
        let mut v = Vec::with_capacity(64);
        v.push(42u8);
        v
    });
    assert_eq!(v.len(), 1);
    assert!(
        probe_allocs >= 1,
        "counting allocator must detect a real heap allocation"
    );

    // ---- JetsLeps_ISR (t = 0) across varied multiplicities including SelfAssembling >= 3 ----
    let warm_t0 = sample_event(8, 4, 0);
    let t0_events = [
        sample_event(1, 1, 1),
        sample_event(2, 0, 2),
        sample_event(3, 2, 3),
        sample_event(5, 3, 4),
        sample_event(7, 2, 5),
        sample_event(8, 4, 6),
    ];

    let mut t0_solver = JetsLepsIsrSolver::new();
    let mut t0_out = JetsLepsIsrOutput::with_capacity(8, 4);
    // Warm up with largest multiplicity (8 jets + 4 leptons -> SelfAssembling N >= 3).
    t0_solver
        .solve_ref_into(warm_t0.as_ref(), &mut t0_out)
        .unwrap();
    // Also warm up a second 8-jet 4-lepton event where different hemispheres reach N >= 3.
    t0_solver
        .solve_ref_into(t0_events.last().unwrap().as_ref(), &mut t0_out)
        .unwrap();

    for (idx, ev) in t0_events.iter().enumerate() {
        let expected = jets_leps_isr::solve(ev).unwrap();
        let (res, allocs) = count_allocs(|| t0_solver.solve_ref_into(ev.as_ref(), &mut t0_out));
        res.unwrap();
        assert_eq!(
            allocs, 0,
            "warmed JetsLepsIsrSolver::solve_ref_into made {allocs} heap allocations on case {idx} ({}j, {}l)",
            ev.jets.len(),
            ev.leptons.len()
        );
        assert_eq!(t0_out, expected, "solve_ref_into parity on case {idx}");
    }

    // ---- Leps_ISR (t = 1) across varied multiplicities including SelfAssembling >= 3 ----
    let warm_t1 = sample_event(4, 6, 10);
    let t1_events = [
        sample_event(1, 2, 11),
        sample_event(2, 3, 12),
        sample_event(3, 4, 13),
        sample_event(4, 5, 14),
        sample_event(4, 6, 15),
    ];

    let mut t1_solver = LepsIsrSolver::new();
    let mut t1_out = LepsIsrOutput::with_capacity(6);
    t1_solver
        .solve_ref_into(warm_t1.as_ref(), &mut t1_out)
        .unwrap();
    t1_solver
        .solve_ref_into(t1_events.last().unwrap().as_ref(), &mut t1_out)
        .unwrap();

    for (idx, ev) in t1_events.iter().enumerate() {
        let expected = leps_isr::solve(ev).unwrap();
        let (res, allocs) = count_allocs(|| t1_solver.solve_ref_into(ev.as_ref(), &mut t1_out));
        res.unwrap();
        assert_eq!(
            allocs, 0,
            "warmed LepsIsrSolver::solve_ref_into made {allocs} heap allocations on case {idx} ({}j, {}l)",
            ev.jets.len(),
            ev.leptons.len()
        );
        assert_eq!(t1_out, expected, "solve_ref_into parity on case {idx}");
    }

    // Also verify solver.reserve() + with_capacity() achieves 0 allocations from the VERY FIRST solve!
    let mut fresh_t0 = JetsLepsIsrSolver::new();
    fresh_t0.reserve(8, 4);
    let mut fresh_t0_out = JetsLepsIsrOutput::with_capacity(8, 4);
    let (res0, allocs0) = count_allocs(|| fresh_t0.solve_into(&warm_t0, &mut fresh_t0_out));
    res0.unwrap();
    assert_eq!(
        allocs0, 0,
        "pre-reserved JetsLepsIsrSolver::solve_into must make 0 allocs on first call"
    );

    let mut fresh_t1 = LepsIsrSolver::new();
    fresh_t1.reserve(6);
    let mut fresh_t1_out = LepsIsrOutput::with_capacity(6);
    let (res1, allocs1) = count_allocs(|| fresh_t1.solve_into(&warm_t1, &mut fresh_t1_out));
    res1.unwrap();
    assert_eq!(
        allocs1, 0,
        "pre-reserved LepsIsrSolver::solve_into must make 0 allocs on first call"
    );
}

// ============================================================================
// 2. Deterministic batch error reporting + lenient batch runners
// ============================================================================

#[test]
fn batch_deterministic_error_index_and_lenient_t0() {
    let mut batch: Vec<EventInput> = (0..64).map(|i| sample_event(3, 2, i)).collect();

    // Inject multiple distinct failure modes at known indices (lowest = 11).
    batch[11] = EventInput::new(
        vec![FourVector::from_pt_eta_phi_m(150.0, 0.2, 0.3, 10.0)],
        vec![FourVector::from_pt_eta_phi_m(30.0, -0.1, -2.5, 0.1)],
        Vec3::new(f64::NAN, 0.0, 0.0),
    );
    batch[29] = EventInput::new(vec![], vec![], Vec3::new(100.0, 0.0, 0.0));
    // Empty S (1 jet + 0 leptons).
    batch[41] = EventInput::new(
        vec![FourVector::from_pt_eta_phi_m(220.0, 0.2, 0.5, 14.0)],
        vec![],
        Vec3::from_pt_phi(210.0, -2.6),
    );
    // Extreme magnitude overflow.
    batch[55] = EventInput::new(
        vec![FourVector::new(1e160, 0.0, 0.0, 1e160)],
        vec![FourVector::from_pt_eta_phi_m(30.0, 0.0, 1.0, 0.1)],
        Vec3::new(-100.0, 0.0, 0.0),
    );

    let seq_err = jets_leps_isr::solve_batch(&batch).unwrap_err();
    let seq_msg = seq_err.to_string();
    assert!(
        seq_msg.contains("event 11:"),
        "serial solve_batch must report lowest failing index 11, got: {seq_msg}"
    );

    let lenient_seq = jets_leps_isr::solve_batch_lenient(&batch);
    assert_eq!(lenient_seq.len(), batch.len());
    for (idx, res) in lenient_seq.iter().enumerate() {
        match idx {
            11 | 29 | 41 | 55 => {
                let err = res.as_ref().unwrap_err();
                assert!(
                    err.to_string().contains(&format!("event {idx}:")),
                    "lenient error at {idx} must include event index, got: {err}"
                );
            }
            _ => {
                let out = res.as_ref().unwrap();
                assert_eq!(out, &jets_leps_isr::solve(&batch[idx]).unwrap());
            }
        }
    }

    #[cfg(feature = "rayon")]
    {
        // Repeat 30 times to guarantee parallel error reporting is strictly deterministic.
        for run in 0..30 {
            let par_err = jets_leps_isr::solve_batch_par(&batch).unwrap_err();
            assert_eq!(
                par_err, seq_err,
                "rayon solve_batch_par differed on run {run}: got {par_err}, want {seq_err}"
            );
        }

        let lenient_par = jets_leps_isr::solve_batch_par_lenient(&batch);
        assert_eq!(lenient_par, lenient_seq);
    }
}

#[test]
fn batch_deterministic_error_index_and_lenient_t1() {
    let mut batch: Vec<EventInput> = (0..64).map(|i| sample_event(2, 2, i)).collect();

    // Lowest failing index = 7 (0 jets).
    batch[7] = EventInput::new(
        vec![],
        vec![
            FourVector::from_pt_eta_phi_m(35.0, 0.2, 1.1, 0.10566),
            FourVector::from_pt_eta_phi_m(22.0, -0.4, -1.8, 0.10566),
        ],
        Vec3::from_pt_phi(180.0, -2.5),
    );
    // 1 lepton only.
    batch[23] = EventInput::new(
        vec![FourVector::from_pt_eta_phi_m(200.0, 0.0, 0.0, 12.0)],
        vec![FourVector::from_pt_eta_phi_m(30.0, 0.1, 2.8, 0.10566)],
        Vec3::from_pt_phi(180.0, -2.9),
    );
    // Extreme magnitude overflow.
    batch[48] = EventInput::new(
        vec![FourVector::new(1e160, 0.0, 0.0, 1e160)],
        vec![
            FourVector::from_pt_eta_phi_m(35.0, 0.2, 1.1, 0.10566),
            FourVector::from_pt_eta_phi_m(22.0, -0.4, -1.8, 0.10566),
        ],
        Vec3::from_pt_phi(180.0, -2.5),
    );

    let seq_err = leps_isr::solve_batch(&batch).unwrap_err();
    assert!(
        seq_err.to_string().contains("event 7:"),
        "serial leps_isr::solve_batch must report lowest failing index 7, got: {seq_err}"
    );

    let lenient_seq = leps_isr::solve_batch_lenient(&batch);
    assert_eq!(lenient_seq.len(), batch.len());
    for (idx, res) in lenient_seq.iter().enumerate() {
        match idx {
            7 | 23 | 48 => {
                let err = res.as_ref().unwrap_err();
                assert!(
                    err.to_string().contains(&format!("event {idx}:")),
                    "lenient t1 error at {idx} must include event index, got: {err}"
                );
            }
            _ => {
                let out = res.as_ref().unwrap();
                assert_eq!(out, &leps_isr::solve(&batch[idx]).unwrap());
            }
        }
    }

    #[cfg(feature = "rayon")]
    {
        for run in 0..30 {
            let par_err = leps_isr::solve_batch_par(&batch).unwrap_err();
            assert_eq!(
                par_err, seq_err,
                "rayon leps_isr::solve_batch_par differed on run {run}"
            );
        }
        let lenient_par = leps_isr::solve_batch_par_lenient(&batch);
        assert_eq!(lenient_par, lenient_seq);
    }
}

// ============================================================================
// 3. Empty-S, zero-jet, all_finite(), and extreme-magnitude overflow guard
// ============================================================================

#[test]
fn empty_s_zero_jet_all_finite_and_overflow_guards() {
    // Leps_ISR rejects 0-jet events instead of returning r_isr ~ 8.4e14.
    let zero_jet_t1 = EventInput::new(
        vec![],
        vec![
            FourVector::from_pt_eta_phi_m(40.0, 0.2, 0.5, 0.10566),
            FourVector::from_pt_eta_phi_m(25.0, -0.3, -2.1, 0.10566),
        ],
        Vec3::from_pt_phi(180.0, -2.8),
    );
    assert!(matches!(
        leps_isr::solve(&zero_jet_t1),
        Err(RjrError::InvalidInput { .. })
    ));

    // JetsLeps_ISR rejects 1-jet 0-lepton (empty S) in solve / solve_traced,
    // and returns Ok(false) in solve_ref_into_opt without touching `out`.
    let one_jet_zero_lep = EventInput::new(
        vec![FourVector::from_pt_eta_phi_m(220.0, 0.2, 0.5, 15.0)],
        vec![],
        Vec3::from_pt_phi(210.0, -2.6),
    );
    assert!(matches!(
        jets_leps_isr::solve(&one_jet_zero_lep),
        Err(RjrError::InvalidInput { .. })
    ));
    assert!(matches!(
        solve_traced(&one_jet_zero_lep, TraceOptions::default()),
        Err(RjrError::InvalidInput { .. })
    ));
    let mut solver = JetsLepsIsrSolver::new();
    let mut out = JetsLepsIsrOutput {
        pt_isr: 1234.5,
        ..JetsLepsIsrOutput::default()
    };
    assert!(!solver
        .solve_ref_into_opt(one_jet_zero_lep.as_ref(), &mut out)
        .unwrap());
    assert_eq!(out.pt_isr, 1234.5);

    // 2 collinear jets + 0 leptons recoiling against opposite MET: both jets go to ISR -> empty S!
    let two_jets_all_isr = EventInput::new(
        vec![
            FourVector::from_pt_eta_phi_m(180.0, 0.1, 0.0, 5.0),
            FourVector::from_pt_eta_phi_m(120.0, 0.1, 0.01, 4.0),
        ],
        vec![],
        Vec3::from_pt_phi(300.0, std::f64::consts::PI),
    );
    assert!(!solver
        .solve_ref_into_opt(two_jets_all_isr.as_ref(), &mut out)
        .unwrap());
    assert!(matches!(
        solver.solve(&two_jets_all_isr),
        Err(RjrError::InvalidInput { .. })
    ));

    // 2 jets + 0 leptons with 1 jet aligned with MET -> 1 jet in S (one empty hemisphere, non-empty S) is VALID.
    let two_jets_one_in_s = EventInput::new(
        vec![
            FourVector::from_pt_eta_phi_m(300.0, 0.1, 0.0, 20.0),
            FourVector::from_pt_eta_phi_m(60.0, -0.4, 3.0, 8.0),
        ],
        vec![],
        Vec3::from_pt_phi(250.0, -3.1),
    );
    assert!(solver
        .solve_ref_into_opt(two_jets_one_in_s.as_ref(), &mut out)
        .unwrap());
    assert_eq!(out.n_jet_s, 1);
    assert!(out.all_finite());

    // Extreme magnitudes near 1e160 (p^2 overflow) and 1e80 (p^4 overflow in get_p) are rejected.
    for scale in [1e80_f64, 1e160_f64] {
        let huge_jet = EventInput::new(
            vec![FourVector::new(scale, 0.0, 0.0, scale)],
            vec![
                FourVector::from_pt_eta_phi_m(30.0, 0.1, 1.0, 0.1),
                FourVector::from_pt_eta_phi_m(20.0, -0.1, -1.0, 0.1),
            ],
            Vec3::new(-100.0, 0.0, 0.0),
        );
        assert!(matches!(
            jets_leps_isr::solve(&huge_jet),
            Err(RjrError::InvalidInput { .. })
        ));
        assert!(matches!(
            leps_isr::solve(&huge_jet),
            Err(RjrError::InvalidInput { .. })
        ));
        assert!(matches!(
            solve_traced(&huge_jet, TraceOptions::default()),
            Err(RjrError::InvalidInput { .. })
        ));

        let huge_met = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(200.0, 0.1, 0.0, 10.0)],
            vec![
                FourVector::from_pt_eta_phi_m(30.0, 0.1, 1.0, 0.1),
                FourVector::from_pt_eta_phi_m(20.0, -0.1, -1.0, 0.1),
            ],
            Vec3::new(scale, 0.0, 0.0),
        );
        assert!(matches!(
            jets_leps_isr::solve(&huge_met),
            Err(RjrError::InvalidInput { .. })
        ));
        assert!(matches!(
            leps_isr::solve(&huge_met),
            Err(RjrError::InvalidInput { .. })
        ));
    }

    // all_finite() returns true on ordinary events and false when any float field is NaN or inf.
    let ordinary = sample_event(3, 2, 7);
    let mut t0 = jets_leps_isr::solve(&ordinary).unwrap();
    assert!(t0.all_finite());
    t0.gamma_v = f64::NAN;
    assert!(!t0.all_finite());
    t0.gamma_v = 0.5;
    t0.r_isr = f64::INFINITY;
    assert!(!t0.all_finite());

    let mut t1 = leps_isr::solve(&ordinary).unwrap();
    assert!(t1.all_finite());
    t1.m_qv = f64::NAN;
    assert!(!t1.all_finite());
    t1.m_qv = 1.0;
    t1.gamma_t0 = f64::NEG_INFINITY;
    assert!(!t1.all_finite());
}

// ============================================================================
// 4. Combinatoric trial cap + bounded Top-K trace heap
// ============================================================================

#[test]
fn max_trials_cap_and_bounded_top_k_trace_heap() {
    assert_eq!(DEFAULT_MAX_TRIALS, 16_777_216);
    assert_eq!(JetsLepsIsrSolver::new().max_trials(), DEFAULT_MAX_TRIALS);
    assert_eq!(
        JetsLepsIsrSolver::default().max_trials(),
        DEFAULT_MAX_TRIALS
    );
    assert_eq!(LepsIsrSolver::new().max_trials(), DEFAULT_MAX_TRIALS);
    assert_eq!(LepsIsrSolver::default().max_trials(), DEFAULT_MAX_TRIALS);

    // 3 jets + 2 leptons -> (3^3 - 2^3) * 2^2 = 19 * 4 = 76 inner trials.
    let ev_3j_2l = sample_event(3, 2, 1);
    let mut solver = JetsLepsIsrSolver::with_max_trials(75);
    assert!(matches!(
        solver.solve(&ev_3j_2l),
        Err(RjrError::InvalidInput { .. })
    ));
    solver.set_max_trials(76);
    assert_eq!(solver.max_trials(), 76);
    assert!(solver.solve(&ev_3j_2l).is_ok());

    // TraceOptions::with_max_trials enforces the same exact trial count.
    assert!(matches!(
        solve_traced(&ev_3j_2l, TraceOptions::new().with_max_trials(Some(75))),
        Err(RjrError::InvalidInput { .. })
    ));
    assert!(solve_traced(&ev_3j_2l, TraceOptions::new().with_max_trials(Some(76))).is_ok());

    // 16 jets + 0 leptons -> 3^16 - 2^16 = 42,981,185 > DEFAULT_MAX_TRIALS -> rejected immediately!
    let ev_16j_0l = sample_event(16, 0, 2);
    assert!(matches!(
        jets_leps_isr::solve(&ev_16j_0l),
        Err(RjrError::InvalidInput { .. })
    ));
    assert!(matches!(
        solve_traced(&ev_16j_0l, TraceOptions::default()),
        Err(RjrError::InvalidInput { .. })
    ));

    // LepsIsrSolver trial cap: 3 leptons -> 2^3 = 8 trials.
    let ev_2j_3l = sample_event(2, 3, 3);
    let mut lep_solver = LepsIsrSolver::with_max_trials(7);
    assert!(matches!(
        lep_solver.solve(&ev_2j_3l),
        Err(RjrError::InvalidInput { .. })
    ));
    lep_solver.set_max_trials(8);
    assert_eq!(lep_solver.max_trials(), 8);
    assert!(lep_solver.solve(&ev_2j_3l).is_ok());

    // Bounded Top-K heap matches unbounded top-K bit-for-bit (both with & without inner trials).
    let ev_6j_2l = sample_event(6, 2, 4);
    for include_inner in [false, true] {
        let full = solve_traced(
            &ev_6j_2l,
            TraceOptions::new().with_inner_trials(include_inner),
        )
        .unwrap();
        let top5 = solve_traced(
            &ev_6j_2l,
            TraceOptions::new()
                .with_inner_trials(include_inner)
                .with_max_outer_candidates(Some(5)),
        )
        .unwrap();
        assert_eq!(
            top5.phase1_search.total_isr_candidates,
            full.phase1_search.total_isr_candidates
        );
        assert_eq!(
            top5.phase1_search.total_inner_trials,
            full.phase1_search.total_inner_trials
        );
        assert_eq!(top5.phase1_search.candidates.len(), 5);
        assert_eq!(
            top5.phase1_search.candidates[..],
            full.phase1_search.candidates[..5]
        );
        assert_eq!(top5.phase4_observables, full.phase4_observables);
    }

    // High-multiplicity (13 jets = 8,191 outer candidates) bounded Top-10 trace retains <= 10
    // candidates and never allocates O(full_jet_mask) OuterCandidate entries.
    let ev_13j_0l = sample_event(13, 0, 5);
    let (bounded_trace_res, bounded_allocs) = count_allocs(|| {
        solve_traced(
            &ev_13j_0l,
            TraceOptions::new().with_max_outer_candidates(Some(10)),
        )
    });
    let bounded_trace = bounded_trace_res.unwrap();
    assert_eq!(
        bounded_trace.phase1_search.total_isr_candidates,
        (1 << 13) - 1
    );
    assert_eq!(bounded_trace.phase1_search.candidates.len(), 10);
    // An unbounded 13-jet trace allocates >= 2 * 8191 = 16,382 Vecs (jet_side + lep_side per candidate);
    // bounded Top-10 stays far below 1,000 total heap allocations!
    assert!(
        bounded_allocs < 1000,
        "bounded Top-10 trace of 13-jet event should not allocate O(2^13) entries (got {bounded_allocs} allocs)"
    );
    assert_eq!(
        bounded_trace.phase4_observables.output,
        jets_leps_isr::solve(&ev_13j_0l).unwrap()
    );
}

// ============================================================================
// 5. Override bookkeeping, tied_with_winner, and candidate_by_rank
// ============================================================================

#[test]
fn override_bookkeeping_tied_with_winner_and_rank_lookup() {
    // Exact x <-> -x mirror-symmetric event:
    //   isr_mask = 0b01 (jet 0 in S, jet 1 in ISR) and isr_mask = 0b10 (jet 1 in S, jet 0 in ISR)
    //   achieve bit-identical outer_metric and strictly beat isr_mask = 0b00 (both in ISR).
    let tie_ev = EventInput::new(
        vec![
            FourVector::new(200.0, 0.0, 0.0, 201.0),
            FourVector::new(-200.0, 0.0, 0.0, 201.0),
        ],
        vec![FourVector::new(0.0, 40.0, 0.0, 40.0)],
        Vec3::new(0.0, 150.0, 0.0),
    );
    let tie_trace = solve_traced(&tie_ev, TraceOptions::default()).unwrap();
    let winner = tie_trace.phase1_search.candidate_by_rank(0).unwrap();
    assert!(winner.is_winner);
    assert!(
        !winner.tied_with_winner,
        "winner must NEVER have tied_with_winner == true"
    );
    // For identical jets, isr_mask = 0b01 and isr_mask = 0b10 have identical outer_metric.
    let tied_others: Vec<_> = tie_trace
        .phase1_search
        .candidates
        .iter()
        .filter(|c| c.tied_with_winner)
        .collect();
    assert!(
        !tied_others.is_empty(),
        "symmetric jets should produce at least one non-winning candidate with tied_with_winner == true"
    );
    for c in tied_others {
        assert!(!c.is_winner);
        assert_eq!(c.outer_metric, tie_trace.phase1_search.winner_outer_metric);
    }

    // Override with an out-of-cap outer candidate AND a non-winning inner (lep_mask, sjet_mask).
    let ev = sample_event(5, 2, 9);
    let full = solve_traced(&ev, TraceOptions::default()).unwrap();
    let target_rank = 12usize;
    let target_natural = full.phase1_search.candidate_by_rank(target_rank).unwrap();
    let n_s = target_natural.isr_mask.count_ones() as usize;
    let forced_lep = target_natural.best_lep_mask ^ 1;
    let forced_sjet = if n_s > 0 {
        target_natural.best_sjet_mask ^ 1
    } else {
        0
    };

    let ov = CandidateOverride {
        isr_mask: target_natural.isr_mask,
        lep_mask: forced_lep,
        sjet_mask: forced_sjet,
    };
    let capped_ov = solve_with_override(
        &ev,
        ov,
        TraceOptions::new().with_max_outer_candidates(Some(3)),
    )
    .unwrap();

    // Top 3 (ranks 0, 1, 2) + appended rank-12 overridden candidate = 4 candidates total.
    assert_eq!(capped_ov.phase1_search.candidates.len(), 4);
    assert_eq!(capped_ov.phase1_search.candidates[3].rank, target_rank);
    assert!(capped_ov.phase1_search.candidate_by_rank(5).is_none());

    // Look up by global rank (not fragile slice index!).
    let ov_entry = capped_ov
        .phase1_search
        .candidate_by_rank(target_rank)
        .expect("out-of-cap overridden candidate must be retrievable via candidate_by_rank");
    assert_eq!(ov_entry.isr_mask, ov.isr_mask);
    assert_eq!(ov_entry.best_lep_mask, forced_lep);
    assert_eq!(ov_entry.best_sjet_mask, forced_sjet);
    assert_eq!(
        ov_entry.inner_metric.to_bits(),
        (ov_entry.systems.va.m2() + ov_entry.systems.vb.m2()).to_bits()
    );
    assert_eq!(
        ov_entry.m_i.to_bits(),
        capped_ov.phase2_invisible_split.m_i.to_bits()
    );
    assert_eq!(ov_entry.systems.i, capped_ov.phase2_invisible_split.i_lab);
    assert_eq!(
        ov_entry.systems.x1a,
        capped_ov.phase2_invisible_split.x1a_lab
    );
    assert_eq!(
        ov_entry.systems.x1b,
        capped_ov.phase2_invisible_split.x1b_lab
    );
    // Verify recorded lep_side matches forced_lep (bit 0 = SideA/SideB).
    assert_eq!(ov_entry.lep_side.len(), ev.leptons.len());
    for (i, &got_side) in ov_entry.lep_side.iter().enumerate() {
        let want_side = if ((forced_lep >> i) & 1) == 0 {
            ObjectSide::SideA
        } else {
            ObjectSide::SideB
        };
        assert_eq!(got_side, want_side);
    }
    // Natural winner metadata on Phase1SearchSpace stays intact.
    assert_eq!(
        capped_ov.phase1_search.winner_isr_mask,
        full.phase1_search.winner_isr_mask
    );
    assert_eq!(
        capped_ov.phase1_search.winner_lep_mask,
        full.phase1_search.winner_lep_mask
    );
    assert_eq!(
        capped_ov.phase1_search.winner_sjet_mask,
        full.phase1_search.winner_sjet_mask
    );
    assert_eq!(
        capped_ov.phase1_search.winner_outer_metric.to_bits(),
        full.phase1_search.winner_outer_metric.to_bits()
    );

    // Heap-eviction edge case: override isr_mask = 0 (evaluated first, enters top-2 heap,
    // then gets evicted when better candidates arrive) — must still be retained with exact rank!
    let cand0_natural = full
        .phase1_search
        .candidates
        .iter()
        .find(|c| c.isr_mask == 0)
        .unwrap();
    assert!(
        cand0_natural.rank >= 2,
        "sample 5j2l event should place isr_mask=0 outside top 2"
    );
    let evicted_ov = solve_with_override(
        &ev,
        CandidateOverride {
            isr_mask: 0,
            lep_mask: cand0_natural.best_lep_mask,
            sjet_mask: 0,
        },
        TraceOptions::new()
            .with_inner_trials(true)
            .with_max_outer_candidates(Some(2)),
    )
    .unwrap();
    assert_eq!(evicted_ov.phase1_search.candidates.len(), 3);
    let evicted_entry = evicted_ov
        .phase1_search
        .candidate_by_rank(cand0_natural.rank)
        .expect("heap-evicted overridden candidate must be preserved at its exact global rank");
    assert_eq!(evicted_entry.isr_mask, 0);
    assert!(evicted_entry.inner_trials.is_some());

    // Cap = Some(0) keeps only the selected candidate (natural winner or override).
    let cap0_nat =
        solve_traced(&ev, TraceOptions::new().with_max_outer_candidates(Some(0))).unwrap();
    assert_eq!(cap0_nat.phase1_search.candidates.len(), 1);
    assert!(
        cap0_nat
            .phase1_search
            .candidate_by_rank(0)
            .unwrap()
            .is_winner
    );

    let cap0_ov = solve_with_override(
        &ev,
        ov,
        TraceOptions::new().with_max_outer_candidates(Some(0)),
    )
    .unwrap();
    assert_eq!(cap0_ov.phase1_search.candidates.len(), 1);
    assert_eq!(
        cap0_ov
            .phase1_search
            .candidate_by_rank(target_rank)
            .unwrap()
            .isr_mask,
        ov.isr_mask
    );
}

// ============================================================================
// 6. Bit-exact EventTrace & Output JSON round-trip (including NaN / ±inf / null)
// ============================================================================

#[cfg(feature = "serde")]
mod serde_roundtrip_tests {
    use super::*;
    use hep_rjr::isr::{
        CandidateSystems, EventTrace, FrameNode, InnerTrial, InputObject, OuterCandidate,
        Phase0Inputs, Phase1SearchSpace, Phase2InvisibleSplit, Phase3FrameTree, Phase4Observables,
        SideRelabeling, SplitBranch,
    };

    fn assert_f64_exact(a: f64, b: f64, label: &str) {
        if a.is_nan() && b.is_nan() {
            return;
        }
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: JSON round-trip bit mismatch got={a:.17e} (0x{:016x}) want={b:.17e} (0x{:016x})",
            a.to_bits(),
            b.to_bits()
        );
    }

    fn assert_vec3_exact(a: Vec3, b: Vec3, label: &str) {
        assert_f64_exact(a.x, b.x, &format!("{label}.x"));
        assert_f64_exact(a.y, b.y, &format!("{label}.y"));
        assert_f64_exact(a.z, b.z, &format!("{label}.z"));
    }

    fn assert_v4_exact(a: FourVector, b: FourVector, label: &str) {
        assert_f64_exact(a.px, b.px, &format!("{label}.px"));
        assert_f64_exact(a.py, b.py, &format!("{label}.py"));
        assert_f64_exact(a.pz, b.pz, &format!("{label}.pz"));
        assert_f64_exact(a.e, b.e, &format!("{label}.e"));
    }

    fn assert_t0_output_exact(a: &JetsLepsIsrOutput, b: &JetsLepsIsrOutput, pfx: &str) {
        assert_eq!(a.lead_sjet_pt45, b.lead_sjet_pt45);
        assert_eq!(a.b_side_is_a, b.b_side_is_a);
        assert_eq!(a.index_jet_isr, b.index_jet_isr);
        assert_eq!(a.index_jet_s, b.index_jet_s);
        assert_eq!(a.index_jet_a, b.index_jet_a);
        assert_eq!(a.index_jet_b, b.index_jet_b);
        assert_eq!(a.index_lep_s, b.index_lep_s);
        assert_eq!(a.index_lep_a, b.index_lep_a);
        assert_eq!(a.index_lep_b, b.index_lep_b);
        assert_eq!(a.n_jet_isr, b.n_jet_isr);
        assert_eq!(a.n_jet_s, b.n_jet_s);
        assert_eq!(a.n_jet_a, b.n_jet_a);
        assert_eq!(a.n_jet_b, b.n_jet_b);
        assert_eq!(a.n_bjet_isr, b.n_bjet_isr);
        assert_eq!(a.n_bjet_s, b.n_bjet_s);
        assert_eq!(a.n_bjet_a, b.n_bjet_a);
        assert_eq!(a.n_bjet_b, b.n_bjet_b);
        assert_eq!(a.n_lep_s, b.n_lep_s);
        assert_eq!(a.n_lep_a, b.n_lep_a);
        assert_eq!(a.n_lep_b, b.n_lep_b);

        let pairs = [
            ("pt_isr", a.pt_isr, b.pt_isr),
            ("r_isr", a.r_isr, b.r_isr),
            ("m_perp", a.m_perp, b.m_perp),
            ("gamma_t", a.gamma_t, b.gamma_t),
            ("pt_cm", a.pt_cm, b.pt_cm),
            ("pz_cm", a.pz_cm, b.pz_cm),
            ("dphi_cm_i", a.dphi_cm_i, b.dphi_cm_i),
            ("dphi_met_v", a.dphi_met_v, b.dphi_met_v),
            ("lephad_e_ratio", a.lephad_e_ratio, b.lephad_e_ratio),
            ("eta_cm", a.eta_cm, b.eta_cm),
            ("phi_cm", a.phi_cm, b.phi_cm),
            ("m_cm", a.m_cm, b.m_cm),
            ("cos_cm", a.cos_cm, b.cos_cm),
            ("dphi_cm", a.dphi_cm, b.dphi_cm),
            ("p_s", a.p_s, b.p_s),
            ("m_s", a.m_s, b.m_s),
            ("cos_s", a.cos_s, b.cos_s),
            ("dphi_s", a.dphi_s, b.dphi_s),
            ("dphi_si", a.dphi_si, b.dphi_si),
            ("pt_s", a.pt_s, b.pt_s),
            ("eta_s", a.eta_s, b.eta_s),
            ("phi_s", a.phi_s, b.phi_s),
            ("pz_s", a.pz_s, b.pz_s),
            ("m_x2a", a.m_x2a, b.m_x2a),
            ("m_x2b", a.m_x2b, b.m_x2b),
            ("m_v", a.m_v, b.m_v),
            ("m_va", a.m_va, b.m_va),
            ("m_vb", a.m_vb, b.m_vb),
            ("m_ja", a.m_ja, b.m_ja),
            ("m_jb", a.m_jb, b.m_jb),
            ("m_la", a.m_la, b.m_la),
            ("m_lb", a.m_lb, b.m_lb),
            ("cos_ja", a.cos_ja, b.cos_ja),
            ("cos_jb", a.cos_jb, b.cos_jb),
            ("cos_la", a.cos_la, b.cos_la),
            ("cos_lb", a.cos_lb, b.cos_lb),
            ("p_isr", a.p_isr, b.p_isr),
            ("m_isr", a.m_isr, b.m_isr),
            ("r_isr_t", a.r_isr_t, b.r_isr_t),
            ("p_x2", a.p_x2, b.p_x2),
            ("p_x2_boost_t", a.p_x2_boost_t, b.p_x2_boost_t),
            ("m_x2a_boost_t", a.m_x2a_boost_t, b.m_x2a_boost_t),
            ("m_x2b_boost_t", a.m_x2b_boost_t, b.m_x2b_boost_t),
            ("m_s_perp_cm0", a.m_s_perp_cm0, b.m_s_perp_cm0),
            ("m_a_perp_cm0", a.m_a_perp_cm0, b.m_a_perp_cm0),
            ("m_b_perp_cm0", a.m_b_perp_cm0, b.m_b_perp_cm0),
            ("m_q_perp_cm0", a.m_q_perp_cm0, b.m_q_perp_cm0),
            ("gamma_perp_cm0", a.gamma_perp_cm0, b.gamma_perp_cm0),
            ("m_s_cm0", a.m_s_cm0, b.m_s_cm0),
            ("m_a_cm0", a.m_a_cm0, b.m_a_cm0),
            ("m_b_cm0", a.m_b_cm0, b.m_b_cm0),
            ("m_q_cm0", a.m_q_cm0, b.m_q_cm0),
            ("gamma_cm0", a.gamma_cm0, b.gamma_cm0),
            ("m_qv", a.m_qv, b.m_qv),
            ("gamma_v", a.gamma_v, b.gamma_v),
            (
                "cos_decay_angle_s",
                a.cos_decay_angle_s,
                b.cos_decay_angle_s,
            ),
            (
                "cos_decay_angle_pa",
                a.cos_decay_angle_pa,
                b.cos_decay_angle_pa,
            ),
            (
                "cos_decay_angle_pb",
                a.cos_decay_angle_pb,
                b.cos_decay_angle_pb,
            ),
            ("e_lep_lab", a.e_lep_lab, b.e_lep_lab),
            ("e_had_lab", a.e_had_lab, b.e_had_lab),
            ("e_l", a.e_l, b.e_l),
            ("e_j", a.e_j, b.e_j),
            ("e_l_boost_t", a.e_l_boost_t, b.e_l_boost_t),
            ("e_j_boost_t", a.e_j_boost_t, b.e_j_boost_t),
        ];
        for (name, av, bv) in pairs {
            assert_f64_exact(av, bv, &format!("{pfx}.{name}"));
        }
    }

    fn assert_input_obj_exact(a: &InputObject, b: &InputObject, pfx: &str) {
        assert_eq!(a.index, b.index);
        assert_eq!(a.is_btag, b.is_btag);
        assert_v4_exact(a.raw, b.raw, &format!("{pfx}.raw"));
        assert_v4_exact(a.normalized, b.normalized, &format!("{pfx}.normalized"));
        assert_f64_exact(a.pt, b.pt, &format!("{pfx}.pt"));
        assert_f64_exact(a.eta, b.eta, &format!("{pfx}.eta"));
        assert_f64_exact(a.phi, b.phi, &format!("{pfx}.phi"));
        assert_f64_exact(a.m, b.m, &format!("{pfx}.m"));
    }

    fn assert_systems_exact(a: &CandidateSystems, b: &CandidateSystems, pfx: &str) {
        assert_v4_exact(a.cm, b.cm, &format!("{pfx}.cm"));
        assert_v4_exact(a.isr, b.isr, &format!("{pfx}.isr"));
        assert_v4_exact(a.s, b.s, &format!("{pfx}.s"));
        assert_v4_exact(a.i, b.i, &format!("{pfx}.i"));
        assert_v4_exact(a.va, b.va, &format!("{pfx}.va"));
        assert_v4_exact(a.vb, b.vb, &format!("{pfx}.vb"));
        assert_v4_exact(a.ja, b.ja, &format!("{pfx}.ja"));
        assert_v4_exact(a.jb, b.jb, &format!("{pfx}.jb"));
        assert_v4_exact(a.la, b.la, &format!("{pfx}.la"));
        assert_v4_exact(a.lb, b.lb, &format!("{pfx}.lb"));
        assert_v4_exact(a.x1a, b.x1a, &format!("{pfx}.x1a"));
        assert_v4_exact(a.x1b, b.x1b, &format!("{pfx}.x1b"));
        assert_v4_exact(a.x2a, b.x2a, &format!("{pfx}.x2a"));
        assert_v4_exact(a.x2b, b.x2b, &format!("{pfx}.x2b"));
        assert_f64_exact(a.m_cm, b.m_cm, &format!("{pfx}.m_cm"));
        assert_f64_exact(a.m_isr, b.m_isr, &format!("{pfx}.m_isr"));
        assert_f64_exact(a.m_s, b.m_s, &format!("{pfx}.m_s"));
        assert_f64_exact(a.m_i, b.m_i, &format!("{pfx}.m_i"));
        assert_f64_exact(a.m_va, b.m_va, &format!("{pfx}.m_va"));
        assert_f64_exact(a.m_vb, b.m_vb, &format!("{pfx}.m_vb"));
        assert_f64_exact(a.m_x2a, b.m_x2a, &format!("{pfx}.m_x2a"));
        assert_f64_exact(a.m_x2b, b.m_x2b, &format!("{pfx}.m_x2b"));
        assert_eq!(a.split_branch, b.split_branch);
    }

    fn assert_trace_bit_exact(a: &EventTrace, b: &EventTrace) {
        assert_eq!(a.schema, b.schema);

        // Phase 0
        let Phase0Inputs {
            jets: aj,
            leptons: al,
            met: am,
            met_pt: ampt,
            met_phi: amphi,
        } = &a.phase0_inputs;
        let Phase0Inputs {
            jets: bj,
            leptons: bl,
            met: bm,
            met_pt: bmpt,
            met_phi: bmphi,
        } = &b.phase0_inputs;
        assert_eq!(aj.len(), bj.len());
        for (i, (x, y)) in aj.iter().zip(bj).enumerate() {
            assert_input_obj_exact(x, y, &format!("phase0.jets[{i}]"));
        }
        assert_eq!(al.len(), bl.len());
        for (i, (x, y)) in al.iter().zip(bl).enumerate() {
            assert_input_obj_exact(x, y, &format!("phase0.leps[{i}]"));
        }
        assert_vec3_exact(*am, *bm, "phase0.met");
        assert_f64_exact(*ampt, *bmpt, "phase0.met_pt");
        assert_f64_exact(*amphi, *bmphi, "phase0.met_phi");

        // Phase 1
        let Phase1SearchSpace {
            total_isr_candidates: a_tic,
            total_inner_trials: a_tit,
            winner_isr_mask: a_wim,
            winner_lep_mask: a_wlm,
            winner_sjet_mask: a_wsm,
            winner_outer_metric: a_wom,
            selected_isr_mask: a_sim,
            selected_lep_mask: a_slm,
            selected_sjet_mask: a_ssm,
            is_overridden: a_ov,
            candidates: a_cands,
        } = &a.phase1_search;
        let Phase1SearchSpace {
            total_isr_candidates: b_tic,
            total_inner_trials: b_tit,
            winner_isr_mask: b_wim,
            winner_lep_mask: b_wlm,
            winner_sjet_mask: b_wsm,
            winner_outer_metric: b_wom,
            selected_isr_mask: b_sim,
            selected_lep_mask: b_slm,
            selected_sjet_mask: b_ssm,
            is_overridden: b_ov,
            candidates: b_cands,
        } = &b.phase1_search;
        assert_eq!(a_tic, b_tic);
        assert_eq!(a_tit, b_tit);
        assert_eq!(a_wim, b_wim);
        assert_eq!(a_wlm, b_wlm);
        assert_eq!(a_wsm, b_wsm);
        assert_f64_exact(*a_wom, *b_wom, "phase1.winner_outer_metric");
        assert_eq!(a_sim, b_sim);
        assert_eq!(a_slm, b_slm);
        assert_eq!(a_ssm, b_ssm);
        assert_eq!(a_ov, b_ov);
        assert_eq!(a_cands.len(), b_cands.len());
        for (i, (ca, cb)) in a_cands.iter().zip(b_cands).enumerate() {
            let OuterCandidate {
                isr_mask: im_a,
                best_lep_mask: blm_a,
                best_sjet_mask: bsm_a,
                outer_metric: om_a,
                inner_metric: inm_a,
                delta_outer_from_winner: d_a,
                m_i: mi_a,
                rank: r_a,
                is_winner: w_a,
                tied_with_winner: t_a,
                jet_side: js_a,
                lep_side: ls_a,
                systems: sys_a,
                inner_trials: it_a,
            } = ca;
            let OuterCandidate {
                isr_mask: im_b,
                best_lep_mask: blm_b,
                best_sjet_mask: bsm_b,
                outer_metric: om_b,
                inner_metric: inm_b,
                delta_outer_from_winner: d_b,
                m_i: mi_b,
                rank: r_b,
                is_winner: w_b,
                tied_with_winner: t_b,
                jet_side: js_b,
                lep_side: ls_b,
                systems: sys_b,
                inner_trials: it_b,
            } = cb;
            assert_eq!(im_a, im_b);
            assert_eq!(blm_a, blm_b);
            assert_eq!(bsm_a, bsm_b);
            assert_f64_exact(*om_a, *om_b, &format!("phase1.cands[{i}].outer_metric"));
            assert_f64_exact(*inm_a, *inm_b, &format!("phase1.cands[{i}].inner_metric"));
            assert_f64_exact(*d_a, *d_b, &format!("phase1.cands[{i}].delta_outer"));
            assert_f64_exact(*mi_a, *mi_b, &format!("phase1.cands[{i}].m_i"));
            assert_eq!(r_a, r_b);
            assert_eq!(w_a, w_b);
            assert_eq!(t_a, t_b);
            assert_eq!(js_a, js_b);
            assert_eq!(ls_a, ls_b);
            assert_systems_exact(sys_a, sys_b, &format!("phase1.cands[{i}].systems"));
            assert_eq!(it_a.is_some(), it_b.is_some());
            if let (Some(ta), Some(tb)) = (it_a, it_b) {
                assert_eq!(ta.len(), tb.len());
                for (j, (xa, xb)) in ta.iter().zip(tb).enumerate() {
                    let InnerTrial {
                        lep_mask: lma,
                        sjet_mask: sma,
                        metric: ma,
                        delta_from_best: da,
                        is_inner_winner: wa,
                        m_va: mvaa,
                        m_vb: mvba,
                    } = xa;
                    let InnerTrial {
                        lep_mask: lmb,
                        sjet_mask: smb,
                        metric: mb,
                        delta_from_best: db,
                        is_inner_winner: wb,
                        m_va: mvab,
                        m_vb: mvbb,
                    } = xb;
                    assert_eq!(lma, lmb);
                    assert_eq!(sma, smb);
                    assert_f64_exact(*ma, *mb, &format!("phase1.cands[{i}].trials[{j}].metric"));
                    assert_f64_exact(*da, *db, &format!("phase1.cands[{i}].trials[{j}].delta"));
                    assert_eq!(wa, wb);
                    assert_f64_exact(*mvaa, *mvab, &format!("phase1.cands[{i}].trials[{j}].m_va"));
                    assert_f64_exact(*mvba, *mvbb, &format!("phase1.cands[{i}].trials[{j}].m_vb"));
                }
            }
        }

        // Phase 2
        let Phase2InvisibleSplit {
            split_branch: sba,
            m_i: mia,
            y_v: yva,
            beta_cm: bcma,
            beta_inv: binva,
            beta_vis: bvisa,
            split_axis_u: ua,
            p_inv_star: psa,
            i_lab: ila,
            x1a_lab: x1aa,
            x1b_lab: x1ba,
        } = &a.phase2_invisible_split;
        let Phase2InvisibleSplit {
            split_branch: sbb,
            m_i: mib,
            y_v: yvb,
            beta_cm: bcmb,
            beta_inv: binvb,
            beta_vis: bvisb,
            split_axis_u: ub,
            p_inv_star: psb,
            i_lab: ilb,
            x1a_lab: x1ab,
            x1b_lab: x1bb,
        } = &b.phase2_invisible_split;
        assert_eq!(sba, sbb);
        assert_f64_exact(*mia, *mib, "phase2.m_i");
        assert_f64_exact(*yva, *yvb, "phase2.y_v");
        assert_vec3_exact(*bcma, *bcmb, "phase2.beta_cm");
        assert_vec3_exact(*binva, *binvb, "phase2.beta_inv");
        assert_vec3_exact(*bvisa, *bvisb, "phase2.beta_vis");
        assert_vec3_exact(*ua, *ub, "phase2.split_axis_u");
        assert_f64_exact(*psa, *psb, "phase2.p_inv_star");
        assert_v4_exact(*ila, *ilb, "phase2.i_lab");
        assert_v4_exact(*x1aa, *x1ab, "phase2.x1a_lab");
        assert_v4_exact(*x1ba, *x1bb, "phase2.x1b_lab");

        // Phase 3
        let Phase3FrameTree {
            nodes: na,
            display_order: doa,
            b_side_is_a: bsa,
            raw_to_relabeled: rta,
        } = &a.phase3_frame_tree;
        let Phase3FrameTree {
            nodes: nb,
            display_order: dob,
            b_side_is_a: bsb,
            raw_to_relabeled: rtb,
        } = &b.phase3_frame_tree;
        assert_eq!(doa, dob);
        assert_eq!(bsa, bsb);
        let SideRelabeling {
            b_side_is_a: sra,
            raw_a_to: raa,
            raw_b_to: rba,
            raw_a_visible_mass: rma,
            raw_b_visible_mass: rmb,
        } = rta;
        let SideRelabeling {
            b_side_is_a: srb,
            raw_a_to: rab,
            raw_b_to: rbb,
            raw_a_visible_mass: rma2,
            raw_b_visible_mass: rmb2,
        } = rtb;
        assert_eq!(sra, srb);
        assert_eq!(raa, rab);
        assert_eq!(rba, rbb);
        assert_f64_exact(*rma, *rma2, "phase3.raw_a_visible_mass");
        assert_f64_exact(*rmb, *rmb2, "phase3.raw_b_visible_mass");
        assert_eq!(na.len(), nb.len());
        for (i, (fa, fb)) in na.iter().zip(nb).enumerate() {
            let FrameNode {
                id: ida,
                name: namea,
                kind: kinda,
                parent: para,
                children: cha,
                production_frame: pfa,
                p_in_production_frame: ppa,
                p_in_lab: pla,
                boost_from_parent: ba,
                gamma_from_parent: ga,
                source_object: soa,
                is_analysis_leaf: ala,
            } = fa;
            let FrameNode {
                id: idb,
                name: nameb,
                kind: kindb,
                parent: parb,
                children: chb,
                production_frame: pfb,
                p_in_production_frame: ppb,
                p_in_lab: plb,
                boost_from_parent: bb,
                gamma_from_parent: gb,
                source_object: sob,
                is_analysis_leaf: alb,
            } = fb;
            assert_eq!(ida, idb);
            assert_eq!(namea, nameb);
            assert_eq!(kinda, kindb);
            assert_eq!(para, parb);
            assert_eq!(cha, chb);
            assert_eq!(pfa, pfb);
            assert_v4_exact(*ppa, *ppb, &format!("phase3.nodes[{i}].p_in_prod"));
            assert_v4_exact(*pla, *plb, &format!("phase3.nodes[{i}].p_in_lab"));
            assert_vec3_exact(*ba, *bb, &format!("phase3.nodes[{i}].boost"));
            assert_f64_exact(*ga, *gb, &format!("phase3.nodes[{i}].gamma"));
            assert_eq!(soa, sob);
            assert_eq!(ala, alb);
        }

        // Phase 4
        let Phase4Observables {
            output: oa,
            axis_d: ada,
            boost_vis: bva,
            boost_inv: bia,
            x2a_perp: x2aa,
            x2b_perp: x2ba,
            v_p_isr_cm: vpia,
            v_p_inv_cm: vpina,
        } = &a.phase4_observables;
        let Phase4Observables {
            output: ob,
            axis_d: adb,
            boost_vis: bvb,
            boost_inv: bib,
            x2a_perp: x2ab,
            x2b_perp: x2bb,
            v_p_isr_cm: vpib,
            v_p_inv_cm: vpinb,
        } = &b.phase4_observables;
        assert_t0_output_exact(oa, ob, "phase4.output");
        assert_vec3_exact(*ada, *adb, "phase4.axis_d");
        assert_vec3_exact(*bva, *bvb, "phase4.boost_vis");
        assert_vec3_exact(*bia, *bib, "phase4.boost_inv");
        assert_v4_exact(*x2aa, *x2ab, "phase4.x2a_perp");
        assert_v4_exact(*x2ba, *x2bb, "phase4.x2b_perp");
        assert_vec3_exact(*vpia, *vpib, "phase4.v_p_isr_cm");
        assert_vec3_exact(*vpina, *vpinb, "phase4.v_p_inv_cm");
    }

    #[test]
    fn event_trace_and_outputs_json_round_trip_bit_exact() {
        // 1. Ordinary multi-jet / multi-lepton event with inner trials & SelfAssembling nodes.
        let ev = sample_event(5, 2, 13);
        let trace = solve_traced(&ev, TraceOptions::new().with_inner_trials(true)).unwrap();
        let json = trace.to_json_string().unwrap();
        let parsed: EventTrace = serde_json::from_str(&json).unwrap();
        assert_trace_bit_exact(&parsed, &trace);

        // 2. Degenerate event producing natural NaN observables (massless collinear leptons, BranchB).
        let deg_ev = EventInput::new(
            vec![FourVector::from_pt_eta_phi_m(200.0, 0.0, 0.0, 0.0)],
            vec![
                FourVector::from_pt_eta_phi_m(30.0, 0.5, 3.0, 0.0),
                FourVector::from_pt_eta_phi_m(15.0, 0.5, 3.0, 0.0),
            ],
            Vec3::ZERO,
        );
        let deg_trace = solve_traced(&deg_ev, TraceOptions::new().with_inner_trials(true)).unwrap();
        assert_eq!(
            deg_trace.phase2_invisible_split.split_branch,
            SplitBranch::BranchA
        );
        let deg_json = deg_trace.to_json_string().unwrap();
        let deg_parsed: EventTrace = serde_json::from_str(&deg_json).unwrap();
        assert_trace_bit_exact(&deg_parsed, &deg_trace);

        // 3. Explicit non-finite stress test: NaN, +Infinity, -Infinity, and -0.0 in scalars, Vec3, FourVector.
        let mut nf_trace = trace.clone();
        nf_trace.phase4_observables.output.m_qv = f64::NAN;
        nf_trace.phase4_observables.output.gamma_v = f64::INFINITY;
        nf_trace.phase4_observables.output.r_isr = f64::NEG_INFINITY;
        nf_trace.phase4_observables.output.pz_cm = -0.0;
        nf_trace.phase2_invisible_split.y_v = f64::NAN;
        nf_trace.phase2_invisible_split.beta_cm =
            Vec3::new(f64::NAN, f64::INFINITY, f64::NEG_INFINITY);
        nf_trace.phase2_invisible_split.i_lab =
            FourVector::new(-0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY);
        nf_trace.phase3_frame_tree.nodes[1].gamma_from_parent = f64::INFINITY;

        let nf_json = nf_trace.to_json_string().unwrap();
        assert!(nf_json.contains("\"NaN\""));
        assert!(nf_json.contains("\"Infinity\""));
        assert!(nf_json.contains("\"-Infinity\""));
        let nf_parsed: EventTrace = serde_json::from_str(&nf_json).unwrap();
        assert_trace_bit_exact(&nf_parsed, &nf_trace);

        // 4. Backwards compatibility: legacy JSON traces encoding NaN as `null` must still deserialize to NaN.
        let legacy_null_json = nf_json.replace("\"NaN\"", "null");
        let legacy_parsed: EventTrace = serde_json::from_str(&legacy_null_json).unwrap();
        assert_trace_bit_exact(&legacy_parsed, &nf_trace);

        // 5. LepsIsrOutput bit-exact JSON round-trip (including NaN / ±inf / null).
        let mut t1_out = leps_isr::solve(&ev).unwrap();
        let t1_json = serde_json::to_string(&t1_out).unwrap();
        let t1_parsed: LepsIsrOutput = serde_json::from_str(&t1_json).unwrap();
        assert_eq!(t1_parsed.pt_isr.to_bits(), t1_out.pt_isr.to_bits());
        assert_eq!(t1_parsed.r_isr.to_bits(), t1_out.r_isr.to_bits());
        assert_eq!(t1_parsed.m_perp.to_bits(), t1_out.m_perp.to_bits());
        assert_eq!(t1_parsed.gamma_t.to_bits(), t1_out.gamma_t.to_bits());
        assert_eq!(t1_parsed.m_perp0.to_bits(), t1_out.m_perp0.to_bits());
        assert_eq!(t1_parsed.gamma_t0.to_bits(), t1_out.gamma_t0.to_bits());

        t1_out.m_qv = f64::NAN;
        t1_out.gamma_v = f64::INFINITY;
        t1_out.r_isr = f64::NEG_INFINITY;
        let t1_nf_json = serde_json::to_string(&t1_out).unwrap();
        let t1_nf_back: LepsIsrOutput = serde_json::from_str(&t1_nf_json).unwrap();
        assert!(t1_nf_back.m_qv.is_nan());
        assert_eq!(t1_nf_back.gamma_v, f64::INFINITY);
        assert_eq!(t1_nf_back.r_isr, f64::NEG_INFINITY);
        let t1_legacy: LepsIsrOutput =
            serde_json::from_str(&t1_nf_json.replace("\"NaN\"", "null")).unwrap();
        assert!(t1_legacy.m_qv.is_nan());
    }
}
