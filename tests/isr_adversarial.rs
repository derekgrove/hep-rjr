//! Adversarial inputs for the ISR solvers, the columnar runners and the event trace:
//! multiplicity limits, degenerate and unphysical kinematics, NaN/Inf, masks and sliced columns.

use std::fmt::Debug;

use hep_rjr::isr::{
    jets_leps_isr, leps_isr, solve_traced, EventInput, JetsLepsIsrOutput, JetsLepsIsrSolver,
    LepsIsrOutput, LepsIsrSolver, TraceOptions, MAX_JETS, MAX_LEPTONS,
};
use hep_rjr::lorentz::{phi_mpi_pi, FourVector, Vec3};
use hep_rjr::RjrError;

fn particle(pt: f64, eta: f64, phi: f64, mass: f64) -> FourVector {
    FourVector::from_pt_eta_phi_m(pt, eta, phi, mass)
}

fn jets(n: usize) -> Vec<FourVector> {
    (0..n)
        .map(|i| {
            let x = i as f64;
            particle(
                150.0 / (1.0 + x),
                1.8 * (1.7 * x).sin(),
                2.4 * x + 0.3,
                8.0 / (1.0 + x),
            )
        })
        .collect()
}

fn leptons(n: usize) -> Vec<FourVector> {
    (0..n)
        .map(|i| {
            let x = i as f64;
            particle(40.0 / (1.0 + x), 0.5 - 0.4 * x, 1.9 * x - 2.0, 0.105_66)
        })
        .collect()
}

fn met() -> Vec3 {
    Vec3::from_pt_phi(180.0, -2.7)
}

fn is_invalid_input<T>(result: Result<T, RjrError>) -> bool {
    matches!(result, Err(RjrError::InvalidInput { .. }))
}

fn assert_close(got: f64, want: f64, tolerance: f64, label: &str) {
    let scale = want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tolerance * scale,
        "{label}: {got} != {want}"
    );
}

// ============================================================================
// Multiplicity limits
// ============================================================================

#[test]
fn more_than_max_objects_is_rejected_even_without_a_trial_cap() {
    let mut t0 = JetsLepsIsrSolver::with_max_trials(u128::MAX);
    let mut t1 = LepsIsrSolver::with_max_trials(u128::MAX);

    let too_many_jets = EventInput::new(jets(MAX_JETS + 1), leptons(2), met());
    assert!(is_invalid_input(t0.solve(&too_many_jets)));

    let too_many_leptons = EventInput::new(jets(1), leptons(MAX_LEPTONS + 1), met());
    assert!(is_invalid_input(t0.solve(&too_many_leptons)));
    assert!(is_invalid_input(t1.solve(&too_many_leptons)));

    // Far beyond the width of the bit masks used by the search.
    let hundreds = EventInput::new(jets(300), leptons(300), met());
    assert!(is_invalid_input(t0.solve(&hundreds)));
    assert!(is_invalid_input(t1.solve(&hundreds)));
    let options = TraceOptions::new().with_max_trials(Some(u128::MAX));
    assert!(is_invalid_input(solve_traced(&hundreds, options)));
}

#[test]
fn leptonic_solver_accepts_any_number_of_jets_because_they_all_go_to_isr() {
    let many_jets = EventInput::new(jets(MAX_JETS + 30), leptons(3), met());
    let out = leps_isr::solve(&many_jets).unwrap();
    assert!(out.all_finite());

    let isr = many_jets
        .jets
        .iter()
        .fold(FourVector::ZERO, |sum, &jet| sum + jet);
    let one_jet = EventInput::new(vec![isr], leptons(3), met());
    let expected = leps_isr::solve(&one_jet).unwrap();
    assert_close(out.pt_isr, expected.pt_isr, 1e-9, "PTISR");
    assert_close(out.r_isr, expected.r_isr, 1e-9, "RISR");
    assert_close(out.m_perp, expected.m_perp, 1e-9, "Mperp");
}

#[test]
fn trial_caps_are_exact_at_the_documented_counts() {
    for (n_jets, n_leptons) in [(1, 1), (2, 0), (3, 2), (5, 1), (6, 3)] {
        let event = EventInput::new(jets(n_jets), leptons(n_leptons), met());
        let trials = (3u128.pow(n_jets as u32) - 2u128.pow(n_jets as u32)) << n_leptons;
        assert!(JetsLepsIsrSolver::with_max_trials(trials)
            .solve(&event)
            .is_ok());
        assert!(is_invalid_input(
            JetsLepsIsrSolver::with_max_trials(trials - 1).solve(&event)
        ));
    }
    for n_leptons in 2..8 {
        let event = EventInput::new(jets(2), leptons(n_leptons), met());
        let trials = 1u128 << n_leptons;
        assert!(LepsIsrSolver::with_max_trials(trials).solve(&event).is_ok());
        assert!(is_invalid_input(
            LepsIsrSolver::with_max_trials(trials - 1).solve(&event)
        ));
    }
}

#[test]
fn a_solver_stays_usable_after_rejected_and_larger_events() {
    let ordinary = EventInput::new(jets(4), leptons(2), met());
    let expected = jets_leps_isr::solve(&ordinary).unwrap();

    let mut solver = JetsLepsIsrSolver::new();
    let mut out = JetsLepsIsrOutput::default();
    let mut nan_met = ordinary.clone();
    nan_met.met = Vec3::new(f64::NAN, 0.0, 0.0);
    for interruption in [
        nan_met,
        EventInput::new(jets(7), leptons(4), met()),
        EventInput::new(jets(MAX_JETS + 1), leptons(0), met()),
        EventInput::new(jets(1), leptons(0), met()),
    ] {
        let _ = solver.solve_into(&interruption, &mut out);
        solver.solve_into(&ordinary, &mut out).unwrap();
        assert_eq!(out, expected);
    }
}

// ============================================================================
// Degenerate and unphysical kinematics
// ============================================================================

/// Four-vectors that break naive formulas but have finite components.
fn degenerate_vectors() -> Vec<(&'static str, FourVector)> {
    vec![
        ("all zero", FourVector::ZERO),
        ("negative zero", FourVector::new(-0.0, -0.0, -0.0, -0.0)),
        ("at rest", FourVector::new(0.0, 0.0, 0.0, 25.0)),
        ("along the beam", FourVector::new(0.0, 0.0, 80.0, 80.0)),
        ("along the MET", particle(60.0, 0.0, -2.7, 0.0)),
        ("against the MET", particle(60.0, 0.0, -2.7 + 3.0, 0.0)),
        ("spacelike", FourVector::new(50.0, 20.0, 10.0, 30.0)),
        (
            "momentum without energy",
            FourVector::new(50.0, 0.0, 0.0, 0.0),
        ),
        ("negative energy", FourVector::new(10.0, 5.0, 0.0, -40.0)),
        ("tiny", FourVector::new(1e-300, 1e-300, 0.0, 2e-300)),
        ("subnormal", FourVector::new(5e-324, 0.0, 0.0, 5e-324)),
        ("very forward", particle(30.0, 12.0, 0.4, 5.0)),
    ]
}

/// Solves `event` with both solvers and the trace. Each must either succeed or reject the input,
/// `all_finite` must tell whether any observable is NaN or infinite (as in a 0/0 mass ratio), and
/// the trace must reproduce the solver bit for bit.
fn assert_consistent(event: &EventInput, label: &str) {
    fn check<T: Debug>(result: Result<T, RjrError>, all_finite: fn(&T) -> bool, label: &str) {
        match result {
            Ok(out) => {
                let text = format!("{out:?}");
                let has_non_finite = text.contains("NaN") || text.contains("inf");
                assert_eq!(all_finite(&out), !has_non_finite, "{label}: {text}");
            }
            Err(err) => assert!(
                matches!(err, RjrError::InvalidInput { .. }),
                "{label}: {err:?}"
            ),
        }
    }
    let t0 = jets_leps_isr::solve(event);
    let traced = solve_traced(event, TraceOptions::default());
    let traced = traced.map(|trace| trace.phase4_observables.output);
    // Compared as text because NaN != NaN.
    assert_eq!(format!("{traced:?}"), format!("{t0:?}"), "{label}");
    check(t0, JetsLepsIsrOutput::all_finite, label);
    check(leps_isr::solve(event), LepsIsrOutput::all_finite, label);
}

#[test]
fn degenerate_four_vectors_are_solved_or_rejected() {
    for (name, vector) in degenerate_vectors() {
        for (other_name, other) in degenerate_vectors() {
            let label = format!("{name} + {other_name}");
            let mut with_jets = EventInput::new(jets(2), leptons(2), met());
            with_jets.jets.extend([vector, other]);
            with_jets.jet_is_btag = vec![false, true, false, true];
            assert_consistent(&with_jets, &label);

            let mut with_leptons = EventInput::new(jets(2), leptons(1), met());
            with_leptons.leptons.extend([vector, other]);
            assert_consistent(&with_leptons, &label);

            let nothing_else = EventInput::new(vec![vector], vec![other, vector], Vec3::ZERO);
            assert_consistent(&nothing_else, &label);
        }
    }
}

#[test]
fn identical_and_collinear_objects_are_solved_or_rejected() {
    let axis = particle(70.0, 0.4, 1.1, 0.0);
    let along_axis = Vec3::new(axis.px, axis.py, 0.0);
    for n in 2..6 {
        let copies = vec![axis; n];
        let scaled: Vec<FourVector> = (1..=n)
            .map(|i| FourVector::from_vect_m(axis.vect().scale(i as f64), 0.0))
            .collect();
        for missing in [Vec3::ZERO, along_axis, -along_axis, met()] {
            for objects in [&copies, &scaled] {
                let event = EventInput::new(objects.clone(), copies.clone(), missing);
                assert_consistent(&event, "everything on one axis");
                let event = EventInput::new(jets(3), objects.clone(), missing);
                assert_consistent(&event, "collinear leptons");
                let event = EventInput::new(objects.clone(), leptons(3), missing);
                assert_consistent(&event, "collinear jets");
            }
        }
    }
}

#[test]
fn non_finite_values_are_rejected_in_every_component() {
    let event = EventInput::new(jets(3), leptons(2), met());
    for bad in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for component in 0..4 {
            for is_jet in [true, false] {
                let mut broken = event.clone();
                let object = if is_jet {
                    &mut broken.jets[2]
                } else {
                    &mut broken.leptons[1]
                };
                let mut components = object.to_array();
                components[component] = bad;
                *object = FourVector::from_array(components);

                assert!(is_invalid_input(jets_leps_isr::solve(&broken)));
                assert!(is_invalid_input(leps_isr::solve(&broken)));
                assert!(is_invalid_input(solve_traced(
                    &broken,
                    TraceOptions::default()
                )));
            }
        }
        for component in 0..2 {
            let mut broken = event.clone();
            let mut components = broken.met.to_array();
            components[component] = bad;
            broken.met = Vec3::from_array(components);
            assert!(is_invalid_input(jets_leps_isr::solve(&broken)));
            assert!(is_invalid_input(leps_isr::solve(&broken)));
        }
    }
}

/// ROOT gives such objects `E = 0`, which would solve the event with a wrong vector.
#[test]
fn non_finite_polar_components_are_rejected() {
    let polar = [100.0, 0.3, -1.2, 5.0];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for component in 0..4 {
            let mut components = polar;
            components[component] = bad;
            let [pt, eta, phi, m] = components;
            let broken = FourVector::from_pt_eta_phi_m(pt, eta, phi, m);

            let mut event = EventInput::new(jets(3), leptons(2), met());
            event.jets[1] = broken;
            assert!(is_invalid_input(jets_leps_isr::solve(&event)));
            assert!(is_invalid_input(leps_isr::solve(&event)));

            let mut event = EventInput::new(jets(3), leptons(2), met());
            event.leptons[0] = broken;
            assert!(is_invalid_input(jets_leps_isr::solve(&event)));
            assert!(is_invalid_input(leps_isr::solve(&event)));
        }
    }
}

#[test]
fn observables_do_not_depend_on_object_order_or_azimuth() {
    let event = EventInput::new(jets(5), leptons(3), met());
    let expected = jets_leps_isr::solve(&event).unwrap();

    let mut reversed = event.clone();
    reversed.jets.reverse();
    reversed.leptons.reverse();

    let rotate = |x: f64, y: f64| {
        let (sin, cos) = 0.83f64.sin_cos();
        (cos * x - sin * y, sin * x + cos * y)
    };
    let mut rotated = event.clone();
    for p in rotated.jets.iter_mut().chain(&mut rotated.leptons) {
        (p.px, p.py) = rotate(p.px, p.py);
    }
    (rotated.met.x, rotated.met.y) = rotate(rotated.met.x, rotated.met.y);

    for (label, variant) in [("reversed", reversed), ("rotated", rotated)] {
        let out = jets_leps_isr::solve(&variant).unwrap();
        assert_close(out.pt_isr, expected.pt_isr, 1e-9, label);
        assert_close(out.r_isr, expected.r_isr, 1e-9, label);
        assert_close(out.m_perp, expected.m_perp, 1e-9, label);
        assert_close(out.gamma_t, expected.gamma_t, 1e-9, label);
        assert_eq!(out.n_jet_s, expected.n_jet_s, "{label}");
        assert_eq!(out.n_lep_a + out.n_lep_b, 3, "{label}");
    }
}

// ============================================================================
// Angle wrapping
// ============================================================================

#[test]
fn phi_mpi_pi_terminates_and_stays_in_range_for_any_angle() {
    use std::f64::consts::PI;

    for magnitude in [0.0, 3.0, PI, 7.0, 1e3, 9.9e3, 1e4, 1.1e4, 1e8] {
        for angle in [magnitude, -magnitude] {
            let wrapped = phi_mpi_pi(angle);
            assert!((-PI..PI).contains(&wrapped), "{angle} -> {wrapped}");
            assert_close(wrapped.cos(), angle.cos(), 1e-6, "cos of the wrapped angle");
            assert_close(wrapped.sin(), angle.sin(), 1e-6, "sin of the wrapped angle");
        }
    }
    // Stepping by 2 pi would never end for these.
    for angle in [1e17, -1e17, 1e300, f64::MAX, f64::MIN] {
        assert!((-PI..PI).contains(&phi_mpi_pi(angle)));
    }
    assert!(phi_mpi_pi(f64::NAN).is_nan());
    assert_eq!(phi_mpi_pi(f64::INFINITY), f64::INFINITY);
}

// ============================================================================
// Malformed serialized traces
// ============================================================================

#[cfg(feature = "serde")]
mod malformed_traces {
    use super::*;
    use hep_rjr::isr::EventTrace;
    use serde_json::Value;

    fn trace_with(edit: impl Fn(&mut Value)) -> Result<EventTrace, serde_json::Error> {
        let event = EventInput::new(jets(3), leptons(2), met());
        let trace = solve_traced(&event, TraceOptions::default()).unwrap();
        let mut json: Value = serde_json::from_str(&trace.to_json_string().unwrap()).unwrap();
        edit(&mut json);
        serde_json::from_value(json)
    }

    fn query_all_frames(trace: &EventTrace) -> Vec<Result<FourVector, RjrError>> {
        let n_nodes = trace.phase3_frame_tree.nodes.len();
        let pairs = (0..n_nodes).flat_map(|node| (0..n_nodes).map(move |frame| (node, frame)));
        pairs
            .map(|(node, frame)| trace.phase3_frame_tree.four_vector_in(node, frame))
            .collect()
    }

    #[test]
    fn cyclic_or_dangling_parents_give_unknown_frame_instead_of_hanging() {
        let intact = trace_with(|_| {}).unwrap();
        assert!(query_all_frames(&intact).iter().all(Result::is_ok));

        let own_parent = trace_with(|json| {
            json["phase3_frame_tree"]["nodes"][2]["parent"] = 2.into();
        });
        let cycle = trace_with(|json| {
            json["phase3_frame_tree"]["nodes"][1]["parent"] = 2.into();
            json["phase3_frame_tree"]["nodes"][2]["parent"] = 1.into();
        });
        let dangling = trace_with(|json| {
            json["phase3_frame_tree"]["nodes"][2]["parent"] = 9999.into();
        });
        for broken in [own_parent, cycle, dangling] {
            let results = query_all_frames(&broken.unwrap());
            assert!(results.iter().any(Result::is_err));
            for result in results {
                assert!(matches!(result, Ok(_) | Err(RjrError::UnknownFrame { .. })));
            }
        }
    }

    #[test]
    fn out_of_range_frames_are_unknown() {
        let trace = trace_with(|_| {}).unwrap();
        let n_nodes = trace.phase3_frame_tree.nodes.len();
        for (node, frame) in [(n_nodes, 0), (0, n_nodes), (usize::MAX, usize::MAX)] {
            assert!(matches!(
                trace.phase3_frame_tree.four_vector_in(node, frame),
                Err(RjrError::UnknownFrame { .. })
            ));
        }
    }
}

// ============================================================================
// Columnar batches
// ============================================================================

#[cfg(feature = "columns")]
mod columnar {
    use super::*;
    use hep_columns::vectors::{OwnedParticles, Particles};
    use hep_columns::JaggedSlice;
    use hep_rjr::columns::{
        solve_jets_leps_isr_columns, solve_jets_leps_isr_columns_lenient,
        solve_jets_leps_isr_columns_masked, solve_jets_leps_isr_columns_with_policy,
        solve_leps_isr_columns, solve_leps_isr_columns_lenient, solve_leps_isr_columns_masked,
        BatchErrorPolicy,
    };

    const N_EVENTS: usize = 40;

    struct Events {
        jets: OwnedParticles<f64>,
        leptons: OwnedParticles<f64>,
        met_pt: Vec<f64>,
        met_phi: Vec<f64>,
    }

    fn push_event(collection: &mut OwnedParticles<f64>, n: usize, seed: usize) {
        for i in 0..n {
            let x = (seed * 7 + i) as f64;
            collection.pt.push(20.0 + (x * 37.0) % 160.0);
            collection.eta.push((x * 1.7) % 4.0 - 2.0);
            collection.phi.push((x * 2.3) % 6.2 - 3.1);
            collection
                .mass
                .get_or_insert_default()
                .push((x * 3.1) % 12.0);
        }
        collection.offsets.push(collection.pt.len());
    }

    /// Events with 0 to 5 jets and 0 to 3 leptons.
    fn events() -> Events {
        let mut events = Events {
            jets: OwnedParticles::default(),
            leptons: OwnedParticles::default(),
            met_pt: Vec::new(),
            met_phi: Vec::new(),
        };
        for event in 0..N_EVENTS {
            push_event(&mut events.jets, event % 6, event);
            push_event(&mut events.leptons, (event / 2) % 4, event + 1000);
            events.met_pt.push(60.0 + event as f64);
            events.met_phi.push((event as f64 * 0.9) % 6.2 - 3.1);
        }
        events
    }

    fn first_event_with_jets_and_leptons(events: &Events, after: usize) -> usize {
        (after..N_EVENTS)
            .find(|&event| {
                let n_jets = events.jets.offsets[event + 1] - events.jets.offsets[event];
                let n_leptons = events.leptons.offsets[event + 1] - events.leptons.offsets[event];
                n_jets >= 2 && n_leptons >= 2
            })
            .unwrap()
    }

    #[test]
    fn bad_rows_fail_fast_at_the_lowest_index_or_become_invalid() {
        let clean = events();
        let mut broken = events();
        let first_bad = first_event_with_jets_and_leptons(&broken, 5);
        let second_bad = first_event_with_jets_and_leptons(&broken, first_bad + 1);
        broken.met_pt[second_bad] = f64::NAN;
        broken.jets.eta[broken.jets.offsets[first_bad]] = f64::INFINITY;

        let jets = broken.jets.as_view();
        let leptons = broken.leptons.as_view();
        for err in [
            solve_jets_leps_isr_columns(jets, None, leptons, &broken.met_pt, &broken.met_phi)
                .unwrap_err(),
            solve_leps_isr_columns(jets, leptons, &broken.met_pt, &broken.met_phi).unwrap_err(),
        ] {
            let RjrError::InvalidInput { message } = err else {
                panic!("unexpected error {err:?}");
            };
            assert!(
                message.starts_with(&format!("event {first_bad}: ")),
                "{message}"
            );
        }

        let expected = solve_jets_leps_isr_columns(
            clean.jets.as_view(),
            None,
            clean.leptons.as_view(),
            &clean.met_pt,
            &clean.met_phi,
        )
        .unwrap();
        let lenient = solve_jets_leps_isr_columns_lenient(
            jets,
            None,
            leptons,
            &broken.met_pt,
            &broken.met_phi,
        )
        .unwrap();
        for event in 0..N_EVENTS {
            if event == first_bad || event == second_bad {
                assert!(expected.valid[event] && !lenient.valid[event]);
                assert!(lenient.r_isr[event].is_nan());
                continue;
            }
            assert_eq!(lenient.valid[event], expected.valid[event]);
            assert_eq!(
                lenient.r_isr[event].to_bits(),
                expected.r_isr[event].to_bits()
            );
        }
        let lenient =
            solve_leps_isr_columns_lenient(jets, leptons, &broken.met_pt, &broken.met_phi).unwrap();
        assert!(!lenient.valid[first_bad] && !lenient.valid[second_bad]);
    }

    #[test]
    fn a_mask_hides_bad_rows_and_must_have_one_entry_per_event() {
        let mut broken = events();
        let bad = first_event_with_jets_and_leptons(&broken, 0);
        broken.met_phi[bad] = f64::NEG_INFINITY;
        let jets = broken.jets.as_view();
        let leptons = broken.leptons.as_view();
        let solve = |mask: &[bool]| {
            solve_jets_leps_isr_columns_masked(
                jets,
                None,
                leptons,
                &broken.met_pt,
                &broken.met_phi,
                mask,
            )
        };

        let mut mask = vec![true; N_EVENTS];
        assert!(is_invalid_input(solve(&mask)));
        mask[bad] = false;
        let out = solve(&mask).unwrap();
        assert!(!out.valid[bad] && out.valid_count() > 0);

        let nothing = solve(&[false; N_EVENTS]).unwrap();
        assert_eq!((nothing.len(), nothing.valid_count()), (N_EVENTS, 0));
        assert_eq!(nothing.index_jet_s.offsets, vec![0; N_EVENTS + 1]);

        for wrong_length in [0, N_EVENTS - 1, N_EVENTS + 1] {
            let mask = vec![true; wrong_length];
            assert!(matches!(solve(&mask), Err(RjrError::ShapeMismatch { .. })));
            assert!(matches!(
                solve_leps_isr_columns_masked(
                    jets,
                    leptons,
                    &broken.met_pt,
                    &broken.met_phi,
                    &mask
                ),
                Err(RjrError::ShapeMismatch { .. })
            ));
        }
    }

    #[test]
    fn mismatched_event_counts_are_rejected_under_both_policies() {
        let events = events();
        let jets = events.jets.as_view();
        let leptons = events.leptons.as_view();
        let btag_values = vec![false; events.jets.len()];
        let btags = JaggedSlice::try_new(&events.jets.offsets, &btag_values).unwrap();
        // Same number of events and flags, but attached to the wrong jets.
        let mut shifted_offsets = events.jets.offsets.clone();
        shifted_offsets[2] += 1;
        let shifted = JaggedSlice::try_new(&shifted_offsets, &btag_values).unwrap();

        for policy in [BatchErrorPolicy::FailFast, BatchErrorPolicy::MarkInvalid] {
            let solve = |btags, met_pt: &[f64], met_phi: &[f64]| {
                solve_jets_leps_isr_columns_with_policy(
                    jets, btags, leptons, met_pt, met_phi, None, policy,
                )
            };
            assert!(solve(Some(btags), &events.met_pt, &events.met_phi).is_ok());
            for result in [
                solve(Some(shifted), &events.met_pt, &events.met_phi),
                solve(None, &events.met_pt[1..], &events.met_phi),
                solve(None, &events.met_pt, &events.met_phi[1..]),
                solve(None, &[], &[]),
            ] {
                assert!(matches!(result, Err(RjrError::ShapeMismatch { .. })));
            }
        }
    }

    #[test]
    fn sliced_columns_give_the_same_rows_as_the_full_batch() {
        let events = events();
        let btag_values: Vec<bool> = (0..events.jets.len()).map(|jet| jet % 3 == 0).collect();
        let full = solve_jets_leps_isr_columns(
            events.jets.as_view(),
            Some(JaggedSlice::try_new(&events.jets.offsets, &btag_values).unwrap()),
            events.leptons.as_view(),
            &events.met_pt,
            &events.met_phi,
        )
        .unwrap();

        // The offsets of a slice start above zero and point into the full flat columns.
        fn slice(particles: &OwnedParticles<f64>, first: usize, last: usize) -> Particles<'_, f64> {
            Particles::try_new(
                &particles.offsets[first..=last],
                &particles.pt,
                &particles.eta,
                &particles.phi,
                particles.mass.as_deref(),
            )
            .unwrap()
        }
        for (first, last) in [(0, 0), (3, 4), (7, 29), (N_EVENTS, N_EVENTS)] {
            let btags =
                JaggedSlice::try_new(&events.jets.offsets[first..=last], &btag_values).unwrap();
            let sliced = solve_jets_leps_isr_columns(
                slice(&events.jets, first, last),
                Some(btags),
                slice(&events.leptons, first, last),
                &events.met_pt[first..last],
                &events.met_phi[first..last],
            )
            .unwrap();
            assert_eq!(sliced.len(), last - first);
            assert_eq!(sliced.valid, full.valid[first..last]);
            assert_eq!(sliced.n_bjet_s, full.n_bjet_s[first..last]);
            for row in 0..sliced.len() {
                assert_eq!(
                    sliced.r_isr[row].to_bits(),
                    full.r_isr[first + row].to_bits()
                );
                let full_offsets = &full.index_jet_s.offsets;
                let full_range = full_offsets[first + row]..full_offsets[first + row + 1];
                let offsets = &sliced.index_jet_s.offsets;
                assert_eq!(
                    sliced.index_jet_s.values[offsets[row]..offsets[row + 1]],
                    full.index_jet_s.values[full_range]
                );
            }
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn parallel_runners_match_sequential_results_and_errors() {
        use hep_rjr::columns::{
            solve_jets_leps_isr_columns_par, solve_jets_leps_isr_columns_par_lenient,
            solve_leps_isr_columns_par, solve_leps_isr_columns_par_lenient,
        };

        let clean = events();
        let mut broken = events();
        for after in [2, 11, 23] {
            let bad = first_event_with_jets_and_leptons(&broken, after);
            broken.met_pt[bad] = f64::NAN;
        }
        for events in [&clean, &broken] {
            let jets = events.jets.as_view();
            let leptons = events.leptons.as_view();
            let (met_pt, met_phi) = (&events.met_pt, &events.met_phi);
            assert_eq!(
                solve_jets_leps_isr_columns_par(jets, None, leptons, met_pt, met_phi),
                solve_jets_leps_isr_columns(jets, None, leptons, met_pt, met_phi)
            );
            assert_eq!(
                solve_jets_leps_isr_columns_par_lenient(jets, None, leptons, met_pt, met_phi),
                solve_jets_leps_isr_columns_lenient(jets, None, leptons, met_pt, met_phi)
            );
            assert_eq!(
                solve_leps_isr_columns_par(jets, leptons, met_pt, met_phi),
                solve_leps_isr_columns(jets, leptons, met_pt, met_phi)
            );
            assert_eq!(
                solve_leps_isr_columns_par_lenient(jets, leptons, met_pt, met_phi),
                solve_leps_isr_columns_lenient(jets, leptons, met_pt, met_phi)
            );
        }
    }
}
