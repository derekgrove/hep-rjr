//! Adversarial tests of the decay-tree engine and the toy generator: degenerate
//! multiplicities and momenta, unsatisfiable constraints, search limits, corrupted
//! JSON, batch error reporting and workspace reuse.

use hep_rjr::engine::{
    CombinatoricJigsawTrace, CombinatoricObject, CombinatoricSearchMode, EngineTraceOptions,
    EventData, FrameId, GroupId, InvisibleRule, InvisibleRuleContext, JigsawId, JigsawOverride,
    LabTree, SolvedTree, TreeBuilder,
};
use hep_rjr::gen::{GenTree, GenTreeBuilder, MomentumSpec, SeededRng};
use hep_rjr::{FourVector, RjrError, Vec3};

/// A lab frame decaying to `A` and `B`, which share one combinatoric group.
struct TwoBins {
    tree: LabTree,
    group: GroupId,
    split: JigsawId,
    a: FrameId,
    b: FrameId,
}

/// Splits objects between `A` and `B` by minimizing `M(A)^2 + M(B)^2`, with the
/// given `(min_elements, exclusive)` constraints.
fn two_bins(
    constraints: [(usize, bool); 2],
    search_mode: CombinatoricSearchMode,
) -> Result<TwoBins, RjrError> {
    two_bins_with(constraints, |builder, split| {
        builder.set_comb_search_mode(split, search_mode).map(drop)
    })
}

/// [`two_bins`] with further settings of the builder and its jigsaw.
fn two_bins_with(
    constraints: [(usize, bool); 2],
    configure: impl FnOnce(&mut TreeBuilder, JigsawId) -> Result<(), RjrError>,
) -> Result<TwoBins, RjrError> {
    let mut builder = TreeBuilder::new("LAB");
    let x = builder.add_decay_frame("X", builder.lab_frame())?;
    let a = builder.add_visible_frame("A", x)?;
    let b = builder.add_visible_frame("B", x)?;
    let group = builder.add_combinatoric_group("OBJECTS");
    let split = builder.add_min_masses_sq_comb_jigsaw("SPLIT", group, 2, 2)?;
    for (slot, (frame, (min_elements, exclusive))) in
        [a, b].into_iter().zip(constraints).enumerate()
    {
        builder.add_frame_to_group(group, frame)?;
        builder.set_min_elements(group, frame, min_elements, exclusive)?;
        builder.add_comb_frame(split, frame, slot)?;
        builder.add_object_frame(split, frame, slot)?;
    }
    configure(&mut builder, split)?;
    let tree = builder.build()?;
    Ok(TwoBins {
        tree,
        group,
        split,
        a,
        b,
    })
}

impl TwoBins {
    fn event(&self, objects: &[FourVector]) -> EventData {
        let mut event = EventData::new();
        event.set_combinatoric(self.group, objects);
        event
    }

    /// Indices of the objects assigned to `A` and to `B`.
    fn assignment(&self, solved: &SolvedTree) -> [Vec<usize>; 2] {
        [self.a, self.b].map(|frame| solved.frame_elements(self.group, frame).unwrap())
    }

    /// Solves `objects` and returns the trace of the only combinatoric jigsaw too.
    fn trace(&self, objects: &[FourVector]) -> (SolvedTree, CombinatoricJigsawTrace) {
        let options = EngineTraceOptions::default();
        let (solved, mut trace) = self
            .tree
            .analyze_traced(&self.event(objects), options)
            .unwrap();
        (solved, trace.combinatoric_jigsaws.remove(0))
    }
}

const EXHAUSTIVE: CombinatoricSearchMode = CombinatoricSearchMode::Exhaustive;

/// Everything a solved event contains, to the last bit of every number.
fn fingerprint(solved: &SolvedTree) -> String {
    format!("{solved:?}")
}

#[track_caller]
fn assert_close(a: FourVector, b: FourVector, tolerance: f64) {
    let d = a - b;
    let largest = [d.px, d.py, d.pz, d.e]
        .map(f64::abs)
        .into_iter()
        .fold(0.0, f64::max);
    assert!(largest <= tolerance, "{a:?} != {b:?}");
}

/// `n` objects of energies up to about `scale`, in random directions.
fn random_objects(rng: &mut SeededRng, n: usize, scale: f64) -> Vec<FourVector> {
    let mut component = |max: f64| rng.uniform(-max, max);
    (0..n)
        .map(|_| {
            let p = Vec3::new(component(scale), component(scale), component(scale));
            FourVector::from_vect_m(p, component(scale).abs() * 0.1)
        })
        .collect()
}

// ----------------------------------------------------------------------
// Scheduling
// ----------------------------------------------------------------------

#[derive(Debug)]
struct CopyParent;

impl InvisibleRule for CopyParent {
    fn n_invisible(&self) -> usize {
        1
    }
    fn n_visible(&self) -> usize {
        1
    }
    fn solve(
        &self,
        ctx: &InvisibleRuleContext<'_>,
        out: &mut [FourVector],
    ) -> Result<(), RjrError> {
        out[0] = ctx.parent();
        Ok(())
    }
}

/// `X -> I0 .. In`, one invisible group and jigsaw each; jigsaw `i` depends on
/// the invisible frame of jigsaw `depends_on[i]`.
fn chain_of_invisible_groups(depends_on: &[Option<usize>]) -> Result<LabTree, RjrError> {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let x = b.add_decay_frame("X", lab)?;
    let v = b.add_visible_frame("V", x)?;
    let mut frames = Vec::new();
    let mut jigsaws = Vec::new();
    for i in 0..depends_on.len() {
        let frame = b.add_invisible_frame(format!("I{i}"), x)?;
        let group = b.add_invisible_group(format!("G{i}"));
        b.add_frame_to_group(group, frame)?;
        frames.push(frame);
        jigsaws.push(b.add_invisible_jigsaw(format!("J{i}"), group, CopyParent)?);
    }
    for (&jigsaw, dependency) in jigsaws.iter().zip(depends_on) {
        let frame = dependency.map_or(v, |i| frames[i]);
        b.add_inv_dependency_frame(jigsaw, frame, 0)?;
    }
    b.build()
}

#[test]
fn cyclic_invisible_dependencies_are_an_error_not_a_stack_overflow() {
    for cycle in [
        vec![Some(1), Some(0)],
        vec![Some(1), Some(2), Some(0)],
        vec![None, Some(2), Some(3), Some(1)],
    ] {
        let err = chain_of_invisible_groups(&cycle).unwrap_err();
        assert!(
            matches!(&err, RjrError::InvalidConfiguration { message }
                if message.contains("unresolvable dependency cycle")),
            "{cycle:?}: {err}"
        );
    }

    // The same frames without the closing link are fine, in dependency order.
    let tree = chain_of_invisible_groups(&[Some(1), Some(2), None]).unwrap();
    assert_eq!(
        tree.execution_order(),
        [JigsawId(2), JigsawId(1), JigsawId(0)]
    );
}

// ----------------------------------------------------------------------
// Combinatoric searches
// ----------------------------------------------------------------------

/// Overflowing objects score NaN next to finite ones, which made the beam's sort
/// panic for want of a total order.
#[test]
fn beam_search_ranks_overflowing_partitions_last() {
    let bins = two_bins([(0, false); 2], CombinatoricSearchMode::Beam { width: 64 }).unwrap();
    let mut rng = SeededRng::new(7);
    for _ in 0..400 {
        let event = bins.event(&random_objects(&mut rng, 9, 4e153));
        let solved = bins.tree.analyze(&event).unwrap();
        let mut assigned = bins.assignment(&solved).concat();
        assigned.sort_unstable();
        assert_eq!(assigned, Vec::from_iter(0..9));
    }
}

/// Error message of an [`RjrError::InvalidInput`].
#[track_caller]
fn invalid_input<T: std::fmt::Debug>(result: Result<T, RjrError>) -> String {
    match result.unwrap_err() {
        RjrError::InvalidInput { message } => message,
        other => panic!("{other:?}"),
    }
}

/// The sums of huge minimum counts used to wrap around to small ones, or to panic
/// with overflow checks.
#[test]
fn huge_minimum_counts_cannot_be_met_by_any_event() {
    const HALF: usize = usize::MAX / 2 + 1;
    let mut rng = SeededRng::new(3);
    let objects = random_objects(&mut rng, 4, 50.0);
    for counts in [[HALF, HALF], [usize::MAX, 1], [usize::MAX, usize::MAX]] {
        for exclusive in [false, true] {
            let bins = two_bins(
                counts.map(|count| (count, exclusive)),
                CombinatoricSearchMode::Exhaustive,
            )
            .unwrap();
            for n in 0..=objects.len() {
                let message = invalid_input(bins.tree.analyze(&bins.event(&objects[..n])));
                assert!(
                    message.contains(&format!("at least {} input objects", usize::MAX)),
                    "{message}"
                );
            }
        }
    }

    // The same with both counts inside one partition, {A, B} | C.
    let mut b = TreeBuilder::new("LAB");
    let x = b.add_decay_frame("X", b.lab_frame()).unwrap();
    let group = b.add_combinatoric_group("OBJECTS");
    let frames = ["A", "B", "C"].map(|name| b.add_visible_frame(name, x).unwrap());
    for (frame, count) in frames.into_iter().zip([HALF, HALF, 0]) {
        b.add_frame_to_group(group, frame).unwrap();
        b.set_min_elements(group, frame, count, false).unwrap();
    }
    for slots in [[&frames[..2], &frames[2..]], [&frames[..1], &frames[1..2]]] {
        let split = b
            .add_min_masses_sq_comb_jigsaw("SPLIT", group, 2, 2)
            .unwrap();
        for (slot, members) in slots.into_iter().enumerate() {
            for &frame in members {
                b.add_comb_frame(split, frame, slot).unwrap();
                b.add_object_frame(split, frame, slot).unwrap();
            }
        }
    }
    let tree = b.build().unwrap();
    let mut event = EventData::new();
    event.set_combinatoric(group, &objects);
    let message = invalid_input(tree.analyze(&event));
    assert!(message.contains("requires at least"), "{message}");
}

/// `n` objects can be shared out if they reach the sum of the minimum counts, and
/// match it exactly if both counts are exclusive.
#[test]
fn minimum_counts_decide_which_multiplicities_are_solvable() {
    let mut rng = SeededRng::new(11);
    let objects = random_objects(&mut rng, 6, 80.0);
    let constraints = [
        [(0, false), (0, false)],
        [(1, false), (1, false)],
        [(2, true), (1, false)],
        [(0, true), (3, false)],
        [(2, true), (1, true)],
        [(0, true), (0, true)],
    ];
    for [(min_a, exact_a), (min_b, exact_b)] in constraints {
        for mode in [EXHAUSTIVE, CombinatoricSearchMode::Beam { width: 8 }] {
            let bins = two_bins([(min_a, exact_a), (min_b, exact_b)], mode).unwrap();
            let required = min_a + min_b;
            for n in 0..=objects.len() {
                let result = bins.tree.analyze(&bins.event(&objects[..n]));
                if n < required {
                    let message = invalid_input(result);
                    let expected = format!("requires at least {required} input objects, got {n}");
                    assert!(message.contains(&expected), "{message}");
                    continue;
                }
                if exact_a && exact_b && n > required {
                    let message = invalid_input(result);
                    let expected = format!("requires exactly {required} input objects, got {n}");
                    assert!(message.contains(&expected), "{message}");
                    continue;
                }

                let solved = result.unwrap();
                let [in_a, in_b] = bins.assignment(&solved);
                for (count, min, exact) in
                    [(in_a.len(), min_a, exact_a), (in_b.len(), min_b, exact_b)]
                {
                    assert!(count == min || (count > min && !exact), "{count} for {min}");
                }
                let mut assigned = [in_a.clone(), in_b.clone()].concat();
                assigned.sort_unstable();
                assert_eq!(assigned, Vec::from_iter(0..n), "each object once");
                for (frame, members) in [(bins.a, in_a), (bins.b, in_b)] {
                    let mut sum = FourVector::ZERO;
                    for &i in &members {
                        sum += objects[i];
                        assert_eq!(solved.element_frame(bins.group, i).unwrap(), Some(frame));
                    }
                    assert_close(solved.four_vector(frame).unwrap(), sum, 1e-9);
                }
            }
        }
    }
}

#[test]
fn an_event_without_objects_leaves_every_frame_empty() {
    let bins = two_bins([(0, false); 2], EXHAUSTIVE).unwrap();
    let solved = bins.tree.analyze(&bins.event(&[])).unwrap();
    for frame in solved.frames() {
        assert_eq!(solved.four_vector(frame.id).unwrap(), FourVector::ZERO);
        assert_eq!(solved.mass(frame.id).unwrap(), 0.0);
    }
    assert_eq!(bins.assignment(&solved), [Vec::<usize>::new(), Vec::new()]);
    assert_eq!(solved.element_frame(bins.group, 0).unwrap(), None);

    // Not mentioning the group is the same as an empty list.
    let unmentioned = bins.tree.analyze(&EventData::new()).unwrap();
    assert_eq!(fingerprint(&unmentioned), fingerprint(&solved));
}

#[test]
fn a_single_object_goes_to_the_first_frame_that_may_take_it() {
    let object = FourVector::new(3.0, -4.0, 12.0, 20.0);
    // Both partitions have the same metric; the lowest code, all in A, wins.
    let bins = two_bins([(0, false); 2], EXHAUSTIVE).unwrap();
    let (solved, trace) = bins.trace(&[object]);
    assert_eq!(bins.assignment(&solved), [vec![0], vec![]]);
    assert_eq!((trace.winner_code, trace.candidates.len()), (0, 2));
    assert_eq!(trace.candidates[0].metric, trace.candidates[1].metric);
    assert_eq!(solved.four_vector(bins.b).unwrap(), FourVector::ZERO);

    let bins = two_bins([(0, false), (1, false)], EXHAUSTIVE).unwrap();
    let (solved, trace) = bins.trace(&[object]);
    assert_eq!(bins.assignment(&solved), [vec![], vec![0]]);
    assert_eq!((trace.winner_code, trace.candidates.len()), (1, 1));

    // Two groups, one object: jets are required, leptons are not.
    let (tree, h) = LabTree::jets_leps_isr();
    let mut event = EventData::new();
    event.set_combinatoric(h.comb_l, &[object]);
    let message = invalid_input(tree.analyze(&event));
    assert!(
        message.contains("at least 1 input objects, got 0"),
        "{message}"
    );
    event.set_combinatoric(h.comb_j, &[object]);
    event.set_combinatoric(h.comb_l, &[]);
    let solved = tree.analyze(&event).unwrap();
    assert_eq!(solved.element_frame(h.comb_j, 0).unwrap(), Some(h.isr));
    assert_close(solved.four_vector(h.isr).unwrap(), object, 1e-12);
    assert_eq!(solved.four_vector(h.s).unwrap(), FourVector::ZERO);
}

/// Compares the search with all partitions, enumerated and scored here.
#[test]
fn exhaustive_search_finds_the_best_viable_partition() {
    let mut rng = SeededRng::new(23);
    for (constraints, n) in [
        ([(0, false), (0, false)], 7),
        ([(2, false), (1, false)], 6),
        ([(2, true), (1, false)], 7),
        ([(3, true), (3, true)], 6),
    ] {
        let bins = two_bins(constraints, EXHAUSTIVE).unwrap();
        for _ in 0..20 {
            let objects = random_objects(&mut rng, n, 100.0);
            let score = |in_b: usize| {
                let mut sums = [FourVector::ZERO; 2];
                for (i, &p) in objects.iter().enumerate() {
                    sums[in_b >> i & 1] += p;
                }
                sums[0].m2() + sums[1].m2()
            };
            let viable: Vec<usize> = (0..1usize << n)
                .filter(|in_b| {
                    let n_b = in_b.count_ones() as usize;
                    [n - n_b, n_b]
                        .into_iter()
                        .zip(constraints)
                        .all(|(count, (min, exact))| count == min || (count > min && !exact))
                })
                .collect();
            let best = viable
                .iter()
                .map(|&code| score(code))
                .fold(f64::INFINITY, f64::min);

            let (solved, trace) = bins.trace(&objects);
            let tried: Vec<usize> = trace.candidates.iter().map(|c| c.code).collect();
            assert_eq!(tried, viable);
            assert!((score(trace.winner_code) - best).abs() <= 1e-9 * best);
            assert!(trace
                .candidates
                .iter()
                .all(|c| c.metric >= trace.winner_metric));
            let in_b = (0..n).filter(|i| trace.winner_code >> i & 1 == 1);
            assert_eq!(bins.assignment(&solved)[1], Vec::from_iter(in_b));
        }
    }
}

#[test]
fn a_wide_beam_equals_exhaustive_search_and_a_narrow_one_respects_constraints() {
    let mut rng = SeededRng::new(31);
    let constraints = [(2, false), (1, false)];
    let beam = |width| two_bins(constraints, CombinatoricSearchMode::Beam { width }).unwrap();
    let exhaustive = two_bins(constraints, EXHAUSTIVE).unwrap();
    let (complete, huge, greedy) = (beam(1 << 7), beam(usize::MAX), beam(1));
    for n in 3..=8 {
        for _ in 0..10 {
            let objects = random_objects(&mut rng, n, 100.0);
            let (best, best_trace) = exhaustive.trace(&objects);
            for wide in [&complete, &huge] {
                let (solved, trace) = wide.trace(&objects);
                // Exchanging A and B gives the same metric if both have enough
                // objects; the two searches may then choose either.
                if trace.winner_code == best_trace.winner_code {
                    assert_eq!(fingerprint(&solved), fingerprint(&best));
                } else {
                    let [in_a, in_b] = wide.assignment(&solved);
                    assert_eq!([in_b, in_a], exhaustive.assignment(&best));
                }
                assert_eq!(
                    trace.winner_metric.to_bits(),
                    best_trace.winner_metric.to_bits()
                );
            }
            let (solved, trace) = greedy.trace(&objects);
            assert!(trace.winner_metric >= best_trace.winner_metric);
            let [in_a, in_b] = greedy.assignment(&solved);
            assert!(in_a.len() >= 2 && !in_b.is_empty() && in_a.len() + in_b.len() == n);
        }
    }
    assert!(two_bins(constraints, CombinatoricSearchMode::Beam { width: 0 }).is_err());
}

#[test]
fn the_trial_limit_is_inclusive_and_only_binds_enumeration() {
    let with_limit = |limit: usize, mode| {
        two_bins_with([(0, false); 2], |b, split| {
            b.set_max_combinatoric_trials(limit)?;
            b.set_comb_search_mode(split, mode).map(drop)
        })
    };
    let mut rng = SeededRng::new(41);
    let objects = random_objects(&mut rng, 70, 100.0);

    let exact = with_limit(1 << 10, EXHAUSTIVE).unwrap();
    let (_, trace) = exact.trace(&objects[..10]);
    assert_eq!(trace.candidates.len(), 1 << 10);
    let message = invalid_input(exact.tree.analyze(&exact.event(&objects[..11])));
    assert!(
        message.contains("2^11 = 2048 exceeds limit 1024"),
        "{message}"
    );
    let short = with_limit((1 << 10) - 1, EXHAUSTIVE).unwrap();
    let message = invalid_input(short.tree.analyze(&short.event(&objects[..10])));
    assert!(
        message.contains("2^10 = 1024 exceeds limit 1023"),
        "{message}"
    );
    assert!(with_limit(0, EXHAUSTIVE).is_err());

    // More than 20 objects: refused before any trial, also when 2^n overflows.
    let unlimited = with_limit(usize::MAX, EXHAUSTIVE).unwrap();
    for (n, bins) in [
        (21, &exact),
        (40, &exact),
        (64, &unlimited),
        (70, &unlimited),
    ] {
        let message = invalid_input(bins.tree.analyze(&bins.event(&objects[..n])));
        let reason = if n < 64 {
            "exceeds limit"
        } else {
            "overflows usize"
        };
        assert!(message.contains(reason), "{n}: {message}");
    }

    // A beam is not limited, even where the assignment codes no longer fit.
    let beam = with_limit(1, CombinatoricSearchMode::Beam { width: 4 }).unwrap();
    for n in [21, 40, 64, 70] {
        let (solved, trace) = beam.trace(&objects[..n]);
        let mut assigned = beam.assignment(&solved).concat();
        assigned.sort_unstable();
        assert_eq!(assigned, Vec::from_iter(0..n));
        let in_b = (0..n).filter(|&i| trace.winner_assignments[i] == 1);
        assert_eq!(beam.assignment(&solved)[1], Vec::from_iter(in_b));
    }
}

#[test]
fn unsatisfiable_charges_and_tags_are_input_errors() {
    let p = FourVector::new(10.0, 20.0, -5.0, 30.0);
    let q = FourVector::new(5.0, -10.0, 15.0, 30.0);
    let objects = [
        CombinatoricObject::with_charge_and_tags(p, 1, 0b01),
        CombinatoricObject::with_charge_and_tags(q, 1, 0b10),
        CombinatoricObject::with_charge_and_tags(p + q, -1, 0b01),
    ];
    type Configure = fn(&mut TreeBuilder, JigsawId) -> Result<&mut TreeBuilder, RjrError>;
    let cases: [(Configure, Option<[&[usize]; 2]>); 6] = [
        // Charges: A has 1 only without 2 (or with all), never 3.
        (|b, j| b.set_comb_charge(j, 0, 3), None),
        (|b, j| b.set_comb_charge(j, 0, -1), Some([&[2], &[0, 1]])),
        // Tag 0b10 is only on object 1, and tag 0b100 on none.
        (|b, j| b.set_comb_required_tags(j, 0, 0b100), None),
        (
            |b, j| b.set_comb_forbidden_tags(j, 0, 0b01),
            Some([&[1], &[0, 2]]),
        ),
        (
            |b, j| {
                b.set_comb_forbidden_tags(j, 0, 0b10)?;
                b.set_comb_forbidden_tags(j, 1, 0b10)
            },
            None,
        ),
        (
            |b, j| {
                b.set_comb_required_tags(j, 1, 0b10)?;
                b.set_comb_forbidden_tags(j, 1, 0b10)
            },
            None,
        ),
    ];
    for (i, (configure, expected)) in cases.into_iter().enumerate() {
        for mode in [EXHAUSTIVE, CombinatoricSearchMode::Beam { width: 8 }] {
            let bins = two_bins_with([(1, false); 2], |b, split| {
                configure(b, split)?;
                b.set_comb_search_mode(split, mode).map(drop)
            })
            .unwrap();
            let mut event = EventData::new();
            event.set_combinatoric_objects(bins.group, &objects);
            let result = bins.tree.analyze(&event);
            match expected {
                Some([in_a, in_b]) => {
                    assert_eq!(bins.assignment(&result.unwrap()), [in_a, in_b], "case {i}");
                }
                None => {
                    let message = invalid_input(result);
                    assert!(message.contains("found no"), "case {i}: {message}");
                }
            }
        }
    }
}

#[test]
fn overrides_take_every_valid_code_and_no_other() {
    let bins = two_bins([(1, false), (0, false)], EXHAUSTIVE).unwrap();
    let mut rng = SeededRng::new(53);
    let objects = random_objects(&mut rng, 4, 60.0);
    let event = bins.event(&objects);
    let solve = |overrides: &[JigsawOverride]| {
        bins.tree
            .analyze_with_override(&event, overrides, EngineTraceOptions::default())
    };
    let (best, best_trace) = bins.trace(&objects);

    for code in 0..1 << 4 {
        let result = solve(&[JigsawOverride::new(bins.split, code)]);
        if code == 0b1111 {
            let err = result.unwrap_err();
            assert!(
                matches!(err, RjrError::InvalidOverride { .. }),
                "A is empty: {err}"
            );
            continue;
        }
        let (solved, trace) = result.unwrap();
        let in_b = (0..4).filter(|i| code >> i & 1 == 1);
        assert_eq!(bins.assignment(&solved)[1], Vec::from_iter(in_b));
        let trace = &trace.combinatoric_jigsaws[0];
        assert!(trace.overridden && trace.winner_code == code);
        assert!(trace.winner_metric >= best_trace.winner_metric);
        if code == best_trace.winner_code {
            assert_eq!(fingerprint(&solved), fingerprint(&best));
        }
    }

    for code in [1 << 4, usize::MAX] {
        let err = solve(&[JigsawOverride::new(bins.split, code)]).unwrap_err();
        assert!(
            matches!(&err, RjrError::InvalidOverride { message }
                if message.contains("exceeds max 15")),
            "{err}"
        );
    }
    let unknown = solve(&[JigsawOverride::new(JigsawId(7), 0)]).unwrap_err();
    assert_eq!(unknown, RjrError::UnknownJigsaw { id: 7 });

    let (tree, h) = LabTree::leps_isr();
    let overrides = [JigsawOverride::new(h.inv_split, 0)];
    let options = EngineTraceOptions::default();
    let err = tree.analyze_with_override(&EventData::new(), &overrides, options);
    assert!(
        matches!(err, Err(RjrError::InvalidOverride { .. })),
        "not combinatoric"
    );
}

// ----------------------------------------------------------------------
// Generator
// ----------------------------------------------------------------------

/// `pp -> X -> V + I` with masses `m_x`, `m_v` and `m_i`.
fn pp_tree(
    sqrt_s: f64,
    [m_x, m_v, m_i]: [f64; 3],
    configure: impl FnOnce(&mut GenTreeBuilder) -> Result<(), RjrError>,
) -> Result<GenTree, RjrError> {
    let mut b = GenTreeBuilder::new_pp("LAB", sqrt_s);
    let x = b.add_decay_frame("X", b.lab_frame(), m_x)?;
    b.add_visible_frame("V", x, m_v)?;
    b.add_invisible_frame("I", x, m_i)?;
    configure(&mut b)?;
    b.build()
}

/// `s = sqrt_s^2` used to overflow, which lost the limit on `pz` and, for the
/// largest values, made it NaN: a panic in `f64::clamp`.
#[test]
fn sqrt_s_must_be_positive_with_a_finite_square() {
    let masses = [100.0, 10.0, 0.0];
    for sqrt_s in [
        1e155,
        1e200,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
        0.0,
        -13_600.0,
    ] {
        let built = pp_tree(sqrt_s, masses, |b| {
            b.set_lab_pz(MomentumSpec::Fixed(10.0)).map(drop)
        });
        let err = built.unwrap_err();
        assert!(
            matches!(&err, RjrError::InvalidConfiguration { message }
                if message.contains("sqrt_s")),
            "{sqrt_s}: {err}"
        );
    }

    let largest = pp_tree(1e154, masses, |b| {
        b.set_lab_pz(MomentumSpec::Fixed(1e300)).map(drop)
    });
    let event = largest.unwrap().generate(&mut SeededRng::new(1)).unwrap();
    let pz = event
        .four_vector(event.frame_by_name("X").unwrap())
        .unwrap()
        .pz;
    assert_eq!(pz, 1e154 / 2.0, "pz is limited by sqrt_s");
}

/// A sum of child masses above `sqrt_s` by no more than the accepted rounding
/// slack used to panic in `f64::clamp` when the hard-scatter mass is configured.
#[test]
fn invariant_mass_at_threshold_within_rounding_of_sqrt_s() {
    // 0.1 + 0.2 > 0.3 in double precision.
    for (sqrt_s, m_v, m_i) in [(0.3, 0.1, 0.2), (200.0, 100.0, 100.0 + 5e-12)] {
        let threshold = m_v + m_i;
        assert!(threshold > sqrt_s);
        for spec in [
            MomentumSpec::Fixed(sqrt_s),
            MomentumSpec::Uniform {
                min: sqrt_s,
                max: sqrt_s,
            },
        ] {
            let tree = pp_tree(sqrt_s, [sqrt_s, m_v, m_i], |b| {
                b.set_pp_invariant_mass(spec).map(drop)
            })
            .unwrap();
            let event = tree.generate(&mut SeededRng::new(5)).unwrap();
            let [x, v, i] = ["X", "V", "I"].map(|name| event.frame_by_name(name).unwrap());
            assert_eq!(event.mass(x).unwrap(), threshold);
            for daughter in [v, i] {
                let p = event.four_vector_in(daughter, x).unwrap().p();
                assert!(p < 1e-7 * sqrt_s, "no momentum at threshold, got {p}");
            }
        }
    }
}

// ----------------------------------------------------------------------
// JSON
// ----------------------------------------------------------------------

#[cfg(feature = "serde")]
mod json {
    use super::{EventData, FourVector, LabTree, Vec3};
    use serde_json::{json, Value};

    /// Every node of `value`, as the path of keys and indices leading to it.
    fn paths(value: &Value) -> Vec<Vec<Value>> {
        let children: Vec<(Value, &Value)> = match value {
            Value::Array(items) => items
                .iter()
                .enumerate()
                .map(|(i, v)| (json!(i), v))
                .collect(),
            Value::Object(map) => map.iter().map(|(k, v)| (json!(k), v)).collect(),
            _ => Vec::new(),
        };
        let mut out = vec![Vec::new()];
        for (key, child) in children {
            for tail in paths(child) {
                let mut path = vec![key.clone()];
                path.extend(tail);
                out.push(path);
            }
        }
        out
    }

    fn node<'a>(value: &'a mut Value, path: &[Value]) -> &'a mut Value {
        path.iter().fold(value, |v, key| match key {
            Value::String(k) => &mut v[k.as_str()],
            i => &mut v[i.as_u64().unwrap() as usize],
        })
    }

    /// Damaged versions of one node.
    fn mutations(node: &Value) -> Vec<Value> {
        match node {
            Value::Null => vec![json!(0), json!(usize::MAX)],
            Value::Bool(b) => vec![json!(!b), json!(1)],
            Value::Number(n) => [
                json!(0),
                json!(1),
                json!(2),
                json!(9999),
                json!(u64::MAX),
                json!(-1),
                json!(0.5),
                json!(1e308),
                Value::Null,
            ]
            .into_iter()
            .filter(|m| m.as_f64() != n.as_f64())
            .collect(),
            Value::String(_) => ["", "Lab", "Visible", "Invisible", "SetMassInv", "Beam"]
                .map(Value::from)
                .to_vec(),
            Value::Array(items) => {
                let mut out = vec![json!([]), json!({}), Value::Null];
                let mut reversed = items.clone();
                reversed.reverse();
                out.push(reversed.into());
                let mut longer = items.clone();
                longer.push(items.first().cloned().unwrap_or(json!(0)));
                out.push(longer.into());
                out.push(items.iter().skip(1).cloned().collect());
                out
            }
            Value::Object(map) => map
                .keys()
                .map(|removed| {
                    let mut rest = map.clone();
                    rest.remove(removed);
                    rest.into()
                })
                .collect(),
        }
    }

    /// Removes what loading may change: the spelling of numbers and of a zero
    /// charge, and the state names, which repeat those of the groups and jigsaws.
    fn canonical(value: &Value) -> Value {
        match value {
            Value::Number(n) => json!(n.as_f64()),
            Value::Array(items) => items.iter().map(canonical).collect(),
            Value::Object(map) if map.get("num") == Some(&json!(0)) => json!("neutral"),
            Value::Object(map) => {
                let is_state = map.contains_key("parent_jigsaw");
                map.iter()
                    .filter(|(key, _)| !(is_state && *key == "name"))
                    .map(|(key, v)| (key.clone(), canonical(v)))
                    .collect::<serde_json::Map<_, _>>()
                    .into()
            }
            _ => value.clone(),
        }
    }

    /// Damages every node of the JSON of `tree`. Loading must fail, or give a tree
    /// that is exactly the damaged one and can analyze `event` without panicking.
    fn damage_every_node(tree: &LabTree, event: &EventData) {
        let valid: Value = serde_json::from_str(&tree.to_json_string().unwrap()).unwrap();
        let mut accepted = 0;
        let mut rejected = 0;
        for path in paths(&valid) {
            let mut damaged = valid.clone();
            for mutation in mutations(node(&mut damaged, &path)) {
                // Missing keys and empty tag masks stand for their defaults.
                let is_defaulted = mutation.is_object()
                    || (mutation == json!([])
                        && path
                            .last()
                            .and_then(Value::as_str)
                            .is_some_and(|key| key.ends_with("_tags_for_child")));
                let mut damaged = valid.clone();
                *node(&mut damaged, &path) = mutation;
                if damaged == valid {
                    continue;
                }
                let Ok(loaded) = LabTree::from_json_str(&damaged.to_string()) else {
                    rejected += 1;
                    continue;
                };
                accepted += 1;
                if !is_defaulted {
                    let kept: Value =
                        serde_json::from_str(&loaded.to_json_string().unwrap()).unwrap();
                    assert_eq!(
                        canonical(&kept),
                        canonical(&damaged),
                        "silently changed at {path:?}"
                    );
                }
                let _ = loaded.analyze(event);
            }
        }
        assert!(accepted > 100, "{accepted}");
        assert!(rejected > 1000, "{rejected}");
    }

    #[test]
    fn damaged_tree_json_is_rejected_or_faithfully_loaded() {
        let (tree, h) = LabTree::leps_isr();
        let mut event = EventData::new();
        event.set_visible(h.isr, FourVector::new(-150.0, 20.0, 80.0, 175.0));
        event.set_combinatoric(
            h.comb_l,
            &[
                FourVector::new(20.0, 5.0, 10.0, 23.0),
                FourVector::new(-3.0, 25.0, -10.0, 27.2),
                FourVector::new(12.0, -14.0, 40.0, 44.1),
            ],
        );
        event.set_invisible_met(h.inv, Vec3::new(100.0, -30.0, 0.0));
        tree.analyze(&event).unwrap();
        damage_every_node(&tree, &event);
    }

    #[test]
    fn stored_wiring_must_belong_to_the_stored_tree() {
        let (tree, _) = LabTree::jets_leps_isr();
        let valid: Value = serde_json::from_str(&tree.to_json_string().unwrap()).unwrap();
        let rejects = |edit: &dyn Fn(&mut Value)| {
            let mut v = valid.clone();
            edit(&mut v);
            assert_ne!(v, valid);
            LabTree::from_json_str(&v.to_string()).unwrap_err()
        };

        // Two child slots sharing one state, a dropped nested jigsaw, and a jigsaw
        // moved before the ones it depends on used to load and give wrong results.
        rejects(&|v| v["jigsaws"][2]["child_states"] = json!([6, 6]));
        rejects(&|v| v["jigsaws"][3]["execute_jigsaws"] = json!([]));
        rejects(&|v| v["execution_order"].as_array_mut().unwrap().reverse());
        rejects(&|v| v["jigsaws"][3]["min_for_child"] = json!([0, 0]));
        // Used to allocate `n_comb` tag masks before looking at `n_comb`.
        rejects(&|v| {
            v["jigsaws"][3]["kind"]["MinMassesSqComb"]["n_comb"] = json!(u64::MAX);
            v["jigsaws"][3]["required_tags_for_child"] = json!([]);
        });
    }

    #[test]
    fn configured_fields_of_tree_json_can_be_edited() {
        let (tree, h) = LabTree::jets_leps_isr();
        let mut v: Value = serde_json::from_str(&tree.to_json_string().unwrap()).unwrap();
        v["max_combinatoric_trials"] = json!(32);
        v["frames"][h.s.0]["title"] = json!("#tilde{S}");
        v["frames"][h.x1a.0]["min_mass"] = json!(10.0);
        v["groups"][h.comb_j.0]["Combinatoric"]["name"] = json!("JETS");
        v["groups"][h.comb_j.0]["Combinatoric"]["title"] = json!("Jets");
        v["jigsaws"][h.comb_split_l.0]["search_mode"] = json!({ "Beam": { "width": 3 } });
        // Older files have neither tag masks nor a search mode.
        for key in [
            "required_tags_for_child",
            "forbidden_tags_for_child",
            "search_mode",
        ] {
            let jigsaw = v["jigsaws"][h.comb_split_j.0].as_object_mut().unwrap();
            jigsaw.remove(key).unwrap();
        }

        let edited = LabTree::from_json_str(&v.to_string()).unwrap();
        assert_eq!(edited.max_combinatoric_trials(), 32);
        assert_eq!(edited.frame(h.s).unwrap().title(), "#tilde{S}");
        assert_eq!(edited.frame(h.x1a).unwrap().min_mass(), 10.0);
        assert_eq!(edited.group_by_name("JETS"), Some(h.comb_j));
        assert_eq!(edited.group(h.comb_j).unwrap().title(), "Jets");
        let split_j = edited.jigsaw(h.comb_split_j).unwrap();
        assert_eq!(split_j.required_tags_for_child(), [0, 0]);
        assert_eq!(edited.execution_order(), tree.execution_order());
    }
}
