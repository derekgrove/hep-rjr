//! Adversarial tests of the decay-tree engine and the toy generator: degenerate
//! multiplicities and momenta, unsatisfiable constraints, search limits, corrupted
//! JSON, batch error reporting and workspace reuse.

use hep_rjr::engine::{
    CombinatoricJigsawTrace, CombinatoricObject, CombinatoricSearchMode, EngineTraceOptions,
    EventData, FrameId, GroupId, InvisibleRule, InvisibleRuleContext, JetsLepsIsrHandles, JigsawId,
    JigsawOverride, LabTree, LepsIsrHandles, SolvedTree, TreeBuilder,
};
use hep_rjr::gen::{
    EventMapping, GenFrameId, GenTree, GenTreeBuilder, GeneratedEvent, MomentumSpec, SeededRng,
};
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
// Degenerate momenta
// ----------------------------------------------------------------------

/// An event of [`LabTree::jets_leps_isr`] with three jets and two leptons.
fn isr_event(h: &JetsLepsIsrHandles, scale: impl Fn(FourVector) -> FourVector) -> EventData {
    let jets = [
        FourVector::new(-180.0, 35.0, 60.0, 200.0),
        FourVector::new(40.0, -25.0, 90.0, 102.5),
        FourVector::new(22.0, 31.0, -15.0, 41.5),
    ];
    let leptons = [
        FourVector::new(15.0, -8.0, 12.0, 21.0),
        FourVector::new(-6.0, 19.0, 3.0, 20.25),
    ];
    let mut event = EventData::new();
    event.set_combinatoric(h.comb_j, &jets.map(&scale));
    event.set_combinatoric(h.comb_l, &leptons.map(&scale));
    event.set_invisible_four_vector(h.inv, scale(FourVector::new(109.0, -52.0, 0.0, 125.0)));
    event
}

/// Checks that the lab momenta add up: every parent to its children, every frame of
/// a group to its objects, and the invisible frames to the missing momentum.
fn assert_momenta_add_up(tree: &LabTree, event: &EventData, solved: &SolvedTree, tolerance: f64) {
    let lab = |frame| solved.four_vector(frame).unwrap();
    for frame in solved.frames().iter().filter(|f| !f.children.is_empty()) {
        let sum = frame
            .children
            .iter()
            .fold(FourVector::ZERO, |sum, &c| sum + lab(c));
        assert_close(lab(frame.id), sum, tolerance);
    }
    for (group, objects) in &event.combinatoric_inputs {
        for &frame in tree.group(*group).unwrap().frames() {
            let members = solved.frame_elements(*group, frame).unwrap();
            let sum = members.iter().fold(FourVector::ZERO, |sum, &i| {
                sum + objects[i].p.state_clamped()
            });
            assert_close(lab(frame), sum, tolerance);
        }
    }
    for &(group, met) in &event.invisible_inputs {
        let frames = tree.group(group).unwrap().frames();
        let sum = frames.iter().fold(FourVector::ZERO, |sum, &f| sum + lab(f));
        assert!((sum.px - met.px).abs() <= tolerance && (sum.py - met.py).abs() <= tolerance);
    }
}

#[test]
fn objects_at_rest_without_mass_give_a_tree_at_rest() {
    let (tree, h) = LabTree::jets_leps_isr();
    for (n_jets, n_leptons) in [(1, 0), (1, 1), (3, 2)] {
        let mut event = EventData::new();
        event.set_combinatoric(h.comb_j, &vec![FourVector::ZERO; n_jets]);
        event.set_combinatoric(h.comb_l, &vec![FourVector::ZERO; n_leptons]);
        event.set_invisible_met(h.inv, Vec3::ZERO);
        let solved = tree.analyze(&event).unwrap();
        for frame in solved.frames() {
            assert_eq!(solved.four_vector(frame.id).unwrap(), FourVector::ZERO);
            assert_eq!(solved.mass(frame.id).unwrap(), 0.0);
            assert_eq!(solved.edge_boost(frame.id).unwrap().1, 1.0, "gamma");
        }
    }
}

/// Parallel lightlike objects have no mass however they are shared out.
#[test]
fn collinear_lightlike_objects_stay_massless() {
    let bins = two_bins([(1, false); 2], EXHAUSTIVE).unwrap();
    // The components of (2, 3, 6; 7) and its multiples are exact.
    let along = |scale: f64| FourVector::new(2.0 * scale, 3.0 * scale, 6.0 * scale, 7.0 * scale);
    let objects = [along(1.0), along(8.0), along(0.5), along(64.0)];
    let (solved, trace) = bins.trace(&objects);
    assert!(trace.candidates.iter().all(|c| c.metric == 0.0));
    assert_eq!(trace.winner_code, 1, "the first of equal partitions");
    for frame in solved.frames() {
        assert_eq!(solved.mass(frame.id).unwrap(), 0.0);
        assert_eq!(solved.boost_in_parent(frame.id).unwrap(), Vec3::ZERO);
    }
    assert_eq!(
        solved.four_vector(bins.tree.lab_frame()).unwrap(),
        along(73.5)
    );
    assert_eq!(solved.four_vector(bins.a).unwrap(), along(72.5));

    // Back-to-back lightlike objects: all the energy is mass.
    let (solved, _) = bins.trace(&[along(1.0), FourVector::new(-2.0, -3.0, -6.0, 7.0)]);
    assert_eq!(solved.mass(bins.tree.lab_frame()).unwrap(), 14.0);

    // The full ISR tree with everything on one line.
    let (tree, h) = LabTree::jets_leps_isr();
    let mut event = EventData::new();
    let transverse = |scale: f64| FourVector::new(3.0 * scale, 4.0 * scale, 0.0, 5.0 * scale);
    event.set_combinatoric(h.comb_j, &[10.0, 4.0, 2.0].map(transverse));
    event.set_combinatoric(h.comb_l, &[1.0, 0.5].map(transverse));
    event.set_invisible_met(h.inv, transverse(6.0).vect());
    let solved = tree.analyze(&event).unwrap();
    assert_momenta_add_up(&tree, &event, &solved, 1e-9);
}

/// States have no negative squared mass: an object with `E < |p|`, that is with
/// `beta > 1`, counts as massless, and a negative energy as a positive one.
#[test]
fn spacelike_inputs_are_raised_to_the_light_cone() {
    let on_cone = [
        FourVector::new(-60.0, -120.0, 40.0, 140.0),
        FourVector::new(20.0, 30.0, -60.0, 70.0),
        FourVector::new(40.0, 10.0, 80.0, 90.0),
        FourVector::new(-40.0, 40.0, 70.0, 90.0),
    ];
    let mut spacelike = on_cone;
    for (p, e) in spacelike.iter_mut().zip([139.0, 0.0, -10.0, 1e-300]) {
        p.e = e;
        assert!(p.m2() < 0.0);
    }

    let (tree, h) = LabTree::leps_isr();
    let solve = |[isr, l1, l2, inv]: [FourVector; 4]| {
        let mut event = EventData::new();
        event.set_visible(h.isr, isr);
        event.set_combinatoric(h.comb_l, &[l1, l2]);
        event.set_invisible_four_vector(h.inv, inv);
        let solved = tree.analyze(&event).unwrap();
        assert_momenta_add_up(&tree, &event, &solved, 1e-9);
        fingerprint(&solved)
    };
    assert_eq!(solve(spacelike), solve(on_cone));

    let timelike = on_cone.map(|p| FourVector::new(p.px, p.py, p.pz, p.e + 25.0));
    let negative = timelike.map(|p| FourVector::new(p.px, p.py, p.pz, -p.e));
    assert_eq!(solve(negative), solve(timelike));
}

/// Momenta within a few units in the last place of the light cone give velocities
/// that round to 1 or beyond. Such boosts are skipped, never NaN.
#[test]
fn boosts_at_the_speed_of_light_do_not_spoil_the_tree() {
    let (tree, h) = LabTree::jets_leps_isr();
    let mut rng = SeededRng::new(61);
    let mut n_lightlike_edges = 0;
    for _ in 0..500 {
        let mut near_cone = |p: FourVector| {
            let scale = 10f64.powi((rng.next_u64() % 13) as i32 - 6);
            let p = Vec3::new(p.px * scale, p.py * scale, p.pz * scale);
            let ulps = (rng.next_u64() % 7) as f64 - 3.0;
            FourVector::new(p.x, p.y, p.z, p.mag() * (1.0 + ulps * f64::EPSILON))
        };
        let mut event = isr_event(&h, |p| p);
        for (_, objects) in &mut event.combinatoric_inputs {
            for object in objects {
                object.p = near_cone(object.p);
            }
        }
        let solved = tree.analyze(&event).unwrap();
        for frame in solved.frames() {
            assert!(solved.four_vector(frame.id).unwrap().is_finite());
            let (beta, gamma) = solved.edge_boost(frame.id).unwrap();
            assert!(gamma >= 1.0, "gamma = {gamma} for beta = {beta:?}");
            n_lightlike_edges += usize::from(gamma > 1e6);
        }
    }
    assert!(n_lightlike_edges > 100, "{n_lightlike_edges}");

    // Boosts given by the caller go through the frames' own velocities only.
    let solved = tree.analyze(&isr_event(&h, |p| p)).unwrap();
    let light = FourVector::new(0.0, 60.0, 80.0, 100.0);
    let there = solved.boost_four_vector(light, h.lab, h.x2a).unwrap();
    assert!(there.m2().abs() < 1e-9 * there.e * there.e);
    assert_close(
        solved.boost_four_vector(there, h.x2a, h.lab).unwrap(),
        light,
        1e-9,
    );
}

/// Without absolute scales in the event, a power of two is an exact change of units.
#[test]
fn solutions_scale_exactly_with_the_unit_of_energy() {
    let (tree, h) = LabTree::jets_leps_isr();
    let solve = |factor: f64| {
        let scale = |p: FourVector| {
            FourVector::new(p.px * factor, p.py * factor, p.pz * factor, p.e * factor)
        };
        tree.analyze(&isr_event(&h, scale)).unwrap()
    };
    let reference = solve(1.0);
    for exponent in [1, 40, 200] {
        let factor = 2f64.powi(exponent);
        let scaled = solve(factor);
        for frame in reference.frames() {
            let (p, q) = (frame.p_in_prod, scaled.frame(frame.id).unwrap().p_in_prod);
            for (a, b) in [(p.px, q.px), (p.py, q.py), (p.pz, q.pz), (p.e, q.e)] {
                assert_eq!(
                    (a * factor).to_bits(),
                    b.to_bits(),
                    "{} at 2^{exponent}",
                    frame.name
                );
            }
        }
    }
}

/// Breakup momenta take fourth powers of masses, which overflow above about 1e77, so
/// that infinite and NaN momenta are possible by design. What remains promised is an
/// answer or an input error, with every object used once and every query answered.
#[test]
fn huge_finite_momenta_do_not_panic() {
    let (tree, h) = LabTree::jets_leps_isr();
    for exponent in [70, 75, 80, 120, 153, 154, 155, 200, 300, 305] {
        let factor = 10f64.powi(exponent);
        let event = isr_event(&h, |p| {
            FourVector::new(p.px * factor, p.py * factor, p.pz * factor, p.e * factor)
        });
        match tree.analyze(&event) {
            Ok(solved) => {
                for (group, n) in [(h.comb_j, 3), (h.comb_l, 2)] {
                    for i in 0..n {
                        let frame = solved.element_frame(group, i).unwrap().unwrap();
                        assert!(solved.frame_elements(group, frame).unwrap().contains(&i));
                    }
                }
                for frame in solved.frames() {
                    assert!(exponent > 70 || frame.p_in_prod.is_finite());
                    for query in FRAME_QUERIES {
                        query(&solved, frame.id).unwrap();
                    }
                }
            }
            Err(err) => {
                assert!(exponent > 120, "{exponent}: {err}");
                assert!(matches!(err, RjrError::InvalidInput { .. }), "{err}");
            }
        }
    }
}

// ----------------------------------------------------------------------
// Non-finite inputs, batches and workspaces
// ----------------------------------------------------------------------

/// `p` with component `index` replaced.
fn with_component(p: FourVector, index: usize, value: f64) -> FourVector {
    let mut components = [p.px, p.py, p.pz, p.e];
    components[index] = value;
    let [px, py, pz, e] = components;
    FourVector::new(px, py, pz, e)
}

fn leps_event(h: &LepsIsrHandles) -> EventData {
    let mut event = EventData::new();
    event.set_visible(h.isr, FourVector::new(-150.0, 20.0, 80.0, 175.0));
    let leptons = [
        FourVector::new(20.0, 5.0, 10.0, 23.0),
        FourVector::new(-3.0, 25.0, -10.0, 27.2),
    ];
    event.set_combinatoric(h.comb_l, &leptons);
    event.set_invisible_met(h.inv, Vec3::new(100.0, -30.0, 0.0));
    event
}

#[test]
fn non_finite_inputs_are_named_in_the_error() {
    let (tree, h) = LabTree::leps_isr();
    let p = FourVector::new(12.0, -5.0, 3.0, 40.0);
    let rejects = |edit: &dyn Fn(&mut EventData), name: &str| {
        let mut event = leps_event(&h);
        edit(&mut event);
        let message = invalid_input(tree.analyze(&event));
        assert!(
            message.contains("non-finite") && message.contains(name),
            "{message}"
        );
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for component in 0..4 {
            let bad_p = with_component(p, component, bad);
            rejects(
                &|event| {
                    event.set_visible(h.isr, bad_p);
                },
                "'ISR'",
            );
            rejects(
                &|event| {
                    event.set_combinatoric(h.comb_l, &[p, bad_p]);
                },
                "at index 1",
            );
            rejects(&|event| event.invisible_inputs[0].1 = bad_p, "'INV'");
            if component < 3 {
                let met = bad_p.vect();
                rejects(
                    &|event| {
                        event.set_invisible_met(h.inv, met);
                    },
                    "'INV'",
                );
            }
            if component < 3 || bad.is_infinite() {
                rejects(
                    &|event| {
                        event.set_invisible_four_vector(h.inv, bad_p);
                    },
                    "'INV'",
                );
            }
        }
    }

    // As in `State::SetFourVector`, a NaN mass counts as zero, and so a NaN energy
    // of the invisible group as that of a massless system.
    let massless = tree.analyze(&leps_event(&h)).unwrap();
    for edit in [
        |event: &mut EventData, h: &LepsIsrHandles| {
            let p = FourVector::new(100.0, -30.0, 0.0, f64::NAN);
            event.set_invisible_four_vector(h.inv, p);
        },
        |event: &mut EventData, h: &LepsIsrHandles| {
            event.set_invisible_mass(h.inv, f64::NAN);
        },
    ] {
        let mut event = leps_event(&h);
        edit(&mut event, &h);
        let solved = tree.analyze(&event).unwrap();
        assert_eq!(fingerprint(&solved), fingerprint(&massless));
    }
}

/// Ways to spoil a [`leps_event`], each failing at a different stage of the solve.
const SPOILERS: [fn(&mut EventData, &LepsIsrHandles); 4] = [
    |event, h| {
        event.set_visible(h.isr, FourVector::new(f64::NAN, 0.0, 0.0, 1.0));
    },
    |event, _| event.visible_inputs.clear(),
    |event, h| {
        event.set_combinatoric(h.comb_l, &[FourVector::ZERO; 25]);
    },
    |event, h| {
        event.set_visible(h.la, FourVector::ZERO);
    },
];

#[test]
fn batches_report_the_first_error_and_lenient_ones_all_of_them() {
    let (tree, h) = LabTree::leps_isr();
    let mut rng = SeededRng::new(71);
    let mut events: Vec<EventData> = (0..200)
        .map(|_| {
            let mut event = leps_event(&h);
            event.set_combinatoric(h.comb_l, &random_objects(&mut rng, 4, 50.0));
            event
        })
        .collect();
    let bad = [37, 38, 120, 199];
    for (spoil, &index) in SPOILERS.iter().zip(&bad) {
        spoil(&mut events[index], &h);
    }

    let lenient = tree.analyze_batch_lenient(&events);
    assert_eq!(lenient.len(), events.len());
    for (i, (result, event)) in lenient.iter().zip(&events).enumerate() {
        match (result, tree.analyze(event)) {
            (Ok(solved), Ok(alone)) => assert_eq!(fingerprint(solved), fingerprint(&alone)),
            (Err(err), Err(alone)) => {
                assert!(bad.contains(&i));
                assert_eq!(*err, alone.in_event(i));
            }
            (batch, alone) => panic!("event {i}: {batch:?} but alone {alone:?}"),
        }
    }
    assert_eq!(lenient.iter().filter(|r| r.is_err()).count(), bad.len());
    let first = tree.analyze_batch(&events).unwrap_err();
    assert!(
        first.to_string().contains("event 37: non-finite"),
        "{first}"
    );
    assert!(tree.analyze_batch(&events[..37]).is_ok());

    #[cfg(feature = "rayon")]
    {
        let parallel = tree.analyze_batch_par_lenient(&events);
        assert_eq!(format!("{parallel:?}"), format!("{lenient:?}"));
        assert_eq!(tree.analyze_batch_par(&events).unwrap_err(), first);
        assert_eq!(
            format!("{:?}", tree.analyze_batch_par(&events[..37])),
            format!("{:?}", tree.analyze_batch(&events[..37]))
        );
        assert!(tree.analyze_batch_par(&[]).unwrap().is_empty());
    }
    assert!(tree.analyze_batch(&[]).unwrap().is_empty());

    // Errors that carry an ID instead of a message stay as they are.
    events[5].set_visible(FrameId(99), FourVector::ZERO);
    let first = tree.analyze_batch(&events).unwrap_err();
    assert_eq!(first, RjrError::UnknownFrame { id: 99 });
}

#[test]
fn a_workspace_is_as_good_as_new_after_any_error() {
    let (tree, h) = LabTree::leps_isr();
    let good = leps_event(&h);
    let expected = fingerprint(&tree.analyze(&good).unwrap());
    let options = EngineTraceOptions::default();
    let mut ws = tree.new_workspace();
    for spoil in SPOILERS {
        let mut event = leps_event(&h);
        spoil(&mut event, &h);
        tree.analyze_with(&mut ws, &event).unwrap_err();
        assert_eq!(
            fingerprint(&tree.analyze_with(&mut ws, &good).unwrap()),
            expected
        );
    }
    let too_large = [JigsawOverride::new(h.comb_split_l, 4)];
    tree.analyze_with_override_in(&mut ws, &good, &too_large, options)
        .unwrap_err();
    assert_eq!(
        fingerprint(&tree.analyze_with(&mut ws, &good).unwrap()),
        expected
    );

    // Also after more objects, and after another tree.
    let (other, other_h) = LabTree::jets_leps_isr();
    other
        .analyze_with(&mut ws, &isr_event(&other_h, |p| p))
        .unwrap();
    let (solved, _) = tree.analyze_traced_with(&mut ws, &good, options).unwrap();
    assert_eq!(fingerprint(&solved), expected);
}

// ----------------------------------------------------------------------
// Queries
// ----------------------------------------------------------------------

type PairQuery = fn(&SolvedTree, FrameId, FrameId) -> Result<(), RjrError>;

/// Every query of two frames.
const PAIR_QUERIES: [PairQuery; 15] = [
    |s, a, b| s.four_vector_in(a, b).map(drop),
    |s, a, b| s.boost_four_vector(FourVector::ZERO, a, b).map(drop),
    |s, a, b| s.visible_four_vector_in(a, b).map(drop),
    |s, a, b| s.invisible_four_vector_in(a, b).map(drop),
    |s, a, b| s.energy_in(a, b).map(drop),
    |s, a, b| s.momentum_in(a, b).map(drop),
    |s, a, b| s.transverse_four_vector(a, b, b, Vec3::Z_AXIS).map(drop),
    |s, a, b| s.transverse_mass(a, b, b, Vec3::Z_AXIS).map(drop),
    |s, a, b| s.transverse_momentum(a, b, b, Vec3::Z_AXIS).map(drop),
    |s, a, b| s.delta_phi_decay_planes(a, b, Vec3::Z_AXIS).map(drop),
    |s, a, b| s.delta_phi_decay_angle(a, Vec3::Z_AXIS, b).map(drop),
    |s, a, b| s.delta_phi_boost_visible(a, Vec3::Z_AXIS, b).map(drop),
    |s, a, b| s.delta_phi_visible(a, Vec3::Z_AXIS, b).map(drop),
    |s, a, b| s.frame_depth(a, b).map(drop),
    |s, a, b| s.frame_at_depth(a, 1, b).map(drop),
];

type FrameQuery = fn(&SolvedTree, FrameId) -> Result<(), RjrError>;

/// Every query of one frame.
const FRAME_QUERIES: [FrameQuery; 19] = [
    |s, f| s.frame(f).map(drop),
    |s, f| s.four_vector(f).map(drop),
    |s, f| s.visible_four_vector(f).map(drop),
    |s, f| s.invisible_four_vector(f).map(drop),
    |s, f| s.mass(f).map(drop),
    |s, f| s.charge(f).map(drop),
    |s, f| s.boost_in_parent(f).map(drop),
    |s, f| s.gamma_in_parent(f).map(drop),
    |s, f| s.edge_boost(f).map(drop),
    |s, f| s.cos_decay_angle(f, None).map(drop),
    |s, f| s.decay_plane_normal(f, None, Vec3::Z_AXIS).map(drop),
    |s, f| s.visible_shape(f).map(drop),
    |s, f| s.sum_visible_momentum(f).map(drop),
    |s, f| s.sum_invisible_momentum(f).map(drop),
    |s, f| s.depth(f).map(drop),
    |s, f| s.sibling_frame(f).map(drop),
    |s, f| s.descendant_frames(f).map(drop),
    |s, f| s.visible_descendants(f).map(drop),
    |s, f| s.invisible_descendants(f).map(drop),
];

#[test]
fn queries_of_unknown_frames_are_errors() {
    let (tree, h) = LabTree::leps_isr();
    let solved = tree.analyze(&leps_event(&h)).unwrap();
    for id in [solved.frames().len(), usize::MAX] {
        let unknown = FrameId(id);
        let expected = Err(RjrError::UnknownFrame { id });
        for query in FRAME_QUERIES {
            assert_eq!(query(&solved, unknown), expected);
        }
        for (i, query) in PAIR_QUERIES.iter().enumerate() {
            assert_eq!(query(&solved, h.x2a, unknown), expected, "query {i}");
            assert_eq!(query(&solved, unknown, h.x2a), expected, "query {i}");
        }
    }
    let unknown_group = Err(RjrError::UnknownGroup { id: 9 });
    assert_eq!(
        solved.element_frame(GroupId(9), 0),
        unknown_group.clone().map(|()| None)
    );
    assert_eq!(
        solved.frame_elements(GroupId(9), h.la),
        unknown_group.map(|()| Vec::new())
    );
}

/// Frames on different branches are related through their common ancestor.
#[test]
fn frames_on_different_branches_see_the_same_event() {
    let (tree, h) = LabTree::jets_leps_isr();
    let solved = tree.analyze(&isr_event(&h, |p| p)).unwrap();
    let frames: Vec<FrameId> = solved.frames().iter().map(|f| f.id).collect();
    let dot = |a: FourVector, b: FourVector| a.e * b.e - a.vect().dot(b.vect());

    // Products of momenta do not depend on the frame, on whichever branch it is.
    for &reference in &[h.isr, h.x2a, h.x2b, h.s, h.x1a, h.ja, h.jb] {
        for &a in &frames {
            for &b in &frames {
                let in_lab = dot(
                    solved.four_vector(a).unwrap(),
                    solved.four_vector(b).unwrap(),
                );
                let p_a = solved.four_vector_in(a, reference).unwrap();
                let p_b = solved.four_vector_in(b, reference).unwrap();
                let scale = p_a.e * p_b.e;
                assert!((dot(p_a, p_b) - in_lab).abs() <= 1e-9 * scale.max(1.0));
            }
        }
    }
    // Each side recedes from the other at the same speed, and is at rest in itself.
    for frame in [h.x2a, h.x2b, h.s] {
        assert_close(
            solved.four_vector_in(frame, frame).unwrap(),
            FourVector::new(0.0, 0.0, 0.0, solved.mass(frame).unwrap()),
            1e-9,
        );
    }
    let gamma = |a, b| solved.energy_in(a, b).unwrap() / solved.mass(a).unwrap();
    assert!((gamma(h.x2a, h.x2b) - gamma(h.x2b, h.x2a)).abs() < 1e-9);

    for (ancestor, other) in [(h.x2a, h.x2b), (h.isr, h.s), (h.x2a, h.jb), (h.x2a, h.s)] {
        assert_eq!(solved.frame_depth(ancestor, other).unwrap(), None);
        assert_eq!(solved.frame_at_depth(ancestor, 1, other).unwrap(), None);
    }
    assert_eq!(solved.frame_depth(h.s, h.x2b).unwrap(), Some(1));
    assert_eq!(solved.frame_at_depth(h.cm, 1, h.x2b).unwrap(), Some(h.s));
    assert_eq!(solved.frame_at_depth(h.cm, 9, h.x2b).unwrap(), None);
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

#[track_caller]
fn invalid_config<T: std::fmt::Debug>(result: Result<T, RjrError>) -> String {
    match result.unwrap_err() {
        RjrError::InvalidConfiguration { message } => message,
        other => panic!("{other:?}"),
    }
}

#[test]
fn impossible_masses_are_rejected_before_any_event() {
    let unconfigured = |_: &mut GenTreeBuilder| Ok(());
    let message = invalid_config(pp_tree(1000.0, [100.0, 80.0, 20.5], unconfigured));
    assert!(
        message.contains("'X' mass (100) < minimum sum"),
        "{message}"
    );
    let message = invalid_config(pp_tree(99.0, [100.0, 10.0, 0.0], unconfigured));
    assert!(message.contains("sqrt_s (99) is smaller"), "{message}");
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        for index in 0..3 {
            let mut masses = [100.0, 10.0, 5.0];
            masses[index] = bad;
            let message = invalid_config(pp_tree(1000.0, masses, unconfigured));
            assert!(
                message.contains("mass must be finite and >= 0"),
                "{message}"
            );
        }
    }

    // The configured hard-scatter mass must reach [m_v + m_i, sqrt_s].
    for (min, max) in [(5.0, 14.5), (1000.5, 2000.0)] {
        for spec in [MomentumSpec::Fixed(max), MomentumSpec::Uniform { min, max }] {
            let message = invalid_config(pp_tree(1000.0, [100.0, 10.0, 5.0], |b| {
                b.set_pp_invariant_mass(spec).map(drop)
            }));
            assert!(message.contains("feasible range [15, 1000]"), "{message}");
        }
    }

    // A resonance whose mass window ends below its decay products.
    let mut b = GenTreeBuilder::new("LAB");
    let w = b
        .add_resonance_frame("W", b.lab_frame(), 80.4, 2.1)
        .unwrap();
    b.add_visible_frame("L", w, 50.0).unwrap();
    b.add_visible_frame("N", w, 40.0).unwrap();
    b.set_resonance_mass_range(w, 0.0, 85.0).unwrap();
    let message = invalid_config(b.build());
    assert!(
        message.contains("mass_max (85) < minimum required mass (90)"),
        "{message}"
    );
}

/// What only sampling can find out is an input error of that event.
#[test]
fn unreachable_samples_are_errors_of_the_event() {
    let too_hard = pp_tree(500.0, [100.0, 10.0, 5.0], |b| {
        b.set_lab_pt(MomentumSpec::Fixed(499.0)).map(drop)
    });
    let too_heavy = pp_tree(500.0, [100.0, 10.0, 5.0], |b| {
        let above = MomentumSpec::Gaussian {
            mean: 900.0,
            sigma: 0.0,
        };
        b.set_pp_invariant_mass(above).map(drop)
    });
    for (tree, reason) in [
        (too_hard, "failed to sample pT"),
        (too_heavy, "pp_invariant_mass"),
    ] {
        let tree = tree.unwrap();
        let message = invalid_input(tree.generate(&mut SeededRng::new(1)));
        assert!(message.contains(reason), "{message}");
        let message = invalid_input(tree.generate_batch(3, 1));
        assert!(
            message.starts_with("event 0: ") && message.contains(reason),
            "{message}"
        );
        #[cfg(feature = "rayon")]
        assert_eq!(invalid_input(tree.generate_batch_par(3, 1)), message);
    }
}

/// `X -> n` daughters of the given masses, `X` at rest with mass `m_x`.
fn decay_at_rest(m_x: f64, masses: &[f64]) -> (GenTree, GenFrameId, Vec<GenFrameId>) {
    let mut b = GenTreeBuilder::new("LAB");
    let x = b.add_decay_frame("X", b.lab_frame(), m_x).unwrap();
    let daughters = masses
        .iter()
        .enumerate()
        .map(|(i, &m)| b.add_visible_frame(format!("D{i}"), x, m).unwrap())
        .collect();
    (b.build().unwrap(), x, daughters)
}

#[test]
fn decays_without_phase_space_leave_the_daughters_at_rest() {
    for masses in [
        &[3.0, 4.0][..],
        &[1.0, 2.0, 4.0],
        &[0.5, 0.0, 2.0, 1.0, 3.5],
    ] {
        let (tree, x, daughters) = decay_at_rest(7.0, masses);
        for event in tree.generate_batch(20, 5).unwrap() {
            assert_eq!(
                event.four_vector(x).unwrap(),
                FourVector::new(0.0, 0.0, 0.0, 7.0)
            );
            for (&daughter, &m) in daughters.iter().zip(masses) {
                let at_rest = FourVector::new(0.0, 0.0, 0.0, m);
                assert_eq!(event.four_vector(daughter).unwrap(), at_rest);
            }
        }
    }
}

#[test]
fn generated_decays_conserve_momentum_and_masses() {
    for masses in [
        &[0.0, 0.0][..],
        &[0.0, 0.0, 0.0],
        &[99.0, 0.0, 0.5],
        &[1e-9, 30.0, 0.0, 60.0],
        &[10.0; 9],
    ] {
        let (tree, x, daughters) = decay_at_rest(100.0, masses);
        for event in tree.generate_batch(50, 17).unwrap() {
            let mut sum = FourVector::ZERO;
            for (&daughter, &m) in daughters.iter().zip(masses) {
                let p = event.four_vector(daughter).unwrap();
                assert!((p.m2() - m * m).abs() < 1e-8, "{p:?} for mass {m}");
                assert_eq!(event.mass(daughter).unwrap(), m);
                sum += p;
            }
            assert_close(sum, event.four_vector(x).unwrap(), 1e-9);
        }
    }
}

#[test]
fn events_depend_on_the_seed_and_their_index_only() {
    let tree = pp_tree(13_600.0, [500.0, 10.0, 80.0], |b| {
        b.set_lab_pt(MomentumSpec::Exponential { mean: 60.0 })
            .map(drop)
    })
    .unwrap();
    let print = |events: &[GeneratedEvent]| -> Vec<String> {
        events.iter().map(|event| format!("{event:?}")).collect()
    };
    let events = print(&tree.generate_batch(64, 9).unwrap());
    assert_eq!(print(&tree.generate_batch(64, 9).unwrap()), events);
    assert_eq!(print(&tree.generate_batch(10, 9).unwrap()), events[..10]);
    let alone = tree.generate(&mut SeededRng::for_event(9, 63)).unwrap();
    assert_eq!(print(&[alone]), events[63..]);
    #[cfg(feature = "rayon")]
    assert_eq!(print(&tree.generate_batch_par(64, 9).unwrap()), events);

    let mut distinct = events.clone();
    distinct.extend(print(&tree.generate_batch(64, 10).unwrap()));
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), 128);
    assert!(tree.generate_batch(0, 9).unwrap().is_empty());
}

#[test]
fn collider_kinematics_stay_within_the_beam_energy() {
    let far = MomentumSpec::Uniform {
        min: -1e6,
        max: 1e6,
    };
    let ecm = 1000.0;
    for longitudinal in [
        GenTreeBuilder::set_lab_pz,
        GenTreeBuilder::set_pp_rapidity,
        GenTreeBuilder::set_pp_feynman_x,
    ] {
        let tree = pp_tree(ecm, [300.0, 10.0, 80.0], |b| longitudinal(b, far).map(drop));
        let tree = tree.unwrap();
        let x = tree.frame_by_name("X").unwrap();
        for event in tree.generate_batch(100, 3).unwrap() {
            let p = event.four_vector(x).unwrap();
            // The limit is where the recoil is a massless beam remnant.
            assert!(p.e + p.pz.abs() <= ecm * (1.0 + 1e-12), "{p:?}");
        }
    }
}

#[test]
fn queries_of_unknown_generator_frames_are_errors() {
    let tree = pp_tree(1000.0, [100.0, 10.0, 0.0], |_| Ok(())).unwrap();
    let event = tree.generate(&mut SeededRng::new(2)).unwrap();
    let x = event.frame_by_name("X").unwrap();
    for id in [event.n_frames(), usize::MAX] {
        let bad = GenFrameId(id);
        let expected = RjrError::UnknownFrame { id };
        assert_eq!(tree.frame(bad).unwrap_err(), expected);
        assert_eq!(event.frame_name(bad).unwrap_err(), expected);
        assert_eq!(event.four_vector(bad).unwrap_err(), expected);
        assert_eq!(event.four_vector_in(bad, x).unwrap_err(), expected);
        assert_eq!(event.four_vector_in(x, bad).unwrap_err(), expected);
        assert_eq!(event.mass(bad).unwrap_err(), expected);
        assert_eq!(event.charge(bad).unwrap_err(), expected);
        assert_eq!(event.tags(bad).unwrap_err(), expected);
        assert_eq!(event.cos_decay_angle(bad).unwrap_err(), expected);

        let mut mapping = EventMapping::new();
        mapping.map_combinatoric(GroupId(0), &[(x, FrameId(1)), (bad, FrameId(2))], true);
        assert_eq!(event.to_event_data(&mapping).unwrap_err(), expected);
    }
}

// ----------------------------------------------------------------------
// JSON
// ----------------------------------------------------------------------

#[cfg(feature = "serde")]
mod json {
    use super::{
        fingerprint, isr_event, leps_event, EventData, FourVector, LabTree, SolvedTree, Vec3,
        FRAME_QUERIES, PAIR_QUERIES,
    };
    use hep_rjr::engine::TreeSpec;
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

    /// Calls `check` with the text of every version of `valid` that has one damaged node.
    fn for_each_damage(valid: &Value, mut check: impl FnMut(&str, &[Value])) {
        for path in paths(valid) {
            for mutation in mutations(node(&mut valid.clone(), &path)) {
                let mut damaged = valid.clone();
                *node(&mut damaged, &path) = mutation;
                check(&damaged.to_string(), &path);
            }
        }
    }

    /// A damaged specification is an error or describes a tree, which then has the
    /// same specification again and can be solved.
    #[test]
    fn damaged_tree_specs_are_rejected_or_describe_a_tree() {
        let (tree, h) = LabTree::leps_isr();
        let event = leps_event(&h);
        let spec = tree.to_spec().unwrap().to_json_string().unwrap();
        let (mut accepted, mut rejected) = (0, 0);
        for_each_damage(&serde_json::from_str(&spec).unwrap(), |damaged, path| {
            let built = TreeSpec::from_json_str(damaged).and_then(|spec| spec.build());
            let Ok(built) = built else {
                rejected += 1;
                return;
            };
            accepted += 1;
            let described = built.to_spec().unwrap();
            let again = described.build().unwrap().to_spec().unwrap();
            assert_eq!(again, described, "{path:?}");
            let _ = built.analyze(&event);
        });
        assert!(accepted > 50 && rejected > 300, "{accepted}, {rejected}");
    }

    #[test]
    fn truncated_json_is_an_error() {
        let (tree, h) = LabTree::jets_leps_isr();
        let solved = tree.analyze(&isr_event(&h, |p| p)).unwrap();
        let tree_json = tree.to_json_string().unwrap();
        let spec_json = tree.to_spec().unwrap().to_json_string().unwrap();
        for end in (0..tree_json.len()).step_by(211) {
            assert!(LabTree::from_json_str(&tree_json[..end]).is_err());
        }
        for end in (0..spec_json.len()).step_by(53) {
            assert!(TreeSpec::from_json_str(&spec_json[..end]).is_err());
        }

        // Complete, all of them give back what was written.
        let loaded = LabTree::from_json_str(&tree_json).unwrap();
        let again = loaded.analyze(&isr_event(&h, |p| p)).unwrap();
        assert_eq!(fingerprint(&again), fingerprint(&solved));
        let respecified = TreeSpec::from_json_str(&spec_json)
            .unwrap()
            .build()
            .unwrap();
        let again = respecified.analyze(&isr_event(&h, |p| p)).unwrap();
        assert_eq!(again.frames().len(), solved.frames().len());
        for frame in solved.frames() {
            let p = again.four_vector(respecified.frame_by_name(&frame.name).unwrap_or(frame.id));
            assert_eq!(p.unwrap(), solved.four_vector(frame.id).unwrap());
        }
    }

    /// Structural corruptions in `SolvedTree` JSON (broken indices, cycles, mismatched
    /// lengths) are rejected on deserialization; accepted numeric/string edits never panic.
    #[test]
    fn queries_of_a_damaged_solved_event_do_not_panic() {
        let (tree, h) = LabTree::leps_isr();
        let solved = tree.analyze(&leps_event(&h)).unwrap();
        let valid = serde_json::to_value(&solved).unwrap();
        // Valid round-trip succeeds, including for SelfAssembling multi-jet trees.
        assert!(serde_json::from_value::<SolvedTree>(valid.clone()).is_ok());
        let (isr_tree, isr_h) = LabTree::jets_leps_isr();
        let isr_solved = isr_tree.analyze(&isr_event(&isr_h, |p| p)).unwrap();
        let isr_json = serde_json::to_string(&isr_solved).unwrap();
        assert!(serde_json::from_str::<SolvedTree>(&isr_json).is_ok());

        let mut loaded = 0;
        let mut rejected = 0;
        for_each_damage(&valid, |damaged, _| {
            let Ok(solved) = serde_json::from_str::<SolvedTree>(damaged) else {
                rejected += 1;
                return;
            };
            loaded += 1;
            for i in 0..=solved.frames().len() {
                let frame = super::FrameId(i);
                for query in FRAME_QUERIES {
                    let _ = query(&solved, frame);
                }
                for query in PAIR_QUERIES {
                    let _ = query(&solved, frame, h.la);
                    let _ = query(&solved, h.x2b, frame);
                }
                let _ = solved.assembled_element_frame(frame, h.comb_l, 1);
            }
        });
        assert!(loaded > 500, "{loaded}");
        assert!(rejected > 100, "{rejected}");

        // Explicit structural corruptions must fail cleanly on load.
        let mut cyclic = valid.clone();
        cyclic["frames"][1]["parent"] = json!(2);
        cyclic["frames"][2]["parent"] = json!(1);
        assert!(serde_json::from_value::<SolvedTree>(cyclic).is_err());

        let mut bad_boosts = valid.clone();
        bad_boosts["frames"][0]["child_boosts"] = json!([]);
        assert!(serde_json::from_value::<SolvedTree>(bad_boosts).is_err());

        let mut oob_lab = valid.clone();
        oob_lab["lab_frame"] = json!(999);
        assert!(serde_json::from_value::<SolvedTree>(oob_lab).is_err());
    }

    #[test]
    fn damaged_gen_tree_event_and_mapping_json_are_rejected_or_safe() {
        use hep_rjr::engine::{FrameId, GroupId};
        use hep_rjr::gen::{
            EventMapping, GenFrameId, GenTree, GenTreeBuilder, GeneratedEvent, MomentumSpec,
            SeededRng,
        };

        let mut gb = GenTreeBuilder::new_pp("LAB", 1000.0);
        let lab = gb.lab_frame();
        let x = gb.add_decay_frame("X", lab, 400.0).unwrap();
        let r = gb.add_resonance_frame("R", x, 150.0, 10.0).unwrap();
        gb.set_resonance_mass_range(r, 80.0, 250.0).unwrap();
        let v0 = gb.add_visible_frame("V0", r, 10.0).unwrap();
        let i0 = gb.add_invisible_frame("I0", r, 5.0).unwrap();
        let v1 = gb.add_visible_frame("V1", x, 15.0).unwrap();
        gb.set_lab_pt(MomentumSpec::Exponential { mean: 40.0 })
            .unwrap();
        let gen_tree = gb.build().unwrap();
        let gen_event = gen_tree.generate(&mut SeededRng::new(7)).unwrap();

        // Valid round-trips succeed.
        let tree_val = serde_json::to_value(&gen_tree).unwrap();
        let event_val = serde_json::to_value(&gen_event).unwrap();
        assert!(serde_json::from_value::<GenTree>(tree_val.clone()).is_ok());
        assert!(serde_json::from_value::<GeneratedEvent>(event_val.clone()).is_ok());

        // Systematic single-node damage of GenTree: rejected or generates without panicking.
        let (mut tree_loaded, mut tree_rejected) = (0, 0);
        for_each_damage(&tree_val, |damaged, _| {
            let Ok(tree) = serde_json::from_str::<GenTree>(damaged) else {
                tree_rejected += 1;
                return;
            };
            tree_loaded += 1;
            let _ = tree.generate(&mut SeededRng::new(11));
        });
        assert!(tree_rejected > 200, "{tree_rejected}");
        assert!(tree_loaded > 50, "{tree_loaded}");

        // Explicit cyclic / out-of-bounds / invalid sqrt_s GenTree corruptions are rejected.
        let mut cyclic_tree = tree_val.clone();
        cyclic_tree["frames"][1]["children"] = json!([1, 2]);
        assert!(serde_json::from_value::<GenTree>(cyclic_tree).is_err());

        let mut huge_s = tree_val.clone();
        huge_s["pp_sqrt_s"] = json!(1e200);
        assert!(serde_json::from_value::<GenTree>(huge_s).is_err());

        let mut bad_min_mass = tree_val.clone();
        bad_min_mass["frames"][0]["min_possible_mass"] = json!(0.0);
        assert!(serde_json::from_value::<GenTree>(bad_min_mass).is_err());

        // Systematic single-node damage of GeneratedEvent: rejected or queries never panic/hang.
        let (mut ev_loaded, mut ev_rejected) = (0, 0);
        for_each_damage(&event_val, |damaged, _| {
            let Ok(ev) = serde_json::from_str::<GeneratedEvent>(damaged) else {
                ev_rejected += 1;
                return;
            };
            ev_loaded += 1;
            for id in 0..=ev.n_frames() {
                let f = GenFrameId(id);
                let _ = ev.four_vector(f);
                let _ = ev.four_vector_in(f, ev.lab_frame());
                let _ = ev.charge(f);
                let _ = ev.cos_decay_angle(f);
            }
        });
        assert!(ev_rejected > 150, "{ev_rejected}");
        assert!(ev_loaded > 200, "{ev_loaded}");

        // Explicit cyclic child list in GeneratedEvent would previously hang charge(); now rejected.
        let mut cyclic_event = event_val.clone();
        cyclic_event["frames"][1]["children"] = json!([1, 2]);
        assert!(serde_json::from_value::<GeneratedEvent>(cyclic_event).is_err());

        // EventMapping round-trip and duplicate-key rejection.
        let mut mapping = EventMapping::new();
        mapping
            .map_visible(v1, FrameId(3))
            .map_combinatoric(GroupId(0), &[(v0, FrameId(4))], true)
            .map_invisible(GroupId(1), &[i0]);
        let map_val = serde_json::to_value(&mapping).unwrap();
        assert!(serde_json::from_value::<EventMapping>(map_val.clone()).is_ok());

        let mut dup_vis = map_val.clone();
        dup_vis["visible_maps"] = json!([[v1.0, 3], [v0.0, 3]]);
        assert!(serde_json::from_value::<EventMapping>(dup_vis).is_err());

        let mut dup_comb = map_val.clone();
        let entry = dup_comb["combinatoric_maps"][0].clone();
        dup_comb["combinatoric_maps"]
            .as_array_mut()
            .unwrap()
            .push(entry);
        assert!(serde_json::from_value::<EventMapping>(dup_comb).is_err());

        let mut dup_inv = map_val.clone();
        dup_inv["invisible_maps"] = json!([[1, [i0.0]], [1, [i0.0]]]);
        assert!(serde_json::from_value::<EventMapping>(dup_inv).is_err());
    }
}
