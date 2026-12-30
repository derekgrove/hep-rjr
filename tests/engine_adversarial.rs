//! Adversarial tests of the decay-tree engine and the toy generator: degenerate
//! multiplicities and momenta, unsatisfiable constraints, search limits, corrupted
//! JSON, batch error reporting and workspace reuse.

use hep_rjr::engine::{
    CombinatoricSearchMode, EventData, FrameId, GroupId, InvisibleRule, InvisibleRuleContext,
    JigsawId, LabTree, SolvedTree, TreeBuilder,
};
use hep_rjr::gen::{GenTree, GenTreeBuilder, MomentumSpec, SeededRng};
use hep_rjr::{FourVector, RjrError, Vec3};

/// A lab frame decaying to `A` and `B`, which share one combinatoric group.
struct TwoBins {
    tree: LabTree,
    group: GroupId,
    a: FrameId,
    b: FrameId,
}

/// Splits objects between `A` and `B` by minimizing `M(A)^2 + M(B)^2`, with the
/// given `(min_elements, exclusive)` constraints.
fn two_bins(
    constraints: [(usize, bool); 2],
    search_mode: CombinatoricSearchMode,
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
    builder.set_comb_search_mode(split, search_mode)?;
    let tree = builder.build()?;
    Ok(TwoBins { tree, group, a, b })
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
