//! Adversarial tests of the decay-tree engine and the toy generator: degenerate
//! multiplicities and momenta, unsatisfiable constraints, search limits, corrupted
//! JSON, batch error reporting and workspace reuse.

use hep_rjr::engine::{InvisibleRule, InvisibleRuleContext, JigsawId, LabTree, TreeBuilder};
use hep_rjr::{FourVector, RjrError};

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
// JSON
// ----------------------------------------------------------------------

#[cfg(feature = "serde")]
mod json {
    use hep_rjr::engine::{EventData, LabTree};
    use hep_rjr::FourVector;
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
        event.set_invisible_met(h.inv, hep_rjr::Vec3::new(100.0, -30.0, 0.0));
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
