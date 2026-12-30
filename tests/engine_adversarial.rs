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
