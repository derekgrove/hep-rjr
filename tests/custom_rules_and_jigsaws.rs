//! Comprehensive integration tests for:
//! - Custom `InvisibleRule`, `CombinatoricMetric`, and full-algorithm `CombinatoricRule::solve`
//! - Bounds-checked rule contexts and cross-group `add_inv_dependency_frame`
//! - Custom `SetMass` scheduling inside combinatoric trees (`depends_on_child_minimum_masses`)
//! - All 5 newly added RestFrames v1.0.0 built-in jigsaws
//! - Rational `Charge` (`RFCharge`)
//! - Nested `SelfAssembling` C++ RestFrames v1.0.0 pinned regression
//! - ContraBoost massless & muon-mass pinned regression
//! - Nested jigsaw error propagation & outer trial trace linking
//! - Builder, `analyze`, and `serde` `LabTree` validation + `RuleRegistry`
//! - `EngineWorkspace` reuse, per-object `u64` tags, beam search, deterministic parallel batching
//! - Newly added `RestFrame` queries on `SolvedTree` and read-only `LabTree` views

use hep_rjr::engine::{
    Charge, CombinatoricMetric, CombinatoricRule, CombinatoricRuleContext, CombinatoricSearchMode,
    CombinatoricSolveContext, EngineTraceOptions, EventData, FrameId, GroupId, InvisibleRule,
    InvisibleRuleContext, InvisibleSplitBranch, JigsawKind, JigsawOverride, LabTree, TreeBuilder,
};
use hep_rjr::{FourVector, RjrError, Vec3};

fn fv(pt: f64, eta: f64, phi: f64, m: f64) -> FourVector {
    FourVector::from_pt_eta_phi_m(pt, eta, phi, m)
}

// ============================================================================
// 1. Prototype custom rules (bounds-checked) + custom SetMass inside comb tree
// ============================================================================

#[derive(Debug)]
struct SumMassSq(usize);

impl CombinatoricMetric for SumMassSq {
    fn n_partitions(&self) -> usize {
        2
    }
    fn n_objects(&self) -> usize {
        self.0
    }
    fn rule_name(&self) -> Option<&str> {
        Some("sum_mass_sq")
    }
    fn evaluate(&self, ctx: &CombinatoricRuleContext<'_>) -> Option<f64> {
        // Verify bounds checks return None without panicking.
        assert!(ctx.object(ctx.n_objects()).is_none());
        assert!(ctx.object_parts(99).is_none());
        assert!(ctx.partition(ctx.n_partitions()).is_none());
        assert!(ctx.partition_count(99).is_none());
        assert!(ctx.partition_parts(99).is_none());
        assert!(ctx.object_charge(99).is_none());
        assert!(ctx.partition_charge(99).is_none());
        assert!(ctx.partition_tags(99).is_none());
        assert!(ctx.partition_tags_union(99).is_none());

        let mut sum = 0.0;
        for i in 0..ctx.n_objects() {
            let p = if ctx.is_transverse() {
                ctx.object_parts(i)?.fold(FourVector::ZERO, |a, v| {
                    a + v.transverse_projected(ctx.transverse_axis())
                })
            } else {
                ctx.object(i)?
            };
            sum += p.m2();
        }
        Some(sum)
    }
}

#[derive(Debug)]
struct CustomMinMassDiffMetric;

impl CombinatoricMetric for CustomMinMassDiffMetric {
    fn n_partitions(&self) -> usize {
        2
    }
    fn n_objects(&self) -> usize {
        2
    }
    fn evaluate(&self, ctx: &CombinatoricRuleContext<'_>) -> Option<f64> {
        let d = ctx.object(0)?.m() - ctx.object(1)?.m();
        Some(d * d)
    }
}

#[derive(Debug)]
struct CustomSetMass;

impl InvisibleRule for CustomSetMass {
    fn n_invisible(&self) -> usize {
        1
    }
    fn n_visible(&self) -> usize {
        0
    }
    fn depends_on_child_minimum_masses(&self) -> bool {
        true
    }
    fn rule_name(&self) -> Option<&str> {
        Some("custom_set_mass")
    }
    fn solve(
        &self,
        ctx: &InvisibleRuleContext<'_>,
        out: &mut [FourVector],
    ) -> Result<(), RjrError> {
        // Verify bounds checks return None without panicking.
        assert!(ctx.visible(0).is_none());
        assert!(ctx.visible_parts(0).is_none());
        assert!(ctx.mass_frames(0).is_none());
        assert!(ctx.mass_frame_parts(0).is_none());
        assert!(ctx.child_minimum_mass(99).is_none());

        let m = ctx.child_minimum_mass(0).unwrap_or(0.0).max(0.0);
        out[0] = FourVector::from_vect_m(ctx.parent().vect(), m);
        Ok(())
    }
}

#[derive(Debug)]
struct BackToBack;

impl InvisibleRule for BackToBack {
    fn n_invisible(&self) -> usize {
        2
    }
    fn n_visible(&self) -> usize {
        2
    }
    fn uses_mass_frames(&self) -> bool {
        true
    }
    fn rule_name(&self) -> Option<&str> {
        Some("back_to_back")
    }
    fn minimum_mass(&self, ctx: &InvisibleRuleContext<'_>) -> f64 {
        assert!(ctx.mass_frames(2).is_none());
        (ctx.mass_frames(0).unwrap_or(FourVector::ZERO)
            + ctx.mass_frames(1).unwrap_or(FourVector::ZERO))
        .m()
    }
    fn solve(
        &self,
        ctx: &InvisibleRuleContext<'_>,
        out: &mut [FourVector],
    ) -> Result<(), RjrError> {
        assert!(ctx.visible(2).is_none());
        assert!(ctx.visible_parts(2).is_none());
        assert!(ctx.mass_frame_parts(2).is_none());
        let parent = ctx.parent();
        let b = parent.boost_vector();
        let mut v1 = ctx.visible(0).unwrap();
        let mut v2 = ctx.visible(1).unwrap();
        v1.boost_in_place(-b);
        v2.boost_in_place(-b);
        let dir = (v1.vect() - v2.vect()).unit();
        let k = 0.5 * parent.m();
        let mut i1 = FourVector::new(dir.x * k, dir.y * k, dir.z * k, k);
        let mut i2 = FourVector::new(-dir.x * k, -dir.y * k, -dir.z * k, k);
        i1.boost_in_place(b);
        i2.boost_in_place(b);
        out[0] = i1;
        out[1] = i2;
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum SplitMode {
    BuiltinSq,
    CustomSq,
    CustomDiff,
}

struct IsrHandles {
    tree: LabTree,
    isr: FrameId,
    s: FrameId,
    v: FrameId,
    comb: GroupId,
    inv: GroupId,
}

fn build_isr_tree(which: SplitMode, transverse: bool, custom_set_mass: bool) -> IsrHandles {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let cm = b.add_decay_frame("CM", lab).unwrap();
    let isr = b.add_visible_frame("ISR", cm).unwrap();
    let s = b.add_decay_frame("S", cm).unwrap();
    let v = b.add_visible_frame("V", s).unwrap();
    let i = b.add_invisible_frame("I", s).unwrap();
    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, i).unwrap();
    let comb = b.add_combinatoric_group("VIS");
    b.add_frame_to_group(comb, isr).unwrap();
    b.add_frame_to_group(comb, v).unwrap();
    b.set_min_elements(comb, isr, 1, false).unwrap();
    b.set_min_elements(comb, v, 0, false).unwrap();
    if custom_set_mass {
        b.add_invisible_jigsaw("InvM", inv, CustomSetMass).unwrap();
    } else {
        b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
    }
    let eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
    b.add_inv_visible_frame(eta, s, 0).unwrap();
    let split = match which {
        SplitMode::BuiltinSq => b
            .add_min_masses_sq_comb_jigsaw("Split", comb, 2, 2)
            .unwrap(),
        SplitMode::CustomSq => b
            .add_combinatoric_jigsaw("Split", comb, SumMassSq(2))
            .unwrap(),
        SplitMode::CustomDiff => b
            .add_combinatoric_jigsaw("Split", comb, CustomMinMassDiffMetric)
            .unwrap(),
    };
    b.add_comb_frame(split, isr, 0).unwrap();
    b.add_comb_frame(split, v, 1).unwrap();
    b.add_object_frame(split, isr, 0).unwrap();
    b.add_object_frame(split, s, 1).unwrap();
    if transverse {
        b.set_jigsaw_transverse(split, true, Vec3::Z_AXIS).unwrap();
    }
    IsrHandles {
        tree: b.build().unwrap(),
        isr,
        s,
        v,
        comb,
        inv,
    }
}

fn synthetic_events(n_events: usize) -> Vec<(Vec<FourVector>, Vec3)> {
    let mut out = Vec::with_capacity(n_events);
    let mut seed = 0x2545_F491_4F6C_DD1D_u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..n_events {
        let n = 2 + (rnd() * 5.0) as usize;
        let objs = (0..n)
            .map(|_| {
                fv(
                    20.0 + 300.0 * rnd(),
                    4.0 * rnd() - 2.0,
                    core::f64::consts::TAU * rnd() - core::f64::consts::PI,
                    1.0 + 20.0 * rnd(),
                )
            })
            .collect();
        out.push((
            objs,
            Vec3::new(400.0 * rnd() - 200.0, 400.0 * rnd() - 200.0, 0.0),
        ));
    }
    out
}

#[test]
fn custom_metric_reproduces_builtin_bit_for_bit() {
    for transverse in [false, true] {
        let a = build_isr_tree(SplitMode::BuiltinSq, transverse, false);
        let b = build_isr_tree(SplitMode::CustomSq, transverse, false);
        assert_eq!(a.tree.execution_order(), b.tree.execution_order());
        let mut wa = a.tree.new_workspace();
        let mut wb = b.tree.new_workspace();
        for (objs, met) in synthetic_events(200) {
            let mut ea = EventData::new();
            ea.set_combinatoric(a.comb, &objs)
                .set_invisible_met(a.inv, met);
            let mut eb = EventData::new();
            eb.set_combinatoric(b.comb, &objs)
                .set_invisible_met(b.inv, met);
            let sa = a.tree.analyze_with(&mut wa, &ea).unwrap();
            let sb = b.tree.analyze_with(&mut wb, &eb).unwrap();
            assert_eq!(
                sa.frame_elements(a.comb, a.isr).unwrap(),
                sb.frame_elements(b.comb, b.isr).unwrap()
            );
            for (fa, fb) in [(a.isr, b.isr), (a.s, b.s), (a.v, b.v)] {
                assert_eq!(
                    sa.four_vector(fa).unwrap().to_array().map(f64::to_bits),
                    sb.four_vector(fb).unwrap().to_array().map(f64::to_bits)
                );
            }
        }
    }
}

#[test]
fn brand_new_metric_runs_and_differs_from_builtin() {
    let a = build_isr_tree(SplitMode::BuiltinSq, false, false);
    let c = build_isr_tree(SplitMode::CustomDiff, false, false);
    let mut n_diff = 0usize;
    for (objs, met) in synthetic_events(200) {
        let mut ea = EventData::new();
        ea.set_combinatoric(a.comb, &objs)
            .set_invisible_met(a.inv, met);
        let mut ec = EventData::new();
        ec.set_combinatoric(c.comb, &objs)
            .set_invisible_met(c.inv, met);
        let sa = a.tree.analyze(&ea).unwrap();
        let sc = c.tree.analyze(&ec).unwrap();
        let isr_a = sa.frame_elements(a.comb, a.isr).unwrap();
        let isr_c = sc.frame_elements(c.comb, c.isr).unwrap();
        assert!(!isr_c.is_empty() && isr_c.len() <= objs.len());
        assert!(sc.mass(c.s).unwrap().is_finite());
        if isr_a != isr_c {
            n_diff += 1;
        }
    }
    assert!(n_diff > 0);
}

#[test]
fn custom_set_mass_inside_combinatoric_tree_schedules_and_matches_builtin() {
    // Tests `InvisibleRule::depends_on_child_minimum_masses() -> true` inside a
    // combinatoric ISR tree with two invisible children (so InvM depends transitively
    // through InvSplit's mass frames on the combinatoric split!).
    let build_comb_with_split = |use_custom_mass: bool| {
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let cm = b.add_decay_frame("CM", lab).unwrap();
        let isr = b.add_visible_frame("ISR", cm).unwrap();
        let s = b.add_decay_frame("S", cm).unwrap();
        let xa = b.add_decay_frame("Xa", s).unwrap();
        let xb = b.add_decay_frame("Xb", s).unwrap();
        let va = b.add_visible_frame("Va", xa).unwrap();
        let ia = b.add_invisible_frame("Ia", xa).unwrap();
        let vb = b.add_visible_frame("Vb", xb).unwrap();
        let ib = b.add_invisible_frame("Ib", xb).unwrap();

        let inv = b.add_invisible_group("INV");
        b.add_frame_to_group(inv, ia).unwrap();
        b.add_frame_to_group(inv, ib).unwrap();
        if use_custom_mass {
            b.add_invisible_jigsaw("InvM", inv, CustomSetMass).unwrap();
        } else {
            b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
        }
        let eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
        b.add_inv_visible_frame(eta, s, 0).unwrap();
        let sp = b.add_min_masses_sq_inv_jigsaw("InvSplit", inv, 2).unwrap();
        b.add_inv_visible_frame(sp, va, 0).unwrap();
        b.add_inv_visible_frame(sp, vb, 1).unwrap();
        b.add_inv_invisible_frame(sp, ia, 0).unwrap();
        b.add_inv_invisible_frame(sp, ib, 1).unwrap();

        let comb = b.add_combinatoric_group("JETS");
        b.add_frame_to_group(comb, isr).unwrap();
        b.add_frame_to_group(comb, va).unwrap();
        b.add_frame_to_group(comb, vb).unwrap();
        b.set_min_elements(comb, isr, 1, false).unwrap();
        b.set_min_elements(comb, va, 0, false).unwrap();
        b.set_min_elements(comb, vb, 0, false).unwrap();

        let split_isr = b
            .add_min_masses_sq_comb_jigsaw("SplitISR", comb, 2, 2)
            .unwrap();
        b.set_jigsaw_transverse(split_isr, true, Vec3::Z_AXIS)
            .unwrap();
        b.add_comb_frame(split_isr, isr, 0).unwrap();
        b.add_comb_frame(split_isr, va, 1).unwrap();
        b.add_comb_frame(split_isr, vb, 1).unwrap();
        b.add_object_frame(split_isr, isr, 0).unwrap();
        b.add_object_frame(split_isr, s, 1).unwrap();

        let split_ab = b
            .add_min_masses_sq_comb_jigsaw("SplitAB", comb, 2, 2)
            .unwrap();
        b.add_comb_frame(split_ab, va, 0).unwrap();
        b.add_comb_frame(split_ab, vb, 1).unwrap();
        b.add_object_frame(split_ab, va, 0).unwrap();
        b.add_object_frame(split_ab, vb, 1).unwrap();

        (
            b.build().unwrap(),
            comb,
            inv,
            s,
            xa,
            xb,
            split_isr,
            split_ab,
        )
    };

    let (ta, ca, ia, sa, xaa, xba, isr_ja, ab_ja) = build_comb_with_split(false);
    let (tb, cb, ib, sb, xab, xbb, isr_jb, ab_jb) = build_comb_with_split(true);

    // Crucial: both top-level execution_order AND nested execute_jigsaws must match!
    assert_eq!(ta.execution_order(), tb.execution_order());
    assert_eq!(
        ta.jigsaw(isr_ja).unwrap().execute_jigsaws(),
        tb.jigsaw(isr_jb).unwrap().execute_jigsaws()
    );
    assert_eq!(
        ta.jigsaw(ab_ja).unwrap().execute_jigsaws(),
        tb.jigsaw(ab_jb).unwrap().execute_jigsaws()
    );

    for (objs, met) in synthetic_events(50) {
        let mut ea = EventData::new();
        ea.set_combinatoric(ca, &objs).set_invisible_met(ia, met);
        let mut eb = EventData::new();
        eb.set_combinatoric(cb, &objs).set_invisible_met(ib, met);
        let resa = ta.analyze(&ea).unwrap();
        let resb = tb.analyze(&eb).unwrap();
        for (fa, fb) in [(sa, sb), (xaa, xab), (xba, xbb)] {
            assert_eq!(
                resa.four_vector(fa).unwrap().to_array().map(f64::to_bits),
                resb.four_vector(fb).unwrap().to_array().map(f64::to_bits)
            );
        }
    }
}

struct PairHandles {
    tree: LabTree,
    x: FrameId,
    xa: FrameId,
    xb: FrameId,
    va: FrameId,
    vb: FrameId,
    ia: FrameId,
    ib: FrameId,
    inv: GroupId,
}

fn build_pair_tree(custom_mass: bool, custom_split: bool) -> PairHandles {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let x = b.add_decay_frame("X", lab).unwrap();
    let xa = b.add_decay_frame("Xa", x).unwrap();
    let xb = b.add_decay_frame("Xb", x).unwrap();
    let va = b.add_visible_frame("Va", xa).unwrap();
    let ia = b.add_invisible_frame("Ia", xa).unwrap();
    let vb = b.add_visible_frame("Vb", xb).unwrap();
    let ib = b.add_invisible_frame("Ib", xb).unwrap();
    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, ia).unwrap();
    b.add_frame_to_group(inv, ib).unwrap();
    if custom_mass {
        b.add_invisible_jigsaw("InvM", inv, CustomSetMass).unwrap();
    } else {
        b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
    }
    let eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
    b.add_inv_visible_frame(eta, x, 0).unwrap();
    let sp = if custom_split {
        b.add_invisible_jigsaw("InvSplit", inv, BackToBack).unwrap()
    } else {
        b.add_contra_boost_inv_jigsaw("InvSplit", inv).unwrap()
    };
    b.add_inv_visible_frame(sp, va, 0).unwrap();
    b.add_inv_visible_frame(sp, vb, 1).unwrap();
    b.add_inv_invisible_frame(sp, ia, 0).unwrap();
    b.add_inv_invisible_frame(sp, ib, 1).unwrap();
    PairHandles {
        tree: b.build().unwrap(),
        x,
        xa,
        xb,
        va,
        vb,
        ia,
        ib,
        inv,
    }
}

#[test]
fn custom_invisible_rule_reproduces_builtin_set_mass_bit_for_bit() {
    let a = build_pair_tree(false, false);
    let b = build_pair_tree(true, false);
    let pa = fv(115.0, 0.55, 0.72, 12.0);
    let pb = fv(92.0, -0.68, -2.15, 8.5);
    let met = Vec3::new(-68.0, 54.0, 0.0);
    let run = |p: &PairHandles| {
        let mut ev = EventData::new();
        ev.set_visible(p.va, pa)
            .set_visible(p.vb, pb)
            .set_invisible_met(p.inv, met);
        p.tree.analyze(&ev).unwrap()
    };
    let sa = run(&a);
    let sb = run(&b);
    for (fa, fb) in [
        (a.x, b.x),
        (a.xa, b.xa),
        (a.xb, b.xb),
        (a.ia, b.ia),
        (a.ib, b.ib),
    ] {
        assert_eq!(
            sa.four_vector(fa).unwrap().to_array().map(f64::to_bits),
            sb.four_vector(fb).unwrap().to_array().map(f64::to_bits)
        );
    }
}

#[test]
fn brand_new_invisible_rule_conserves_four_momentum() {
    let p = build_pair_tree(false, true);
    let pa = fv(115.0, 0.55, 0.72, 12.0);
    let pb = fv(92.0, -0.68, -2.15, 8.5);
    let met = Vec3::new(-68.0, 54.0, 0.0);
    let mut ev = EventData::new();
    ev.set_visible(p.va, pa)
        .set_visible(p.vb, pb)
        .set_invisible_met(p.inv, met);
    let (s, trace) = p
        .tree
        .analyze_traced(&ev, EngineTraceOptions::default())
        .unwrap();
    let inv = s.four_vector(p.ia).unwrap() + s.four_vector(p.ib).unwrap();
    let m12 = (pa + pb).m();
    assert!((inv.px - met.x).abs() < 1e-9 && (inv.py - met.y).abs() < 1e-9);
    assert!((inv.m() - m12).abs() < 1e-9);
    assert!(s.four_vector(p.ia).unwrap().m().abs() < 1e-5);
    assert!(s.four_vector(p.ib).unwrap().m().abs() < 1e-5);
    assert!(trace
        .invisible_jigsaws
        .iter()
        .any(|t| t.branch == InvisibleSplitBranch::Custom));
}

// ============================================================================
// 2. Custom CombinatoricRule::solve full-algorithm override
// ============================================================================

/// Greedy O(N log N) hemisphere splitter implementing `CombinatoricRule::solve`
/// directly (bypassing exponential 2^N enumeration) and validating trials via
/// `ctx.try_assignment(...)` (including nested invisible jigsaws).
#[derive(Debug)]
struct GreedyLeadSplitter;

impl CombinatoricRule for GreedyLeadSplitter {
    fn n_partitions(&self) -> usize {
        2
    }
    fn n_objects(&self) -> usize {
        2
    }
    fn evaluate(&self, ctx: &CombinatoricRuleContext<'_>) -> Option<f64> {
        Some(ctx.object(0)?.m2() + ctx.object(1)?.m2())
    }
    fn solve(
        &self,
        ctx: &mut CombinatoricSolveContext<'_>,
    ) -> Result<Option<Vec<usize>>, RjrError> {
        let elems: Vec<_> = ctx.input_elements().collect();
        let n = elems.len();
        assert_eq!(n, ctx.n_inputs());
        assert_eq!(ctx.child_constraints().len(), 2);
        // Put highest-pT object in slot 0 (ISR), then greedily assign remaining objects
        // by azimuthal alignment with slot 0 vs opposite hemisphere, verifying via try_assignment.
        let lead = (0..n)
            .max_by(|&a, &b| elems[a].p.pt().partial_cmp(&elems[b].p.pt()).unwrap())
            .unwrap();
        let lead_dir = Vec3::new(elems[lead].p.px, elems[lead].p.py, 0.0).unit();
        let mut assignments = vec![1usize; n];
        assignments[lead] = 0;
        for (i, el) in elems.iter().enumerate() {
            if i == lead {
                continue;
            }
            let d = Vec3::new(el.p.px, el.p.py, 0.0).dot(lead_dir);
            assignments[i] = usize::from(d < 0.0);
        }
        if !ctx.try_assignment(&assignments)? {
            return Err(RjrError::InvalidInput {
                message: "greedy assignment failed constraints".to_owned(),
            });
        }
        // Inspect solved nested object states directly from solve context!
        assert!(ctx.object(0).is_some());
        assert!(ctx.object(1).is_some());
        assert!(ctx.partition_count(0).unwrap() >= 1);
        Ok(Some(assignments))
    }
}

#[test]
fn custom_combinatoric_rule_solve_algorithm_scales_beyond_trial_cap() {
    let mut b = TreeBuilder::new("LAB");
    b.set_max_combinatoric_trials(64).unwrap(); // 2^18 = 262,144 would exceed cap if enumerated!
    let lab = b.lab_frame();
    let cm = b.add_decay_frame("CM", lab).unwrap();
    let isr = b.add_visible_frame("ISR", cm).unwrap();
    let s = b.add_decay_frame("S", cm).unwrap();
    let v = b.add_visible_frame("V", s).unwrap();
    let i = b.add_invisible_frame("I", s).unwrap();
    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, i).unwrap();
    b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
    let eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
    b.add_inv_visible_frame(eta, s, 0).unwrap();

    let comb = b.add_combinatoric_group("JETS");
    b.add_frame_to_group(comb, isr).unwrap();
    b.add_frame_to_group(comb, v).unwrap();
    b.set_min_elements(comb, isr, 1, false).unwrap();
    b.set_min_elements(comb, v, 0, false).unwrap();

    let split = b
        .add_combinatoric_rule("GreedySplit", comb, GreedyLeadSplitter)
        .unwrap();
    b.add_comb_frame(split, isr, 0).unwrap();
    b.add_comb_frame(split, v, 1).unwrap();
    b.add_object_frame(split, isr, 0).unwrap();
    b.add_object_frame(split, s, 1).unwrap();

    let tree = b.build().unwrap();
    let mut objs = Vec::with_capacity(18);
    // 6 jets near +x (phi ~ 0) and 12 jets near -x (phi ~ pi)
    for k in 0..6 {
        objs.push(fv(
            100.0 - 5.0 * k as f64,
            0.1 * k as f64,
            0.05 * k as f64,
            5.0,
        ));
    }
    for k in 0..12 {
        objs.push(fv(
            40.0 + 2.0 * k as f64,
            -0.1 * k as f64,
            core::f64::consts::PI - 0.04 * k as f64,
            4.0,
        ));
    }
    let mut ev = EventData::new();
    ev.set_combinatoric(comb, &objs)
        .set_invisible_met(inv, Vec3::new(-120.0, 20.0, 0.0));

    let solved = tree.analyze(&ev).unwrap();
    assert_eq!(
        solved.frame_elements(comb, isr).unwrap(),
        vec![0, 1, 2, 3, 4, 5]
    );
    assert_eq!(solved.frame_elements(comb, v).unwrap().len(), 12);
    assert!(solved.mass(s).unwrap() > 0.0);
}

// ============================================================================
// 3. Cross-group add_inv_dependency_frame
// ============================================================================

#[derive(Debug)]
struct MirrorOtherInvMass;

impl InvisibleRule for MirrorOtherInvMass {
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
        let dep_p = ctx.visible(0).unwrap();
        out[0] = FourVector::from_vect_m(ctx.parent().vect(), dep_p.m());
        Ok(())
    }
}

#[test]
fn cross_group_inv_dependency_frame_schedules_upstream_invisible_group() {
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let root = b.add_decay_frame("ROOT", lab).unwrap();
    let ia = b.add_invisible_frame("Ia", root).unwrap();
    let ib = b.add_invisible_frame("Ib", root).unwrap();
    b.set_invisible_min_mass(ia, 42.5).unwrap();

    let ga = b.add_invisible_group("INV_A");
    b.add_frame_to_group(ga, ia).unwrap();
    let j_a = b.add_set_mass_inv_jigsaw("SetMassA", ga).unwrap();

    let gb = b.add_invisible_group("INV_B");
    b.add_frame_to_group(gb, ib).unwrap();
    let j_b = b
        .add_invisible_jigsaw("MirrorB", gb, MirrorOtherInvMass)
        .unwrap();
    // Depend directly on invisible frame Ia from INV_A!
    b.add_inv_dependency_frame(j_b, ia, 0).unwrap();

    let tree = b.build().unwrap();
    let pos_a = tree
        .execution_order()
        .iter()
        .position(|&j| j == j_a)
        .unwrap();
    let pos_b = tree
        .execution_order()
        .iter()
        .position(|&j| j == j_b)
        .unwrap();
    assert!(pos_a < pos_b, "INV_A must execute before INV_B");

    let mut ev = EventData::new();
    ev.set_invisible_met(ga, Vec3::new(30.0, -10.0, 0.0))
        .set_invisible_met(gb, Vec3::new(-25.0, 15.0, 0.0));
    let solved = tree.analyze(&ev).unwrap();
    assert!((solved.mass(ia).unwrap() - 42.5).abs() < 1e-10);
    assert!((solved.mass(ib).unwrap() - 42.5).abs() < 1e-10);
}

// ============================================================================
// 4. All 5 missing upstream RestFrames v1.0.0 built-in jigsaws
// ============================================================================

#[test]
fn min_mass_diff_inv_equalizes_parent_masses_and_conserves_momentum() {
    // 2-body exact analytic MinMassDiffInv
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let x = b.add_decay_frame("X", lab).unwrap();
    let xa = b.add_decay_frame("Xa", x).unwrap();
    let xb = b.add_decay_frame("Xb", x).unwrap();
    let va = b.add_visible_frame("Va", xa).unwrap();
    let ia = b.add_invisible_frame("Ia", xa).unwrap();
    let vb = b.add_visible_frame("Vb", xb).unwrap();
    let ib = b.add_invisible_frame("Ib", xb).unwrap();
    b.set_invisible_min_mass(ia, 10.0).unwrap();
    b.set_invisible_min_mass(ib, 15.0).unwrap();

    let inv = b.add_invisible_group("INV");
    b.add_frame_to_group(inv, ia).unwrap();
    b.add_frame_to_group(inv, ib).unwrap();
    b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
    let eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
    b.add_inv_visible_frame(eta, x, 0).unwrap();
    let mmd = b.add_min_mass_diff_inv_jigsaw("MMD", inv, 2).unwrap();
    b.add_inv_visible_frame(mmd, va, 0).unwrap();
    b.add_inv_visible_frame(mmd, vb, 1).unwrap();
    b.add_inv_invisible_frame(mmd, ia, 0).unwrap();
    b.add_inv_invisible_frame(mmd, ib, 1).unwrap();

    let tree = b.build().unwrap();
    let mut ev = EventData::new();
    ev.set_visible(va, fv(110.0, 0.5, 0.3, 18.0))
        .set_visible(vb, fv(85.0, -0.7, -2.1, 12.0))
        .set_invisible_met(inv, Vec3::new(-75.0, 55.0, 0.0));
    let (solved, trace) = tree
        .analyze_traced(&ev, EngineTraceOptions::default())
        .unwrap();

    let mmd_tr = trace
        .invisible_jigsaws
        .iter()
        .find(|t| t.jigsaw == mmd)
        .unwrap();
    assert_eq!(mmd_tr.branch, InvisibleSplitBranch::MinMassDiffTwoBody);

    let pia = solved.four_vector(ia).unwrap();
    let pib = solved.four_vector(ib).unwrap();
    let sum = pia + pib;
    assert!((sum.px - (-75.0)).abs() < 1e-8);
    assert!((sum.py - 55.0).abs() < 1e-8);
    assert!((sum.e - mmd_tr.parent_p.e).abs() < 1e-8);
    assert!((pia.m() - 10.0).abs() < 1e-8);
    assert!((pib.m() - 15.0).abs() < 1e-8);
    let m_xa = solved.mass(xa).unwrap();
    let m_xb = solved.mass(xb).unwrap();
    assert!(
        (m_xa - m_xb).abs() < 1e-8,
        "2-body MinMassDiffInv should equalize M(Xa)={m_xa} and M(Xb)={m_xb}"
    );

    // 3-body MinMassDiffInv conserves 4-momentum & reduces mass spread vs MinMassesSqInv
    let build_3body = |use_diff: bool| {
        let mut b3 = TreeBuilder::new("LAB");
        let l3 = b3.lab_frame();
        let root = b3.add_decay_frame("S", l3).unwrap();
        let mut ds = Vec::new();
        let mut vs = Vec::new();
        let mut is = Vec::new();
        for k in 0..3 {
            let d = b3.add_decay_frame(format!("D{k}"), root).unwrap();
            vs.push(b3.add_visible_frame(format!("V{k}"), d).unwrap());
            is.push(b3.add_invisible_frame(format!("I{k}"), d).unwrap());
            ds.push(d);
        }
        let g = b3.add_invisible_group("INV3");
        for &iv in &is {
            b3.add_frame_to_group(g, iv).unwrap();
        }
        b3.add_set_mass_inv_jigsaw("M3", g).unwrap();
        let e3 = b3.add_set_rapidity_inv_jigsaw("E3", g).unwrap();
        b3.add_inv_visible_frame(e3, root, 0).unwrap();
        let sp = if use_diff {
            b3.add_min_mass_diff_inv_jigsaw("SP3", g, 3).unwrap()
        } else {
            b3.add_min_masses_sq_inv_jigsaw("SP3", g, 3).unwrap()
        };
        for k in 0..3 {
            b3.add_inv_visible_frame(sp, vs[k], k).unwrap();
            b3.add_inv_invisible_frame(sp, is[k], k).unwrap();
        }
        (b3.build().unwrap(), g, ds, vs, is, sp)
    };
    let (t3_sq, g_sq, ds_sq, vs_sq, _, _) = build_3body(false);
    let (t3_df, g_df, ds_df, vs_df, is_df, sp_df) = build_3body(true);
    let v_inputs = [
        fv(95.0, 0.7, 0.2, 8.0),
        fv(60.0, -0.5, 2.2, 6.0),
        fv(50.0, 0.2, -1.8, 5.0),
    ];
    let met3 = Vec3::new(-60.0, 40.0, 0.0);
    let mut ev_sq = EventData::new();
    let mut ev_df = EventData::new();
    for k in 0..3 {
        ev_sq.set_visible(vs_sq[k], v_inputs[k]);
        ev_df.set_visible(vs_df[k], v_inputs[k]);
    }
    ev_sq.set_invisible_met(g_sq, met3);
    ev_df.set_invisible_met(g_df, met3);

    let s_sq = t3_sq.analyze(&ev_sq).unwrap();
    let (s_df, tr_df) = t3_df
        .analyze_traced(&ev_df, EngineTraceOptions::default())
        .unwrap();
    let sp_tr = tr_df
        .invisible_jigsaws
        .iter()
        .find(|t| t.jigsaw == sp_df)
        .unwrap();
    assert_eq!(sp_tr.branch, InvisibleSplitBranch::MinMassDiffMultiBody);
    let inv_sum = is_df.iter().fold(FourVector::ZERO, |acc, &f| {
        acc + s_df.four_vector(f).unwrap()
    });
    assert!((inv_sum.px - met3.x).abs() < 1e-7);
    assert!((inv_sum.py - met3.y).abs() < 1e-7);
    assert!((inv_sum.m() - sp_tr.parent_p.m()).abs() < 1e-6);

    let spread = |s: &hep_rjr::engine::SolvedTree, ds: &[FrameId]| {
        let m: Vec<f64> = ds.iter().map(|&d| s.mass(d).unwrap()).collect();
        (m[0] - m[1]).powi(2) + (m[0] - m[2]).powi(2) + (m[1] - m[2]).powi(2)
    };
    assert!(
        spread(&s_df, &ds_df) <= spread(&s_sq, &ds_sq) + 1e-6,
        "3-body MinMassDiffInv spread ({}) should be <= MinMassesSqInv spread ({})",
        spread(&s_df, &ds_df),
        spread(&s_sq, &ds_sq)
    );
}

#[test]
fn max_prob_breit_wigner_inv_maximizes_bw_probability_and_conserves_momentum() {
    let build_bw_pair = |use_bw: bool| {
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let ww = b.add_decay_frame("WW", lab).unwrap();
        let wa = b.add_decay_frame("Wa", ww).unwrap();
        let wb = b.add_decay_frame("Wb", ww).unwrap();
        let la = b.add_visible_frame("La", wa).unwrap();
        let na = b.add_invisible_frame("Na", wa).unwrap();
        let lb = b.add_visible_frame("Lb", wb).unwrap();
        let nb = b.add_invisible_frame("Nb", wb).unwrap();
        let inv = b.add_invisible_group("INV");
        b.add_frame_to_group(inv, na).unwrap();
        b.add_frame_to_group(inv, nb).unwrap();
        b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
        let eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
        b.add_inv_visible_frame(eta, ww, 0).unwrap();
        let sp = if use_bw {
            b.add_max_prob_bw_inv_jigsaw("BW", inv, vec![80.4, 80.4], vec![2.1, 2.1])
                .unwrap()
        } else {
            b.add_min_masses_sq_inv_jigsaw("MSQ", inv, 2).unwrap()
        };
        b.add_inv_visible_frame(sp, la, 0).unwrap();
        b.add_inv_visible_frame(sp, lb, 1).unwrap();
        b.add_inv_invisible_frame(sp, na, 0).unwrap();
        b.add_inv_invisible_frame(sp, nb, 1).unwrap();
        (b.build().unwrap(), inv, wa, wb, la, lb, na, nb, sp)
    };

    let (t_sq, g_sq, wa_sq, wb_sq, la_sq, lb_sq, _, _, _) = build_bw_pair(false);
    let (t_bw, g_bw, wa_bw, wb_bw, la_bw, lb_bw, na_bw, nb_bw, sp_bw) = build_bw_pair(true);

    let p_la = fv(48.0, 0.6, 0.3, 0.10566);
    let p_lb = fv(42.0, -0.4, -1.8, 0.10566);
    let met = Vec3::new(-38.0, 44.0, 0.0);

    let mut ev_sq = EventData::new();
    ev_sq
        .set_visible(la_sq, p_la)
        .set_visible(lb_sq, p_lb)
        .set_invisible_met(g_sq, met);
    let mut ev_bw = EventData::new();
    ev_bw
        .set_visible(la_bw, p_la)
        .set_visible(lb_bw, p_lb)
        .set_invisible_met(g_bw, met);

    let s_sq = t_sq.analyze(&ev_sq).unwrap();
    let (s_bw, tr_bw) = t_bw
        .analyze_traced(&ev_bw, EngineTraceOptions::default())
        .unwrap();

    let sp_tr = tr_bw
        .invisible_jigsaws
        .iter()
        .find(|t| t.jigsaw == sp_bw)
        .unwrap();
    assert_eq!(
        sp_tr.branch,
        InvisibleSplitBranch::MaxProbBreitWignerTwoBody
    );

    let sum = s_bw.four_vector(na_bw).unwrap() + s_bw.four_vector(nb_bw).unwrap();
    assert!((sum.px - met.x).abs() < 1e-8);
    assert!((sum.py - met.y).abs() < 1e-8);
    assert!((sum.e - sp_tr.parent_p.e).abs() < 1e-8);

    let bw_loss = |m1: f64, m2: f64| {
        let f = |m: f64| ((m * m - 80.4_f64.powi(2)).powi(2) + (80.4 * 2.1_f64).powi(2)).ln();
        f(m1) + f(m2)
    };
    let loss_bw = bw_loss(s_bw.mass(wa_bw).unwrap(), s_bw.mass(wb_bw).unwrap());
    let loss_sq = bw_loss(s_sq.mass(wa_sq).unwrap(), s_sq.mass(wb_sq).unwrap());
    assert!(
        loss_bw <= loss_sq + 1e-9,
        "MaxProbBreitWignerInv loss ({loss_bw}) should be <= MinMassesSqInv loss ({loss_sq})"
    );
}

#[test]
fn min_mass_chi2_diff_and_bw_comb_jigsaws_recover_true_pairings() {
    // Construct two resonance decays:
    //   R1 (M = 80.4 GeV, W-like) -> j0 + j1
    //   R2 (M = 125.0 GeV, H-like) -> j2 + j3
    let j0 = FourVector::new(
        40.2,
        0.0,
        20.0,
        (40.2_f64.powi(2) + 20.0_f64.powi(2)).sqrt(),
    );
    let j1 = FourVector::new(
        -40.2,
        0.0,
        20.0,
        (40.2_f64.powi(2) + 20.0_f64.powi(2)).sqrt(),
    );
    let j2 = FourVector::new(
        0.0,
        62.5,
        -20.0,
        (62.5_f64.powi(2) + 20.0_f64.powi(2)).sqrt(),
    );
    let j3 = FourVector::new(
        0.0,
        -62.5,
        -20.0,
        (62.5_f64.powi(2) + 20.0_f64.powi(2)).sqrt(),
    );
    assert!(((j0 + j1).m() - 80.4).abs() < 1e-9);
    assert!(((j2 + j3).m() - 125.0).abs() < 1e-9);
    // Pass shuffled order [j0, j2, j1, j3] so true pairing is {0, 2} and {1, 3}.
    let jets = [j0, j2, j1, j3];

    // 1. MinMassChi2Comb (3D and transverse)
    for transverse in [false, true] {
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let x = b.add_decay_frame("X", lab).unwrap();
        let r1 = b.add_visible_frame("R1", x).unwrap();
        let r2 = b.add_visible_frame("R2", x).unwrap();
        let g = b.add_combinatoric_group("JETS");
        b.add_frame_to_group(g, r1).unwrap();
        b.add_frame_to_group(g, r2).unwrap();
        b.set_min_elements(g, r1, 2, true).unwrap();
        b.set_min_elements(g, r2, 2, true).unwrap();
        let cj = b
            .add_min_mass_chi2_comb_jigsaw("Chi2", g, 2, 2, vec![80.4, 125.0], vec![5.0, 8.0])
            .unwrap();
        b.add_comb_frame(cj, r1, 0).unwrap();
        b.add_comb_frame(cj, r2, 1).unwrap();
        b.add_object_frame(cj, r1, 0).unwrap();
        b.add_object_frame(cj, r2, 1).unwrap();
        if transverse {
            b.set_jigsaw_transverse(cj, true, Vec3::Z_AXIS).unwrap();
        }
        let tree = b.build().unwrap();
        let mut ev = EventData::new();
        ev.set_combinatoric(g, &jets);
        let solved = tree.analyze(&ev).unwrap();
        assert_eq!(solved.frame_elements(g, r1).unwrap(), vec![0, 2]);
        assert_eq!(solved.frame_elements(g, r2).unwrap(), vec![1, 3]);
    }

    // 2. MaxProbBreitWignerComb (3D and transverse)
    for transverse in [false, true] {
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let x = b.add_decay_frame("X", lab).unwrap();
        let r1 = b.add_visible_frame("R1", x).unwrap();
        let r2 = b.add_visible_frame("R2", x).unwrap();
        let g = b.add_combinatoric_group("JETS");
        b.add_frame_to_group(g, r1).unwrap();
        b.add_frame_to_group(g, r2).unwrap();
        b.set_min_elements(g, r1, 2, true).unwrap();
        b.set_min_elements(g, r2, 2, true).unwrap();
        let cj = b
            .add_max_prob_bw_comb_jigsaw("BW", g, 2, 2, vec![80.4, 125.0], vec![2.1, 4.1])
            .unwrap();
        b.add_comb_frame(cj, r1, 0).unwrap();
        b.add_comb_frame(cj, r2, 1).unwrap();
        b.add_object_frame(cj, r1, 0).unwrap();
        b.add_object_frame(cj, r2, 1).unwrap();
        if transverse {
            b.set_jigsaw_transverse(cj, true, Vec3::Z_AXIS).unwrap();
        }
        let tree = b.build().unwrap();
        let mut ev = EventData::new();
        ev.set_combinatoric(g, &jets);
        let solved = tree.analyze(&ev).unwrap();
        assert_eq!(solved.frame_elements(g, r1).unwrap(), vec![0, 2]);
        assert_eq!(solved.frame_elements(g, r2).unwrap(), vec![1, 3]);
    }

    // 3. MinMassDiffComb with 3 equal-mass pairs (n_comb = 3, n_mass = 3) — also exercises
    //    the fixed pairwise loop (upstream MinMassDiffCombJigsaw.cc:62 infinite-loop bug!).
    let p_a1 = FourVector::new(
        50.0,
        0.0,
        10.0,
        (50.0_f64.powi(2) + 10.0_f64.powi(2)).sqrt(),
    );
    let p_a2 = FourVector::new(
        -50.0,
        0.0,
        10.0,
        (50.0_f64.powi(2) + 10.0_f64.powi(2)).sqrt(),
    );
    let p_b1 = FourVector::new(0.0, 50.0, -5.0, (50.0_f64.powi(2) + 5.0_f64.powi(2)).sqrt());
    let p_b2 = FourVector::new(
        0.0,
        -50.0,
        -5.0,
        (50.0_f64.powi(2) + 5.0_f64.powi(2)).sqrt(),
    );
    let p_c1 = FourVector::new(35.355339, 35.355339, 0.0, 50.0);
    let p_c2 = FourVector::new(-35.355339, -35.355339, 0.0, 50.0);
    let six_jets = [p_a1, p_b1, p_c1, p_a2, p_b2, p_c2];

    for transverse in [false, true] {
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let x = b.add_decay_frame("X", lab).unwrap();
        let f0 = b.add_visible_frame("F0", x).unwrap();
        let f1 = b.add_visible_frame("F1", x).unwrap();
        let f2 = b.add_visible_frame("F2", x).unwrap();
        let g = b.add_combinatoric_group("JETS6");
        for &f in &[f0, f1, f2] {
            b.add_frame_to_group(g, f).unwrap();
            b.set_min_elements(g, f, 2, true).unwrap();
        }
        let cj = b.add_min_mass_diff_comb_jigsaw("Diff3", g, 3, 3).unwrap();
        for (slot, &f) in [f0, f1, f2].iter().enumerate() {
            b.add_comb_frame(cj, f, slot).unwrap();
            b.add_object_frame(cj, f, slot).unwrap();
        }
        if transverse {
            b.set_jigsaw_transverse(cj, true, Vec3::Z_AXIS).unwrap();
        }
        let tree = b.build().unwrap();
        let mut ev = EventData::new();
        ev.set_combinatoric(g, &six_jets);
        let solved = tree.analyze(&ev).unwrap();
        let m0 = solved.mass(f0).unwrap();
        let m1 = solved.mass(f1).unwrap();
        let m2 = solved.mass(f2).unwrap();
        assert!(
            (m0 - 100.0).abs() < 1e-4 && (m1 - 100.0).abs() < 1e-4 && (m2 - 100.0).abs() < 1e-4
        );
    }
}

// ============================================================================
// 5. Rational Charge (RFCharge)
// ============================================================================

#[test]
fn rational_charge_arithmetic_and_quark_combinatoric_constraints() {
    let up = Charge::new(2, 3);
    let anti_up = Charge::new(-2, 3);
    let down = Charge::new(-1, 3);
    let anti_down = Charge::new(1, 3);
    assert_eq!(up + anti_up, Charge::ZERO);
    assert_eq!(up + anti_up, 0);
    assert_eq!(up + down, Charge::new(1, 3));
    assert_eq!(up + anti_down, Charge::from_int(1));
    assert_eq!(Charge::new(4, 6), up);
    assert_eq!(Charge::new(-6, 9), anti_up);
    assert!(down < up);
    assert_eq!(up.to_string(), "2/3");
    assert_eq!(down.to_string(), "-1/3");
    assert_eq!(Charge::from_int(-1).to_string(), "-1");
    assert!((up.as_f64() - 2.0 / 3.0).abs() < 1e-15);
    assert!(Charge::try_new(1, 0).is_err());

    // Build a di-meson tree requiring two neutral quark-antiquark pairs (+2/3 + -2/3 = 0)
    // plus an ungrouped visible frame with static fractional charge +1/3.
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let root = b.add_decay_frame("ROOT", lab).unwrap();
    let m1 = b.add_visible_frame("M1", root).unwrap();
    let m2 = b.add_visible_frame("M2", root).unwrap();
    let spec = b.add_visible_frame("SPEC", root).unwrap();
    b.set_visible_charge(spec, Charge::new(1, 3)).unwrap();

    let g = b.add_combinatoric_group("QUARKS");
    b.add_frame_to_group(g, m1).unwrap();
    b.add_frame_to_group(g, m2).unwrap();
    b.set_min_elements(g, m1, 2, true).unwrap();
    b.set_min_elements(g, m2, 2, true).unwrap();
    let cj = b.add_min_masses_sq_comb_jigsaw("Mesons", g, 2, 2).unwrap();
    b.add_comb_frame(cj, m1, 0).unwrap();
    b.add_comb_frame(cj, m2, 1).unwrap();
    b.add_object_frame(cj, m1, 0).unwrap();
    b.add_object_frame(cj, m2, 1).unwrap();
    b.set_comb_charge(cj, 0, Charge::ZERO).unwrap();
    b.set_comb_charge(cj, 1, 0).unwrap();

    let tree = b.build().unwrap();
    let mut ev = EventData::new();
    // Collinear (+2/3, +2/3) pair would win on mass^2, but neutral constraint forces (+2/3, -2/3)!
    ev.set_visible(spec, fv(15.0, 0.0, 0.0, 1.0))
        .add_combinatoric_with_charge(g, fv(50.0, 0.1, 0.1, 1.0), up)
        .add_combinatoric_with_charge(g, fv(48.0, 0.12, 0.12, 1.0), up)
        .add_combinatoric_with_charge(g, fv(45.0, -0.2, 3.0, 1.0), anti_up)
        .add_combinatoric_with_charge(g, fv(42.0, -0.25, 3.05, 1.0), anti_up);

    let (solved, trace) = tree
        .analyze_traced(&ev, EngineTraceOptions::default())
        .unwrap();
    assert_eq!(trace.combinatoric_jigsaws[0].candidates.len(), 4);
    assert_eq!(solved.charge(m1).unwrap(), Charge::ZERO);
    assert_eq!(solved.charge(m2).unwrap(), Charge::ZERO);
    // Static charge +1/3 on ungrouped `spec` preserved by `ev.set_visible`!
    assert_eq!(solved.charge(spec).unwrap(), Charge::new(1, 3));
    assert_eq!(solved.charge(root).unwrap(), Charge::new(1, 3));
}

// ============================================================================
// 6. Nested SelfAssembling C++ RestFrames v1.0.0 pinned regression (Finding #2)
// ============================================================================

#[test]
fn nested_self_assembling_matches_cpp_restframes_leaf_energies() {
    // Inputs from prototype/inputs.h (SA_IN[5][4]).
    let sa_in = [
        FourVector::new(
            -197.99849932008908,
            28.224001611973442,
            20.033350003968806,
            201.24943506102449,
        ),
        FourVector::new(
            89.55037487502233,
            8.985007498214534,
            18.12024022869846,
            92.15390987877694,
        ),
        FourVector::new(
            61.90017111822588,
            42.34818550462765,
            -22.839022008535697,
            78.71226668255959,
        ),
        FourVector::new(
            55.2636596401731,
            -23.36510053851903,
            31.265718329624843,
            67.92308254685912,
        ),
        FourVector::new(
            22.679806071278865,
            44.56036800307177,
            -31.83267910741206,
            59.483774755436194,
        ),
    ];

    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let out = b.add_self_assembling_frame("OUT", lab).unwrap();
    let va = b.add_visible_frame("Va", out).unwrap();
    let sa2 = b.add_self_assembling_frame("SA2", out).unwrap();
    let vb = b.add_visible_frame("Vb", sa2).unwrap();

    let comb = b.add_combinatoric_group("G");
    b.add_frame_to_group(comb, va).unwrap();
    b.add_frame_to_group(comb, vb).unwrap();
    b.set_min_elements(comb, va, 1, true).unwrap();
    b.set_min_elements(comb, vb, 0, false).unwrap();

    let split = b
        .add_min_masses_sq_comb_jigsaw("Split", comb, 2, 2)
        .unwrap();
    b.add_comb_frame(split, va, 0).unwrap();
    b.add_comb_frame(split, vb, 1).unwrap();
    b.add_object_frame(split, va, 0).unwrap();
    b.add_object_frame(split, vb, 1).unwrap();

    let tree = b.build().unwrap();
    let mut ev = EventData::new();
    ev.set_combinatoric(comb, &sa_in);
    let solved = tree.analyze(&ev).unwrap();

    let sa2_leaves = solved.visible_descendants(sa2).unwrap();
    assert_eq!(sa2_leaves.len(), 4);
    let mut energies: Vec<f64> = sa2_leaves
        .iter()
        .map(|&f| solved.four_vector(f).unwrap().e)
        .collect();
    energies.sort_by(|a, b| b.partial_cmp(a).unwrap());

    let expected = [92.153910, 78.712267, 67.923083, 59.483775];
    for (&got, &exp) in energies.iter().zip(&expected) {
        assert!(
            (got - exp).abs() < 1e-5,
            "nested SA2 leaf energy mismatch: got {got:.6}, expected {exp:.6}"
        );
    }
    let total_sa2_e = solved.visible_four_vector(sa2).unwrap().e;
    assert!(
        (total_sa2_e - 298.273034).abs() < 1e-5,
        "SA2 total visible energy mismatch: got {total_sa2_e:.6}, expected 298.273034"
    );
}

// ============================================================================
// 7. ContraBoost massless + muon-mass pinned regression (Finding #10)
// ============================================================================

#[test]
fn contraboost_massless_and_muon_mass_pinned_values() {
    // Exact Cartesian inputs from prototype/inputs.h (CB_IN) with MET = (-20, 15, 0).
    let met = Vec3::new(-20.0, 15.0, 0.0);
    let cases = [
        // (label, va, vb, exp_m_xa, exp_m_x)
        (
            "m=0 (continuous massless limit)",
            FourVector::new(
                42.99014201065227,
                13.29840929976028,
                18.4838546611267,
                48.64825673273047,
            ),
            FourVector::new(
                -28.020961190567327,
                -25.667600860943736,
                -19.8016216087624,
                42.84978667784247,
            ),
            20.800918511,
            184.234729867,
        ),
        (
            "m=0.10566 (muon mass)",
            FourVector::new(
                42.99014201065227,
                13.29840929976028,
                18.4838546611267,
                48.64837147499652,
            ),
            FourVector::new(
                -28.020961190567327,
                -25.667600860943736,
                -19.8016216087624,
                42.84991694708644,
            ),
            20.801975497,
            184.234975991,
        ),
    ];

    let p = build_pair_tree(false, false);
    for (label, va_p, vb_p, exp_m_xa, exp_m_x) in cases {
        let mut ev = EventData::new();
        ev.set_visible(p.va, va_p)
            .set_visible(p.vb, vb_p)
            .set_invisible_met(p.inv, met);
        let s = p.tree.analyze(&ev).unwrap();
        let m_xa = s.mass(p.xa).unwrap();
        let m_xb = s.mass(p.xb).unwrap();
        let m_x = s.mass(p.x).unwrap();
        assert!(
            (m_xa - exp_m_xa).abs() < 1e-8,
            "{label}: M(Xa) got {m_xa:.9}, expected {exp_m_xa:.9}"
        );
        assert!(
            (m_xb - exp_m_xa).abs() < 1e-8,
            "{label}: M(Xb) got {m_xb:.9}, expected {exp_m_xa:.9}"
        );
        assert!(
            (m_x - exp_m_x).abs() < 1e-8,
            "{label}: M(X) got {m_x:.9}, expected {exp_m_x:.9}"
        );
    }
}

// ============================================================================
// 8. Nested error propagation & outer trial trace linking (Finding #8)
// ============================================================================

#[test]
fn nested_invalid_override_surfaces_real_cause_and_traces_link_outer_trial() {
    let (tree, h) = LabTree::jets_leps_isr();
    let jets = [
        fv(220.0, 0.3, 0.1, 12.0),
        fv(65.0, -0.8, 2.8, 8.0),
        fv(45.0, 0.9, -2.5, 6.0),
    ];
    let leps = [fv(32.0, -0.4, 2.9, 0.10566), fv(24.0, 0.7, -2.3, 0.10566)];
    let mut ev = EventData::new();
    ev.set_combinatoric(h.comb_j, &jets)
        .set_combinatoric(h.comb_l, &leps)
        .set_invisible_met(h.inv, Vec3::new(-160.0, -40.0, 0.0));

    // Invalid override on nested CombSplitSq_J must report InvalidOverride naming CombSplitSq_J!
    let err = tree
        .analyze_with_override(
            &ev,
            &[JigsawOverride::new(h.comb_split_j, 1000)],
            EngineTraceOptions::default(),
        )
        .expect_err("invalid nested override code 1000 must fail");
    match err {
        RjrError::InvalidOverride { message } => {
            assert!(
                message.contains("CombSplitSq_J"),
                "expected error to name CombSplitSq_J, got: {message}"
            );
        }
        other => panic!("expected InvalidOverride, got {other:?}"),
    }

    // Nested trial traces must record outer_trial_code = Some(code) while top-level has None!
    let (_solved, trace) = tree
        .analyze_traced(&ev, EngineTraceOptions::new().with_nested_trials(true))
        .unwrap();
    let top_isr = trace
        .combinatoric_jigsaws
        .iter()
        .find(|t| t.jigsaw == h.comb_split_isr)
        .unwrap();
    assert_eq!(top_isr.outer_trial_code, None);

    let nested_l: Vec<_> = trace
        .combinatoric_jigsaws
        .iter()
        .filter(|t| t.jigsaw == h.comb_split_l)
        .collect();
    assert_eq!(nested_l.len(), top_isr.candidates.len());
    for (tr, cand) in nested_l.iter().zip(&top_isr.candidates) {
        assert_eq!(tr.outer_trial_code, Some(cand.code));
    }
    assert!(trace
        .invisible_jigsaws
        .iter()
        .any(|t| t.jigsaw == h.inv_m && t.outer_trial_code.is_some()));
    let top_inv_split = trace
        .invisible_jigsaws
        .iter()
        .find(|t| t.jigsaw == h.inv_split)
        .unwrap();
    assert_eq!(top_inv_split.outer_trial_code, None);
}

// ============================================================================
// 9. Builder & analyze validation hardening (Finding #9)
// ============================================================================

#[test]
fn builder_and_analyze_validation_reject_invalid_trees_and_inputs() {
    // 1. Lab frame with 2 children -> InvalidTopology
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    b.add_visible_frame("V1", lab).unwrap();
    b.add_visible_frame("V2", lab).unwrap();
    assert!(matches!(b.build(), Err(RjrError::InvalidTopology { .. })));

    // 2. Zero / NaN rapidity axis -> InvalidConfiguration
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let s = b.add_decay_frame("S", lab).unwrap();
    let i = b.add_invisible_frame("I", s).unwrap();
    let g = b.add_invisible_group("INV");
    b.add_frame_to_group(g, i).unwrap();
    let eta = b.add_set_rapidity_inv_jigsaw("Eta", g).unwrap();
    assert!(matches!(
        b.set_rapidity_axis(eta, Vec3::ZERO),
        Err(RjrError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        b.set_rapidity_axis(eta, Vec3::new(f64::NAN, 0.0, 1.0)),
        Err(RjrError::InvalidConfiguration { .. })
    ));

    // 3. Oversized slot counts & zero transverse axis -> InvalidConfiguration
    let cg = b.add_combinatoric_group("CG");
    assert!(matches!(
        b.add_min_masses_sq_inv_jigsaw("TooMany", g, 65),
        Err(RjrError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        b.add_combined_cb_inv_jigsaw("TooManyCB", g, 33),
        Err(RjrError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        b.add_min_masses_sq_comb_jigsaw("BadComb1", cg, 1, 2),
        Err(RjrError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        b.add_min_masses_sq_comb_jigsaw("BadComb65", cg, 65, 2),
        Err(RjrError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        b.add_min_masses_sq_comb_jigsaw("BadMass0", cg, 2, 0),
        Err(RjrError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        b.add_min_mass_chi2_comb_jigsaw("BadSigma", cg, 2, 1, vec![80.0], vec![0.0]),
        Err(RjrError::InvalidConfiguration { .. })
    ));
    let good_c = b.add_min_masses_sq_comb_jigsaw("GoodC", cg, 2, 2).unwrap();
    assert!(matches!(
        b.set_jigsaw_transverse(good_c, true, Vec3::ZERO),
        Err(RjrError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        b.set_comb_search_mode(good_c, CombinatoricSearchMode::Beam { width: 0 }),
        Err(RjrError::InvalidConfiguration { .. })
    ));

    // 4. Empty group -> InvalidConfiguration
    let mut b_empty = TreeBuilder::new("LAB");
    let l = b_empty.lab_frame();
    b_empty.add_visible_frame("V", l).unwrap();
    let _empty_g = b_empty.add_combinatoric_group("EMPTY");
    assert!(matches!(
        b_empty.build(),
        Err(RjrError::InvalidConfiguration { .. })
    ));

    // 5. Orphan jigsaw (registered on group but resolves nothing) -> InvalidConfiguration
    let mut b_orphan = TreeBuilder::new("LAB");
    let l = b_orphan.lab_frame();
    let s = b_orphan.add_decay_frame("S", l).unwrap();
    let va = b_orphan.add_visible_frame("Va", s).unwrap();
    let ia = b_orphan.add_invisible_frame("Ia", s).unwrap();
    let ig = b_orphan.add_invisible_group("INV");
    b_orphan.add_frame_to_group(ig, ia).unwrap();
    b_orphan.add_set_mass_inv_jigsaw("M", ig).unwrap();
    // Orphan split jigsaw with no child frames attached:
    let _orphan = b_orphan
        .add_min_masses_sq_inv_jigsaw("Orphan", ig, 2)
        .unwrap();
    let _ = va;
    assert!(matches!(
        b_orphan.build(),
        Err(RjrError::InvalidConfiguration { .. })
    ));

    // 6. set_visible on grouped or non-visible frame -> InvalidInput
    let (jl_tree, jh) = LabTree::jets_leps_isr();
    let mut ev_bad = EventData::new();
    ev_bad
        .set_visible(jh.isr, fv(100.0, 0.0, 0.0, 10.0)) // ISR is grouped in JetsLeps_ISR!
        .set_combinatoric(jh.comb_j, &[fv(100.0, 0.0, 0.0, 10.0)]);
    assert!(matches!(
        jl_tree.analyze(&ev_bad),
        Err(RjrError::InvalidInput { .. })
    ));
    let mut ev_decay = EventData::new();
    ev_decay.set_visible(jh.cm, fv(100.0, 0.0, 0.0, 10.0)); // CM is Decay, not Visible!
    assert!(matches!(
        jl_tree.analyze(&ev_decay),
        Err(RjrError::InvalidInput { .. })
    ));

    // 7. Missing ungrouped visible input -> InvalidInput, explicit FourVector::ZERO -> Ok!
    let (lep_tree, lh) = LabTree::leps_isr();
    let leps = [fv(35.0, 0.4, 1.0, 0.10566), fv(28.0, -0.3, -2.0, 0.10566)];
    let mut ev_missing_isr = EventData::new();
    ev_missing_isr
        .set_combinatoric(lh.comb_l, &leps)
        .set_invisible_met(lh.inv, Vec3::new(-40.0, 20.0, 0.0));
    assert!(matches!(
        lep_tree.analyze(&ev_missing_isr),
        Err(RjrError::InvalidInput { .. })
    ));
    ev_missing_isr.set_visible(lh.isr, FourVector::ZERO);
    assert!(lep_tree.analyze(&ev_missing_isr).is_ok());

    // 8. Configurable max_combinatoric_trials cap
    let mut b_cap = TreeBuilder::new("LAB");
    b_cap.set_max_combinatoric_trials(8).unwrap();
    let l = b_cap.lab_frame();
    let cm = b_cap.add_decay_frame("CM", l).unwrap();
    let a = b_cap.add_visible_frame("A", cm).unwrap();
    let bf = b_cap.add_visible_frame("B", cm).unwrap();
    let g = b_cap.add_combinatoric_group("G");
    b_cap.add_frame_to_group(g, a).unwrap();
    b_cap.add_frame_to_group(g, bf).unwrap();
    b_cap.set_min_elements(g, a, 1, false).unwrap();
    b_cap.set_min_elements(g, bf, 1, false).unwrap();
    let cj = b_cap.add_min_masses_sq_comb_jigsaw("C", g, 2, 2).unwrap();
    b_cap.add_comb_frame(cj, a, 0).unwrap();
    b_cap.add_comb_frame(cj, bf, 1).unwrap();
    b_cap.add_object_frame(cj, a, 0).unwrap();
    b_cap.add_object_frame(cj, bf, 1).unwrap();
    let cap_tree = b_cap.build().unwrap();
    assert_eq!(cap_tree.max_combinatoric_trials(), 8);
    let mut ev4 = EventData::new();
    ev4.set_combinatoric(
        g,
        &[
            fv(50.0, 0.1, 0.2, 5.0),
            fv(40.0, -0.2, 1.5, 5.0),
            fv(30.0, 0.4, -2.0, 5.0),
            fv(20.0, -0.5, -0.5, 5.0),
        ],
    );
    assert!(matches!(
        cap_tree.analyze(&ev4),
        Err(RjrError::InvalidInput { .. })
    ));
}

// ============================================================================
// 10. Malformed LabTree JSON rejection & RuleRegistry serde (Finding #7)
// ============================================================================

#[cfg(feature = "serde")]
#[test]
fn malformed_lab_tree_json_rejected_and_rule_registry_round_trips() {
    use hep_rjr::engine::RuleRegistry;

    let (tree, h) = LabTree::jets_leps_isr();
    let json = tree.to_json_string().unwrap();

    // Valid round-trip succeeds and produces identical results.
    let decoded = LabTree::from_json_str(&json).unwrap();
    let mut ev = EventData::new();
    ev.set_combinatoric(
        h.comb_j,
        &[fv(180.0, 0.2, 0.1, 10.0), fv(70.0, -0.5, 2.5, 8.0)],
    )
    .set_combinatoric(
        h.comb_l,
        &[fv(30.0, 0.3, -2.8, 0.1), fv(22.0, -0.2, 2.9, 0.1)],
    )
    .set_invisible_met(h.inv, Vec3::new(-120.0, -20.0, 0.0));
    assert_eq!(
        tree.analyze(&ev).unwrap().mass(h.s).unwrap().to_bits(),
        decoded.analyze(&ev).unwrap().mass(h.s).unwrap().to_bits()
    );

    // Corrupt a child FrameId to 9999 -> must return Err, NEVER panic!
    let mut v: serde_json::Value = serde_json::from_str(&json).unwrap();
    v["frames"][1]["children"][0] = serde_json::json!(9999);
    let bad_child = serde_json::to_string(&v).unwrap();
    assert!(serde_json::from_str::<LabTree>(&bad_child).is_err());
    assert!(LabTree::from_json_str(&bad_child).is_err());

    // Corrupt a child StateId to 9999 -> Err
    let mut v2: serde_json::Value = serde_json::from_str(&json).unwrap();
    v2["frames"][0]["child_states"][0][0] = serde_json::json!(9999);
    assert!(serde_json::from_str::<LabTree>(&serde_json::to_string(&v2).unwrap()).is_err());

    // Corrupt lab_frame to 9999 -> Err
    let mut v3: serde_json::Value = serde_json::from_str(&json).unwrap();
    v3["lab_frame"] = serde_json::json!(9999);
    assert!(serde_json::from_str::<LabTree>(&serde_json::to_string(&v3).unwrap()).is_err());

    // Corrupt Charge with den = 0 -> Err
    let mut v4: serde_json::Value = serde_json::from_str(&json).unwrap();
    v4["frames"][3]["charge"] = serde_json::json!({"num": 1, "den": 0});
    assert!(serde_json::from_str::<LabTree>(&serde_json::to_string(&v4).unwrap()).is_err());

    // Named custom rules round-trip via RuleRegistry, while failing without a registry!
    let custom_isr = build_isr_tree(SplitMode::CustomSq, true, true);
    let custom_json = custom_isr.tree.to_json_string().unwrap();
    assert!(LabTree::from_json_str(&custom_json).is_err());

    let mut reg = RuleRegistry::new();
    reg.register_invisible("custom_set_mass", CustomSetMass)
        .register_combinatoric("sum_mass_sq", SumMassSq(2));
    let restored = LabTree::from_json_str_with_registry(&custom_json, &reg).unwrap();
    let mut ev2 = EventData::new();
    ev2.set_combinatoric(
        custom_isr.comb,
        &[fv(190.0, 0.2, 0.1, 10.0), fv(60.0, -0.4, 2.8, 7.0)],
    )
    .set_invisible_met(custom_isr.inv, Vec3::new(-110.0, -15.0, 0.0));
    assert_eq!(
        custom_isr
            .tree
            .analyze(&ev2)
            .unwrap()
            .mass(custom_isr.s)
            .unwrap()
            .to_bits(),
        restored
            .analyze(&ev2)
            .unwrap()
            .mass(custom_isr.s)
            .unwrap()
            .to_bits()
    );

    // Anonymous custom rule cannot serialize!
    let anon = build_isr_tree(SplitMode::CustomDiff, false, false);
    assert!(anon.tree.to_json_string().is_err());
}

// ============================================================================
// 11. Per-object u64 tags & Beam search mode
// ============================================================================

#[test]
fn per_object_tags_and_beam_search_high_multiplicity() {
    const BTAG: u64 = 1 << 0;

    // 1. Tag constraints: require a b-tag in slots `ba` and `bb`, forbid b-tag in `isr`.
    let mut b = TreeBuilder::new("LAB");
    let lab = b.lab_frame();
    let cm = b.add_decay_frame("CM", lab).unwrap();
    let isr = b.add_visible_frame("ISR", cm).unwrap();
    let ba = b.add_visible_frame("Ba", cm).unwrap();
    let bb = b.add_visible_frame("Bb", cm).unwrap();
    let g = b.add_combinatoric_group("JETS");
    for &f in &[isr, ba, bb] {
        b.add_frame_to_group(g, f).unwrap();
    }
    b.set_min_elements(g, isr, 1, false).unwrap();
    b.set_min_elements(g, ba, 1, true).unwrap();
    b.set_min_elements(g, bb, 1, true).unwrap();

    let cj = b
        .add_min_masses_sq_comb_jigsaw("TagSplit", g, 3, 3)
        .unwrap();
    b.add_comb_frame(cj, isr, 0).unwrap();
    b.add_comb_frame(cj, ba, 1).unwrap();
    b.add_comb_frame(cj, bb, 2).unwrap();
    b.add_object_frame(cj, isr, 0).unwrap();
    b.add_object_frame(cj, ba, 1).unwrap();
    b.add_object_frame(cj, bb, 2).unwrap();
    b.set_comb_forbidden_tags(cj, 0, BTAG).unwrap();
    b.set_comb_required_tags(cj, 1, BTAG).unwrap();
    b.set_comb_required_tags(cj, 2, BTAG).unwrap();

    let tree = b.build().unwrap();
    let mut ev = EventData::new();
    ev.add_combinatoric_with_tag(g, fv(250.0, 0.1, 0.1, 15.0), BTAG) // idx 0: b-jet
        .add_combinatoric_with_tag(g, fv(120.0, -0.3, 2.7, 10.0), 0) // idx 1: light
        .add_combinatoric_with_tag(g, fv(95.0, 0.5, -2.1, 12.0), BTAG) // idx 2: b-jet
        .add_combinatoric_with_tag(g, fv(70.0, -0.8, 0.4, 8.0), 0); // idx 3: light

    let solved = tree.analyze(&ev).unwrap();
    let isr_el = solved.frame_elements(g, isr).unwrap();
    let ba_el = solved.frame_elements(g, ba).unwrap();
    let bb_el = solved.frame_elements(g, bb).unwrap();
    assert!(!isr_el.contains(&0) && !isr_el.contains(&2));
    assert_eq!(isr_el, vec![1, 3]);
    assert!((ba_el == vec![0] && bb_el == vec![2]) || (ba_el == vec![2] && bb_el == vec![0]));

    // 2. Beam search on N = 16 jets with k = 3 partitions (3^16 = 43,046,721 > cap!).
    let mut b_beam = TreeBuilder::new("LAB");
    let l2 = b_beam.lab_frame();
    let cm2 = b_beam.add_decay_frame("CM", l2).unwrap();
    let f0 = b_beam.add_visible_frame("F0", cm2).unwrap();
    let f1 = b_beam.add_visible_frame("F1", cm2).unwrap();
    let f2 = b_beam.add_visible_frame("F2", cm2).unwrap();
    let g2 = b_beam.add_combinatoric_group("G16");
    for &f in &[f0, f1, f2] {
        b_beam.add_frame_to_group(g2, f).unwrap();
        b_beam.set_min_elements(g2, f, 2, false).unwrap();
    }
    let cj2 = b_beam
        .add_min_masses_sq_comb_jigsaw("Beam3", g2, 3, 3)
        .unwrap();
    for (slot, &f) in [f0, f1, f2].iter().enumerate() {
        b_beam.add_comb_frame(cj2, f, slot).unwrap();
        b_beam.add_object_frame(cj2, f, slot).unwrap();
    }
    b_beam
        .set_comb_search_mode(cj2, CombinatoricSearchMode::Beam { width: 32 })
        .unwrap();
    let beam_tree = b_beam.build().unwrap();
    assert_eq!(
        beam_tree.jigsaw(cj2).unwrap().search_mode(),
        CombinatoricSearchMode::Beam { width: 32 }
    );

    let mut ev16 = EventData::new();
    for k in 0..16 {
        let cluster = k % 3;
        let phi = (cluster as f64) * (2.0 * core::f64::consts::PI / 3.0) + 0.03 * (k as f64);
        ev16.add_combinatoric(
            g2,
            fv(
                30.0 + 4.0 * (k as f64),
                0.1 * ((k % 5) as f64 - 2.0),
                phi,
                5.0,
            ),
        );
    }
    let (solved16, tr16) = beam_tree
        .analyze_traced(&ev16, EngineTraceOptions::default())
        .unwrap();
    let n0 = solved16.frame_elements(g2, f0).unwrap().len();
    let n1 = solved16.frame_elements(g2, f1).unwrap().len();
    let n2 = solved16.frame_elements(g2, f2).unwrap().len();
    assert_eq!(n0 + n1 + n2, 16);
    assert!(n0 >= 2 && n1 >= 2 && n2 >= 2);
    assert!(tr16.combinatoric_jigsaws[0].winner_metric.is_finite());
}

// ============================================================================
// 12. EngineWorkspace reuse, zero-MET guard, batch / parallel deterministic errors,
//     and new SolvedTree RestFrame queries
// ============================================================================

#[test]
fn workspace_reuse_zero_met_batch_and_restframe_queries() {
    let (tree, h) = LabTree::jets_leps_isr();
    let (lep_tree, lh) = LabTree::leps_isr();

    // Check read-only LabTree inspection API
    assert_eq!(tree.n_frames(), 16);
    assert_eq!(tree.frames().len(), 16);
    assert_eq!(tree.frame(h.cm).unwrap().name(), "CM");
    assert_eq!(tree.n_jigsaws(), 6);
    assert_eq!(tree.jigsaws().len(), 6);
    assert_eq!(tree.jigsaw_name(h.inv_split).unwrap(), "InvSplit");
    assert_eq!(
        *tree.jigsaw_kind(h.inv_split).unwrap(),
        JigsawKind::MinMassesSqInv { n_pairs: 2 }
    );
    assert_eq!(tree.jigsaw_group(h.inv_split).unwrap(), h.inv);

    // Workspace reuse across multiple events AND switching trees safely!
    let mut ws = tree.new_workspace();
    let mut batch = Vec::new();
    for (objs, met) in synthetic_events(25) {
        let mut ev = EventData::new();
        ev.set_combinatoric(h.comb_j, &objs)
            .set_combinatoric(
                h.comb_l,
                &[fv(30.0, 0.2, 1.0, 0.1), fv(22.0, -0.4, -1.5, 0.1)],
            )
            .set_invisible_met(h.inv, met);
        let s_fresh = tree.analyze(&ev).unwrap();
        let s_ws = tree.analyze_with(&mut ws, &ev).unwrap();
        assert_eq!(
            s_fresh.mass(h.s).unwrap().to_bits(),
            s_ws.mass(h.s).unwrap().to_bits()
        );
        batch.push(ev);
    }

    // Pass same workspace to a completely different LabTree (Leps_ISR) -> auto-reinitializes safely!
    let mut ev_lep = EventData::new();
    ev_lep
        .set_visible(lh.isr, fv(140.0, 0.1, 0.3, 18.0))
        .set_combinatoric(
            lh.comb_l,
            &[fv(35.0, -0.3, 2.6, 0.1), fv(25.0, 0.5, -2.5, 0.1)],
        )
        .set_invisible_met(lh.inv, Vec3::new(-90.0, -30.0, 0.0));
    let s_lep = lep_tree.analyze_with(&mut ws, &ev_lep).unwrap();
    assert!(s_lep.mass(lh.s).unwrap() > 0.0);

    // Zero-MET event must stay finite (unified is_finite() guard in src/kernels.rs!)
    let mut ev_zero_met = EventData::new();
    ev_zero_met
        .set_combinatoric(
            h.comb_j,
            &[fv(120.0, 0.2, 0.1, 10.0), fv(80.0, -0.3, 2.8, 8.0)],
        )
        .set_combinatoric(h.comb_l, &[fv(30.0, 0.4, -2.5, 0.1)])
        .set_invisible_met(h.inv, Vec3::ZERO);
    let s_zm = tree.analyze_with(&mut ws, &ev_zero_met).unwrap();
    assert!(s_zm.mass(h.s).unwrap().is_finite());
    assert!(s_zm.four_vector(h.x1a).unwrap().is_finite());
    assert!(s_zm.four_vector(h.x1b).unwrap().is_finite());

    // Serial batch matches single solves; lenient batch preserves good rows and tags bad indices.
    let solved_batch = tree.analyze_batch(&batch).unwrap();
    assert_eq!(solved_batch.len(), batch.len());

    let mut bad_batch = batch.clone();
    // Corrupt events 7 and 19 (two bad events in the same batch).
    bad_batch[7] = EventData::new(); // 0 jets violates ISR min_elements = 1
    bad_batch[19] = EventData::new();
    let err_serial = tree
        .analyze_batch(&bad_batch)
        .expect_err("must fail on ev 7");
    assert!(
        err_serial.to_string().contains("event 7:"),
        "expected event 7 prefix, got: {err_serial}"
    );
    let lenient = tree.analyze_batch_lenient(&bad_batch);
    assert_eq!(lenient.len(), bad_batch.len());
    assert!(lenient[7].is_err());
    assert!(lenient[19].is_err());
    assert!(lenient[0].is_ok());
    assert!(lenient[10].is_ok());
    assert!(lenient[19]
        .as_ref()
        .unwrap_err()
        .to_string()
        .contains("event 19:"));

    #[cfg(feature = "rayon")]
    {
        let par_ok = tree.analyze_batch_par(&batch).unwrap();
        assert_eq!(par_ok.len(), batch.len());
        for (a, b) in solved_batch.iter().zip(&par_ok) {
            assert_eq!(
                a.mass(h.s).unwrap().to_bits(),
                b.mass(h.s).unwrap().to_bits()
            );
        }
        // Deterministic lowest-index error reporting across 20 repeated parallel runs!
        for _ in 0..20 {
            let err_par = tree
                .analyze_batch_par(&bad_batch)
                .expect_err("must fail deterministically on ev 7");
            assert!(
                matches!(err_par, RjrError::InvalidInput { ref message } if message.starts_with("event 7:")),
                "expected deterministic lowest-index 'event 7:', got: {err_par:?}"
            );
        }
        let par_lenient = tree.analyze_batch_par_lenient(&bad_batch);
        assert!(par_lenient[7]
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("event 7:"));
        assert!(par_lenient[19]
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("event 19:"));
        assert!(par_lenient[8].is_ok());
    }

    // Verify all newly added RestFrame query methods on SolvedTree!
    let s0 = &solved_batch[0];
    assert_eq!(s0.depth(h.lab).unwrap(), 0);
    assert_eq!(s0.depth(h.cm).unwrap(), 1);
    assert_eq!(s0.depth(h.s).unwrap(), 2);
    assert_eq!(s0.depth(h.x2a).unwrap(), 3);
    assert_eq!(s0.frame_depth(h.cm, h.x2a).unwrap(), Some(2));
    assert_eq!(s0.frame_depth(h.x2a, h.cm).unwrap(), None);
    assert_eq!(s0.frame_depth(h.s, h.s).unwrap(), Some(0));
    assert_eq!(s0.frame_at_depth(h.lab, 2, h.x2a).unwrap(), Some(h.s));
    assert_eq!(s0.sibling_frame(h.s).unwrap(), Some(h.isr));
    assert_eq!(s0.sibling_frame(h.lab).unwrap(), None);
    assert!(s0.descendant_frames(h.s).unwrap().contains(&h.x1a));
    assert_eq!(s0.invisible_descendants(h.s).unwrap(), vec![h.x1a, h.x1b]);
    assert!(s0.sum_visible_momentum(h.cm).unwrap() > 0.0);
    assert!(s0.sum_invisible_momentum(h.s).unwrap() >= 0.0);

    let mt = s0.transverse_mass(h.s, h.cm, h.lab, Vec3::Z_AXIS).unwrap();
    let pt = s0
        .transverse_momentum(h.s, h.cm, h.lab, Vec3::Z_AXIS)
        .unwrap();
    let tfv = s0
        .transverse_four_vector(h.s, h.cm, h.lab, Vec3::Z_AXIS)
        .unwrap();
    assert_eq!(mt.to_bits(), tfv.m().to_bits());
    assert_eq!(pt.to_bits(), tfv.vect().mag().to_bits());

    let dphi_inv = s0.delta_phi_invisible(h.s, Vec3::Z_AXIS, h.lab).unwrap();
    assert!((0.0..=core::f64::consts::PI + 1e-12).contains(&dphi_inv));
}

// ============================================================================
// 13. CombinedCBInv (n_cb = 2) & N >= 3 MinMassesSqInv coplanar / 4-body stress
// ============================================================================

#[test]
fn combined_cb_inv_four_invisible_edge_cases_and_mass_conservation() {
    // 4-invisible CombinedCBInvJigsaw (n_cb = 2): two independent ContraBoost pairs
    // coupled under a shared InvisibleGroup. Verify:
    //   1. Non-zero invisible minimum masses + massive visibles conserve total 4-momentum
    //      and respect per-child minimum masses.
    //   2. Massless visibles + zero invisible minimum masses stay finite (continuous M12
    //      limit, avoiding upstream 0/0 -> NaN).
    //   3. Tachyonic mode (min_mass = -1.0) produces finite, momentum-conserving splits.
    let build_ccb = |min_masses: [f64; 4]| {
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let root = b.add_decay_frame("ROOT", lab).unwrap();
        let p0 = b.add_decay_frame("P0", root).unwrap();
        let p1 = b.add_decay_frame("P1", root).unwrap();
        let mut ds = Vec::new();
        let mut vs = Vec::new();
        let mut is = Vec::new();
        for (k, &mm) in min_masses.iter().enumerate() {
            let parent = if k < 2 { p0 } else { p1 };
            let d = b.add_decay_frame(format!("D{k}"), parent).unwrap();
            let v = b.add_visible_frame(format!("V{k}"), d).unwrap();
            let i = b.add_invisible_frame(format!("I{k}"), d).unwrap();
            b.set_invisible_min_mass(i, mm).unwrap();
            ds.push(d);
            vs.push(v);
            is.push(i);
        }
        let inv = b.add_invisible_group("INV4");
        for &i in &is {
            b.add_frame_to_group(inv, i).unwrap();
        }
        b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
        let eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
        b.add_inv_visible_frame(eta, root, 0).unwrap();
        let ccb = b.add_combined_cb_inv_jigsaw("CCB2", inv, 2).unwrap();
        for k in 0..4 {
            b.add_inv_visible_frame(ccb, vs[k], k).unwrap();
            b.add_inv_invisible_frame(ccb, is[k], k).unwrap();
        }
        (b.build().unwrap(), inv, ds, vs, is, ccb)
    };

    // Case 1: Non-zero invisible min masses + massive visibles
    {
        let min_m = [10.0, 12.0, 15.0, 8.0];
        let (tree, inv, ds, vs, is, ccb) = build_ccb(min_m);
        let met = Vec3::new(-55.0, 38.0, 0.0);
        let mut ev = EventData::new();
        ev.set_visible(vs[0], fv(95.0, 0.4, 0.2, 18.0))
            .set_visible(vs[1], fv(82.0, -0.5, 1.9, 14.0))
            .set_visible(vs[2], fv(76.0, 0.7, -1.5, 20.0))
            .set_visible(vs[3], fv(68.0, -0.3, -2.7, 11.0))
            .set_invisible_met(inv, met);

        let (solved, trace) = tree
            .analyze_traced(&ev, EngineTraceOptions::default())
            .unwrap();
        let tr = trace
            .invisible_jigsaws
            .iter()
            .find(|t| t.jigsaw == ccb)
            .unwrap();
        assert_eq!(tr.branch, InvisibleSplitBranch::CombinedContraBoost);

        let mut inv_sum = FourVector::ZERO;
        for (k, &iv) in is.iter().enumerate() {
            let p = solved.four_vector(iv).unwrap();
            assert!(p.is_finite(), "I{k} must be finite");
            assert!(
                p.m() >= min_m[k] - 1e-6,
                "I{k} mass {} < min_mass {}",
                p.m(),
                min_m[k]
            );
            inv_sum += p;
        }
        assert!((inv_sum.px - met.x).abs() < 1e-7);
        assert!((inv_sum.py - met.y).abs() < 1e-7);
        assert!((inv_sum.e - tr.parent_p.e).abs() < 1e-7);
        for &d in &ds {
            assert!(solved.mass(d).unwrap().is_finite() && solved.mass(d).unwrap() > 0.0);
        }
    }

    // Case 2: Massless visibles + zero invisible minimum masses (continuous M12 limit, no NaN!)
    {
        let (tree, inv, ds, vs, is, ccb) = build_ccb([0.0; 4]);
        let met = Vec3::new(42.0, -33.0, 0.0);
        let mut ev = EventData::new();
        ev.set_visible(vs[0], fv(75.0, 0.3, 0.1, 0.0))
            .set_visible(vs[1], fv(64.0, -0.4, 2.2, 0.0))
            .set_visible(vs[2], fv(58.0, 0.6, -1.3, 0.0))
            .set_visible(vs[3], fv(49.0, -0.8, -2.8, 0.0))
            .set_invisible_met(inv, met);

        let (solved, trace) = tree
            .analyze_traced(&ev, EngineTraceOptions::default())
            .unwrap();
        let tr = trace
            .invisible_jigsaws
            .iter()
            .find(|t| t.jigsaw == ccb)
            .unwrap();
        assert_eq!(tr.branch, InvisibleSplitBranch::CombinedContraBoost);
        assert!(tr.parent_p.is_finite());

        let inv_sum = is.iter().fold(FourVector::ZERO, |acc, &iv| {
            let p = solved.four_vector(iv).unwrap();
            assert!(p.is_finite());
            acc + p
        });
        assert!((inv_sum.px - met.x).abs() < 1e-7);
        assert!((inv_sum.py - met.y).abs() < 1e-7);
        for &d in &ds {
            assert!(solved.mass(d).unwrap().is_finite() && solved.mass(d).unwrap() > 0.0);
        }
    }

    // Case 3: Tachyonic mode (min_mass = -1.0)
    {
        let (tree, inv, ds, vs, is, _) = build_ccb([-1.0; 4]);
        let met = Vec3::new(-30.0, -45.0, 0.0);
        let mut ev = EventData::new();
        ev.set_visible(vs[0], fv(85.0, 0.2, 0.4, 15.0))
            .set_visible(vs[1], fv(72.0, -0.6, 2.4, 12.0))
            .set_visible(vs[2], fv(66.0, 0.5, -1.2, 16.0))
            .set_visible(vs[3], fv(54.0, -0.7, -2.5, 10.0))
            .set_invisible_met(inv, met);

        let solved = tree.analyze(&ev).unwrap();
        let inv_sum = is.iter().fold(FourVector::ZERO, |acc, &iv| {
            let p = solved.four_vector(iv).unwrap();
            assert!(p.is_finite());
            acc + p
        });
        assert!((inv_sum.px - met.x).abs() < 1e-7);
        assert!((inv_sum.py - met.y).abs() < 1e-7);
        for &d in &ds {
            assert!(solved.mass(d).unwrap().is_finite());
        }
    }
}

#[test]
fn min_masses_sq_inv_n_ge_3_coplanar_and_four_body_stress() {
    let build_nbody = |n: usize, min_masses: &[f64]| {
        let mut b = TreeBuilder::new("LAB");
        let lab = b.lab_frame();
        let root = b.add_decay_frame("S", lab).unwrap();
        let mut vs = Vec::with_capacity(n);
        let mut is = Vec::with_capacity(n);
        for (k, &mm) in min_masses.iter().enumerate().take(n) {
            let d = b.add_decay_frame(format!("D{k}"), root).unwrap();
            let v = b.add_visible_frame(format!("V{k}"), d).unwrap();
            let i = b.add_invisible_frame(format!("I{k}"), d).unwrap();
            b.set_invisible_min_mass(i, mm).unwrap();
            vs.push(v);
            is.push(i);
        }
        let inv = b.add_invisible_group("INV");
        for &i in &is {
            b.add_frame_to_group(inv, i).unwrap();
        }
        b.add_set_mass_inv_jigsaw("InvM", inv).unwrap();
        let eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv).unwrap();
        b.add_inv_visible_frame(eta, root, 0).unwrap();
        let sp = b.add_min_masses_sq_inv_jigsaw("SplitN", inv, n).unwrap();
        for k in 0..n {
            b.add_inv_visible_frame(sp, vs[k], k).unwrap();
            b.add_inv_invisible_frame(sp, is[k], k).unwrap();
        }
        (b.build().unwrap(), inv, vs, is, sp)
    };

    // 1. N = 3 coplanar stress across xy, xz, yz, and oblique tilted planes (exercises 2D/SVD path).
    let min3 = [8.0, 12.0, 16.0];
    let (tree3, inv3, vs3, is3, sp3) = build_nbody(3, &min3);
    let coplanar_cases: [(&str, [FourVector; 3], Vec3); 4] = [
        (
            "xy-plane",
            [
                FourVector::from_vect_m(Vec3::new(80.0, 15.0, 0.0), 6.0),
                FourVector::from_vect_m(Vec3::new(-45.0, 62.0, 0.0), 5.0),
                FourVector::from_vect_m(Vec3::new(-30.0, -70.0, 0.0), 7.0),
            ],
            Vec3::new(25.0, -35.0, 0.0),
        ),
        (
            "xz-plane",
            [
                FourVector::from_vect_m(Vec3::new(75.0, 0.0, 30.0), 5.0),
                FourVector::from_vect_m(Vec3::new(-50.0, 0.0, 55.0), 6.0),
                FourVector::from_vect_m(Vec3::new(-20.0, 0.0, -68.0), 4.0),
            ],
            Vec3::new(35.0, 0.0, 0.0),
        ),
        (
            "yz-plane",
            [
                FourVector::from_vect_m(Vec3::new(0.0, 72.0, 22.0), 4.0),
                FourVector::from_vect_m(Vec3::new(0.0, -48.0, 58.0), 5.0),
                FourVector::from_vect_m(Vec3::new(0.0, -25.0, -64.0), 6.0),
            ],
            Vec3::new(0.0, -40.0, 0.0),
        ),
        (
            // Tilted plane z = x + 2y
            "tilted-plane",
            [
                FourVector::from_vect_m(Vec3::new(30.0, 10.0, 50.0), 5.0),
                FourVector::from_vect_m(Vec3::new(-40.0, 25.0, 10.0), 7.0),
                FourVector::from_vect_m(Vec3::new(15.0, -35.0, -55.0), 6.0),
            ],
            Vec3::new(-22.0, 18.0, 0.0),
        ),
    ];

    for (label, vis, met) in coplanar_cases {
        let mut ev = EventData::new();
        for k in 0..3 {
            ev.set_visible(vs3[k], vis[k]);
        }
        ev.set_invisible_met(inv3, met);
        let (solved, trace) = tree3
            .analyze_traced(&ev, EngineTraceOptions::default())
            .unwrap();
        let tr = trace
            .invisible_jigsaws
            .iter()
            .find(|t| t.jigsaw == sp3)
            .unwrap();
        assert_eq!(tr.branch, InvisibleSplitBranch::MinMassesSqMultiBody);

        let mut inv_sum = FourVector::ZERO;
        for (k, &iv) in is3.iter().enumerate() {
            let p = solved.four_vector(iv).unwrap();
            assert!(p.is_finite(), "{label}: I{k} non-finite");
            assert!(
                (p.m() - min3[k]).abs() < 1e-6,
                "{label}: I{k} mass {} != {}",
                p.m(),
                min3[k]
            );
            inv_sum += p;
        }
        assert!(
            (inv_sum.px - met.x).abs() < 1e-7 && (inv_sum.py - met.y).abs() < 1e-7,
            "{label}: MET conservation failed"
        );
        assert!(
            (inv_sum.m() - tr.parent_p.m()).abs() < 1e-6,
            "{label}: parent mass conservation failed"
        );
    }

    // 2. N = 4 non-coplanar 3D Kabsch SVD + Newton-Raphson GetPScale stress test (20 seeded events).
    let min4 = [5.0, 10.0, 15.0, 20.0];
    let (tree4, inv4, vs4, is4, sp4) = build_nbody(4, &min4);
    let mut ws4 = tree4.new_workspace();
    let mut seed = 0x517C_C1B7_2722_0A95_u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / ((1u64 << 53) as f64)
    };
    for idx in 0..20usize {
        let mut ev = EventData::new();
        for &v in &vs4 {
            ev.set_visible(
                v,
                fv(
                    35.0 + 140.0 * rnd(),
                    3.2 * rnd() - 1.6,
                    core::f64::consts::TAU * rnd() - core::f64::consts::PI,
                    3.0 + 15.0 * rnd(),
                ),
            );
        }
        let met = Vec3::new(160.0 * rnd() - 80.0, 160.0 * rnd() - 80.0, 0.0);
        ev.set_invisible_met(inv4, met);
        let (solved, trace) = tree4
            .analyze_traced(&ev, EngineTraceOptions::default())
            .unwrap();
        let solved_ws = tree4.analyze_with(&mut ws4, &ev).unwrap();
        let tr = trace
            .invisible_jigsaws
            .iter()
            .find(|t| t.jigsaw == sp4)
            .unwrap();
        assert_eq!(tr.branch, InvisibleSplitBranch::MinMassesSqMultiBody);

        let mut inv_sum = FourVector::ZERO;
        for (k, &iv) in is4.iter().enumerate() {
            let p = solved.four_vector(iv).unwrap();
            let p_ws = solved_ws.four_vector(iv).unwrap();
            assert_eq!(
                p.to_array().map(f64::to_bits),
                p_ws.to_array().map(f64::to_bits)
            );
            assert!(p.is_finite(), "4-body ev {idx} I{k} non-finite");
            assert!(
                (p.m() - min4[k]).abs() < 1e-6,
                "4-body ev {idx} I{k} mass {} != {}",
                p.m(),
                min4[k]
            );
            inv_sum += p;
        }
        assert!((inv_sum.px - met.x).abs() < 1e-7 && (inv_sum.py - met.y).abs() < 1e-7);
        assert!((inv_sum.m() - tr.parent_p.m()).abs() < 1e-6);
    }
}
