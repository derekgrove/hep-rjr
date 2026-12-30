//! The solved `LAB -> CM -> {ISR, S -> {X2a, X2b}}` frame tree: exact RestFrames state transport
//! from the lab down to every frame, self-assembling subtrees, and frame-to-frame queries.
//!
//! `Leps_ISR` uses the same tree with empty jet groups on both sides.

use core::ops::Range;

use crate::lorentz::{FourVector, Vec3};

use super::jets_leps_isr::ObjectSide;
use super::search::{reserve_to, Partition, SearchTables};

/// Minimum invariant mass below which `ReconstructionFrame::ReconstructFrame`
/// (`ReconstructionFrame.cc:278`) zeroes a child's boost vector.
const MIN_BOOSTABLE_MASS: f64 = 1e-5;

/// Minimum energy floor below which `RestFrame::GetFourVector` (`RestFrame.cc:468`)
/// returns a zero four-vector.
pub(super) const MIN_FRAME_ENERGY: f64 = 1e-8;

/// Canonical fixed indices for the 16 static frames of the `t = 0` (`JetsLeps_ISR`) tree.
pub mod frame_idx {
    /// Lab frame (`LAB`).
    pub const LAB: usize = 0;
    /// Center-of-mass frame (`CM`).
    pub const CM: usize = 1;
    /// Sparticle pair system (`S`).
    pub const S: usize = 2;
    /// Initial-state radiation system (`ISR`).
    pub const ISR: usize = 3;
    /// First sparticle parent hemisphere (`X2a`).
    pub const X2A: usize = 4;
    /// Second sparticle parent hemisphere (`X2b`).
    pub const X2B: usize = 5;
    /// Self-assembling jet frame on hemisphere `a` (`sJa`).
    pub const SJA: usize = 6;
    /// Self-assembling lepton frame on hemisphere `a` (`sLa`).
    pub const SLA: usize = 7;
    /// Invisible child on hemisphere `a` (`X1a`).
    pub const X1A: usize = 8;
    /// Self-assembling jet frame on hemisphere `b` (`sJb`).
    pub const SJB: usize = 9;
    /// Self-assembling lepton frame on hemisphere `b` (`sLb`).
    pub const SLB: usize = 10;
    /// Invisible child on hemisphere `b` (`X1b`).
    pub const X1B: usize = 11;
    /// Original combinatoric jet leaf frame on hemisphere `a` (`Ja`).
    pub const JA: usize = 12;
    /// Original combinatoric lepton leaf frame on hemisphere `a` (`La`).
    pub const LA: usize = 13;
    /// Original combinatoric jet leaf frame on hemisphere `b` (`Jb`).
    pub const JB: usize = 14;
    /// Original combinatoric lepton leaf frame on hemisphere `b` (`Lb`).
    pub const LB: usize = 15;
    /// Total count of static frames in `t = 0`.
    pub const COUNT: usize = 16;
}

use frame_idx::{CM, COUNT, ISR, JA, JB, LA, LAB, LB, S, SJA, SJB, SLA, SLB, X1A, X1B, X2A, X2B};

/// Frames from `LAB` (excluded) down to each static frame (included), indexed by [`frame_idx`].
const PATH_FROM_LAB: [&[usize]; COUNT] = [
    &[],
    &[CM],
    &[CM, S],
    &[CM, ISR],
    &[CM, S, X2A],
    &[CM, S, X2B],
    &[CM, S, X2A, SJA],
    &[CM, S, X2A, SLA],
    &[CM, S, X2A, X1A],
    &[CM, S, X2B, SJB],
    &[CM, S, X2B, SLB],
    &[CM, S, X2B, X1B],
    &[CM, S, X2A, SJA, JA],
    &[CM, S, X2A, SLA, LA],
    &[CM, S, X2B, SJB, JB],
    &[CM, S, X2B, SLB, LB],
];

/// Element groups of `S`, in the order used by every four-element array in this module.
pub(super) const JETS_A: usize = 0;
pub(super) const LEPS_A: usize = 1;
pub(super) const JETS_B: usize = 2;
pub(super) const LEPS_B: usize = 3;

/// Self-assembling frame and combinatoric leaf frame of each element group.
const GROUP_FRAMES: [(usize, usize); 4] = [(SJA, JA), (SLA, LA), (SJB, JB), (SLB, LB)];

/// Parent of a static frame (`None` for `LAB`).
pub(super) fn parent_of(frame: usize) -> Option<usize> {
    match PATH_FROM_LAB[frame] {
        [] => None,
        [_] => Some(LAB),
        [.., parent, _] => Some(*parent),
    }
}

/// Kinematic state of one frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct FrameState {
    /// Four-vector in the parent frame, clamped by `State::SetFourVector`.
    pub in_parent: FourVector,
    /// Boost from the parent (zero for leaves and for frames with `m <= 1e-5`).
    pub boost: Vec3,
    /// Four-vector transported to `LAB`.
    pub in_lab: FourVector,
}

/// A frame created inside a `SelfAssemblingRecoFrame`.
#[derive(Debug, Clone, Copy)]
pub(super) struct AssembledFrame {
    pub state: FrameState,
    /// Position of the parent in the same record list (`None`: the self-assembling frame).
    pub parent: Option<usize>,
    /// For a leaf, the position of its object within the element group.
    pub element: Option<usize>,
}

/// The solved tree together with its reusable working buffers.
#[derive(Debug, Default, Clone)]
pub(super) struct SolvedTree {
    pub frames: [FrameState; COUNT],
    /// Self-assembled frames of each element group, recorded only on request.
    pub assembled: [Vec<AssembledFrame>; 4],
    /// Lab four-vectors of the single objects of each group, in assembly order.
    lab_leaves: [Vec<FourVector>; 4],
    /// `ISR` elements, in the frame currently being reconstructed.
    pub isr: Vec<FourVector>,
    /// Visible elements of `S`, in the frame currently being reconstructed.
    groups: [Vec<FourVector>; 4],
    /// `[X1a, X1b]`, in the frame currently being reconstructed.
    invisible: [FourVector; 2],
    assembler: Assembler,
}

impl SolvedTree {
    pub fn reserve(&mut self, n_jets: usize, n_leps: usize) {
        reserve_to(&mut self.isr, n_jets);
        for (group, size) in [n_jets, n_leps, n_jets, n_leps].into_iter().enumerate() {
            reserve_to(&mut self.groups[group], size);
            reserve_to(&mut self.lab_leaves[group], size);
        }
        self.assembler.reserve(n_jets.max(n_leps));
    }

    /// Loads the lab states of one partition, with elements in input order.
    pub fn load(
        &mut self,
        tables: &SearchTables,
        partition: Partition,
        invisible: [FourVector; 2],
    ) {
        self.isr.clear();
        self.groups.iter_mut().for_each(Vec::clear);
        for (i, &jet) in tables.jets.iter().enumerate() {
            match partition.jet_side(i) {
                ObjectSide::Isr => self.isr.push(jet),
                ObjectSide::SideA => self.groups[JETS_A].push(jet),
                ObjectSide::SideB => self.groups[JETS_B].push(jet),
            }
        }
        for (i, &lepton) in tables.leptons.iter().enumerate() {
            match partition.lepton_side(i) {
                ObjectSide::SideB => self.groups[LEPS_B].push(lepton),
                _ => self.groups[LEPS_A].push(lepton),
            }
        }
        self.invisible = invisible;
    }

    /// Reconstructs every frame from the loaded lab states (`ReconstructionFrame.cc:262-335`,
    /// `SelfAssemblingRecoFrame.cc:111-299`).
    ///
    /// The caller sums `p_cm`, because the two topologies add their lab states in different
    /// orders. `record` additionally fills [`Self::assembled`].
    pub fn reconstruct(&mut self, p_cm: FourVector, record: bool) {
        let b_cm = self.store_decay(CM, p_cm);
        self.frames[LAB].in_parent = self.frames[CM].in_parent;
        boost_states(&mut self.isr, -b_cm);
        self.frames[ISR].in_parent = sum(&self.isr).state_clamped();
        self.boost_s_states(-b_cm);

        let [ja, la, jb, lb] = self.groups.each_ref().map(|group| sum(group));
        let [x1a, x1b] = self.invisible;
        let b_s = self.store_decay(S, ja + la + jb + lb + x1a + x1b);
        self.boost_s_states(-b_s);

        self.reconstruct_hemisphere(0, record);
        self.reconstruct_hemisphere(1, record);

        for frame in 0..COUNT {
            self.frames[frame].in_lab = self.four_vector_in(frame, LAB);
        }
    }

    /// Reconstructs `X2a` (`side == 0`) or `X2b` (`side == 1`) and everything below it from
    /// element states in the `S` frame.
    fn reconstruct_hemisphere(&mut self, side: usize, record: bool) {
        let (x2, x1) = [(X2A, X1A), (X2B, X1B)][side];
        let (jets, leps) = [(JETS_A, LEPS_A), (JETS_B, LEPS_B)][side];

        let p_x2 = sum(&self.groups[jets]) + sum(&self.groups[leps]) + self.invisible[side];
        let b_x2 = self.store_decay(x2, p_x2);
        boost_states(&mut self.invisible[side..=side], -b_x2);
        self.frames[x1].in_parent = self.invisible[side].state_clamped();

        for group in [jets, leps] {
            let (self_assembling, leaf) = GROUP_FRAMES[group];
            boost_states(&mut self.groups[group], -b_x2);
            let p_group = sum(&self.groups[group]);
            let b_group = self.store_decay(self_assembling, p_group);
            boost_states(&mut self.groups[group], -b_group);
            self.frames[leaf].in_parent = sum(&self.groups[group]).state_clamped();

            self.assembler.run(
                &self.groups[group],
                [self.frames[CM].boost, self.frames[S].boost, b_x2, b_group],
                &mut self.lab_leaves[group],
                record.then_some(&mut self.assembled[group]),
            );
        }
    }

    /// Stores a decay frame and returns the boost from its parent.
    fn store_decay(&mut self, frame: usize, p: FourVector) -> Vec3 {
        let boost = decay_boost(p);
        self.frames[frame].in_parent = p.state_clamped();
        self.frames[frame].boost = boost;
        boost
    }

    fn boost_s_states(&mut self, boost: Vec3) {
        for group in &mut self.groups {
            boost_states(group, boost);
        }
        boost_states(&mut self.invisible, boost);
    }

    /// Exact `RestFrame::GetFourVector(target)` (`RestFrame.cc:451-488`).
    pub fn four_vector_in(&self, frame: usize, target: usize) -> FourVector {
        let v = self.frames[frame].in_parent;
        if v.e <= MIN_FRAME_ENERGY {
            return FourVector::ZERO;
        }
        let to_parent = PATH_FROM_LAB[frame]
            .split_last()
            .map_or(&[][..], |(_, above)| above);
        boost_between(v, to_parent, PATH_FROM_LAB[target], |f| {
            self.frames[f].boost
        })
    }

    /// Exact `RestFrame::GetVisibleFourVector(LAB)` (`RestFrame.cc:490-515`) of the frame
    /// containing the element groups in `groups`.
    pub fn visible_in_lab(&self, groups: Range<usize>) -> FourVector {
        let mut total = FourVector::ZERO;
        for leaves in &self.lab_leaves[groups] {
            for &leaf in leaves {
                total += leaf;
            }
        }
        total
    }

    /// Exact `RestFrame::GetTransverseFourVector(target)` (`RestFrame.cc:633-671`)
    /// with default `axis = Z_AXIS` and `axis_frame = LAB`.
    pub fn transverse_four_vector_in(&self, frame: usize, target: usize) -> FourVector {
        let (p, _) = self.boost_across_beam(self.frames[frame].in_lab, target);
        p.transverse_projected(Vec3::Z_AXIS)
    }

    /// Exact `RestFrame::GetCosDecayAngle(other)` (`RestFrame.cc:912-931`).
    pub fn cos_decay_angle(&self, frame: usize, other: usize) -> f64 {
        let parent_direction = (-self.frames[frame].boost).unit();
        let other_direction = self.four_vector_in(other, frame).vect().unit();
        parent_direction.dot(other_direction)
    }

    /// Exact `RestFrame::GetDeltaPhiDecayAngle()` (`RestFrame.cc:997-1021`, `axis = Z_AXIS`,
    /// `frame = LAB`), given the frame's first child.
    pub fn delta_phi_decay_angle(&self, frame: usize, first_child: usize) -> f64 {
        let (p_child, boost_t) = self.boost_across_beam(self.frames[first_child].in_lab, frame);
        let v1 = boost_t - along_beam(boost_t);
        let v2 = p_child.vect() - along_beam(p_child.vect());
        v1.angle(v2)
    }

    /// Exact `RestFrame::GetDeltaPhiBoostVisible()` (`RestFrame.cc:1026-1046`, `axis = Z_AXIS`,
    /// `frame = LAB`), given the frame's visible four-vector in the lab.
    pub fn delta_phi_boost_visible(&self, frame: usize, visible_in_lab: FourVector) -> f64 {
        let (p_vis, boost_t) = self.boost_across_beam(visible_in_lab, frame);
        let v = p_vis.vect() - along_beam(p_vis.vect());
        v.angle(boost_t)
    }

    /// Boosts the lab four-vector `p` into the rest frame of `frame`, first along the beam and
    /// then across it, and returns it with the second boost.
    fn boost_across_beam(&self, p: FourVector, frame: usize) -> (FourVector, Vec3) {
        let p_frame = self.frames[frame].in_lab;
        let boost_z = along_beam(p_frame.boost_vector());
        let boost_t = p_frame.boost(-boost_z).boost_vector();
        (p.boost(-boost_z).boost(-boost_t), boost_t)
    }
}

/// Boosts `v` from the rest frame at the end of path `from` to the one at the end of path `to`
/// through their lowest common ancestor. Paths list frames from `LAB` (excluded) downwards.
pub(super) fn boost_between(
    mut v: FourVector,
    from: &[usize],
    to: &[usize],
    boost_of: impl Fn(usize) -> Vec3,
) -> FourVector {
    let common = from.iter().zip(to).take_while(|(a, b)| a == b).count();
    for &frame in from[common..].iter().rev() {
        v = boost_if_subluminal(v, boost_of(frame));
    }
    for &frame in &to[common..] {
        v = boost_if_subluminal(v, -boost_of(frame));
    }
    v
}

fn boost_if_subluminal(v: FourVector, boost: Vec3) -> FourVector {
    if boost.mag() < 1.0 {
        v.boost(boost)
    } else {
        v
    }
}

fn boost_states(states: &mut [FourVector], boost: Vec3) {
    if boost.mag() < 1.0 {
        for state in states {
            *state = state.boost(boost).state_clamped();
        }
    }
}

fn decay_boost(p: FourVector) -> Vec3 {
    if p.m() <= MIN_BOOSTABLE_MASS {
        Vec3::ZERO
    } else {
        p.boost_vector()
    }
}

fn along_beam(v: Vec3) -> Vec3 {
    Vec3::Z_AXIS.scale(v.dot(Vec3::Z_AXIS))
}

fn sum(states: &[FourVector]) -> FourVector {
    let mut total = FourVector::ZERO;
    for &state in states {
        total += state;
    }
    total
}

/// One object inside a self-assembling frame.
#[derive(Debug, Clone, Copy)]
struct Member {
    element: usize,
    /// Momentum used to choose the partition, in the frame being partitioned.
    p: FourVector,
    /// Reconstructed state, in the frame being reconstructed.
    state: FourVector,
    hemisphere: usize,
    is_probe: bool,
}

/// `SelfAssemblingRecoFrame` evaluation with reusable buffers.
#[derive(Debug, Default, Clone)]
struct Assembler {
    members: Vec<Member>,
    splits: Vec<usize>,
    boosts: Vec<Vec3>,
}

impl Assembler {
    fn reserve(&mut self, n: usize) {
        reserve_to(&mut self.members, n);
        reserve_to(&mut self.splits, n);
        reserve_to(&mut self.boosts, n + 4);
    }

    /// `Assemble()` followed by `ReconstructionFrame::AnalyzeEventRecursive()` for element
    /// `states` in the self-assembling frame, which `boosts` reaches from `LAB`. Writes the lab
    /// four-vector of every object to `lab_leaves` and, if given, every new frame to `records`.
    fn run(
        &mut self,
        states: &[FourVector],
        boosts: [Vec3; 4],
        lab_leaves: &mut Vec<FourVector>,
        mut records: Option<&mut Vec<AssembledFrame>>,
    ) {
        lab_leaves.clear();
        if let Some(records) = &mut records {
            records.clear();
        }
        if states.is_empty() {
            return;
        }

        self.members.clear();
        for (element, &state) in states.iter().enumerate() {
            let p = if state.m() < 0.0 {
                FourVector::from_vect_m(state.vect(), 0.0)
            } else {
                state
            };
            self.members.push(Member {
                element,
                p,
                state,
                hemisphere: 0,
                is_probe: false,
            });
        }
        self.splits.clear();
        partition_members(&mut self.members, &mut self.splits);

        self.boosts.clear();
        self.boosts.extend(boosts);
        let mut descent = Descent {
            splits: self.splits.iter(),
            boosts: &mut self.boosts,
            lab_leaves,
            records,
        };
        descent.reconstruct_children(&mut self.members, None);
    }
}

/// `SelfAssemblingRecoFrame::AssembleRecursive` (`SelfAssemblingRecoFrame.cc:189-283`): splits
/// `members` into the two hemispheres with the largest total momentum, recursively.
///
/// Reorders `members` so that each child frame is a contiguous run, heavier hemisphere first,
/// and appends the length of the first child of every frame to `splits` in depth-first order.
fn partition_members(members: &mut [Member], splits: &mut Vec<usize>) {
    let n = members.len();
    if n <= 2 {
        if n == 2 {
            splits.push(1);
        }
        return;
    }

    let mut total = FourVector::ZERO;
    for member in members.iter() {
        total += member.p;
    }
    let mut boost = total.boost_vector();
    if boost.mag() >= 1.0 || boost.mag().is_nan() {
        // C++ SetMagThetaPhi(0., theta, phi) produces a zero vector when mag > 1.
        boost = Vec3::ZERO;
    }
    for member in members.iter_mut() {
        let mass = member.p.m();
        if mass < 0.0 {
            member.p = FourVector::from_vect_m(member.p.vect(), mass);
        }
        member.p = member.p.boost(-boost);
    }

    let Some(probes) = best_probes(members) else {
        // Unreachable for finite vectors; deterministic fallback splits off the first member.
        splits.push(1);
        partition_members(&mut members[1..], splits);
        return;
    };

    // Accumulate the probes before the other members (C++ order).
    let normal = probes.normal(members);
    let mut hemisphere_sums = [FourVector::ZERO; 2];
    for (probe, hemisphere) in probes.members.into_iter().zip(probes.hemispheres) {
        members[probe].hemisphere = hemisphere;
        hemisphere_sums[hemisphere] += members[probe].p;
    }
    for (i, member) in members.iter_mut().enumerate() {
        member.is_probe = probes.members.contains(&i);
        if !member.is_probe {
            member.hemisphere = hemisphere_of(member.p, normal);
            hemisphere_sums[member.hemisphere] += member.p;
        }
    }

    let heavier = usize::from(hemisphere_sums[1].m() > hemisphere_sums[0].m());
    members.sort_by_key(|member| (member.hemisphere != heavier, !member.is_probe));
    let split = members
        .iter()
        .take_while(|member| member.hemisphere == heavier)
        .count();
    splits.push(split);
    let (first, second) = members.split_at_mut(split);
    partition_members(first, splits);
    partition_members(second, splits);
}

/// Two members spanning the plane that separates the hemispheres, and their own hemispheres.
struct Probes {
    members: [usize; 2],
    hemispheres: [usize; 2],
}

impl Probes {
    fn normal(&self, members: &[Member]) -> Vec3 {
        let [p0, p1] = self.members.map(|i| members[i].p.vect());
        p0.cross(p1)
    }
}

fn hemisphere_of(p: FourVector, normal: Vec3) -> usize {
    usize::from(p.vect().dot(normal) > 0.0)
}

/// Tries every probe pair and every placement of the pair, and returns the first one with the
/// largest `|p_0| + |p_1|` that leaves no hemisphere empty.
fn best_probes(members: &[Member]) -> Option<Probes> {
    let n = members.len();
    let mut best_momentum = -1.0;
    let mut best = None;
    for i in 0..n - 1 {
        for j in i + 1..n {
            let normal = members[i].p.vect().cross(members[j].p.vect());
            let mut counts = [0; 2];
            let mut sums = [FourVector::ZERO; 2];
            for (k, member) in members.iter().enumerate() {
                if k != i && k != j {
                    let hemisphere = hemisphere_of(member.p, normal);
                    counts[hemisphere] += 1;
                    sums[hemisphere] += member.p;
                }
            }
            for hemispheres in [[0, 0], [0, 1], [1, 0], [1, 1]] {
                let [h_i, h_j] = hemispheres;
                if h_i == h_j && counts[1 - h_i] == 0 {
                    continue;
                }
                let mut with_probes = sums;
                with_probes[h_i] += members[i].p;
                with_probes[h_j] += members[j].p;
                let momentum = with_probes[0].p() + with_probes[1].p();
                if momentum > best_momentum {
                    best_momentum = momentum;
                    best = Some(Probes {
                        members: [i, j],
                        hemispheres,
                    });
                }
            }
        }
    }
    best
}

/// State transport down a partitioned self-assembling frame.
struct Descent<'a> {
    splits: core::slice::Iter<'a, usize>,
    /// Boosts from `LAB` down to the current frame.
    boosts: &'a mut Vec<Vec3>,
    lab_leaves: &'a mut Vec<FourVector>,
    records: Option<&'a mut Vec<AssembledFrame>>,
}

impl Descent<'_> {
    /// Reconstructs the one or two children of the frame holding `members`. Both are stored
    /// before either is entered (C++ order).
    fn reconstruct_children(&mut self, members: &mut [Member], frame: Option<usize>) {
        if members.len() == 1 {
            let (only, _) = self.store_child(members, frame);
            self.lab_leaves.push(only.in_lab);
            return;
        }
        let split = self.splits.next().copied().unwrap_or(1);
        let (first, second) = members.split_at_mut(split);
        let (first_state, first_id) = self.store_child(first, frame);
        let (second_state, second_id) = self.store_child(second, frame);
        self.enter_child(first, first_state, first_id);
        self.enter_child(second, second_state, second_id);
    }

    /// Computes the child frame holding `members`, and returns it with its record position.
    fn store_child(&mut self, members: &[Member], parent: Option<usize>) -> (FrameState, usize) {
        let mut p = FourVector::ZERO;
        for member in members {
            p += member.state;
        }
        let element = match members {
            [leaf] => Some(leaf.element),
            _ => None,
        };
        let in_parent = p.state_clamped();
        let state = FrameState {
            in_parent,
            boost: element.map_or_else(|| decay_boost(p), |_| Vec3::ZERO),
            in_lab: self.to_lab(in_parent),
        };
        let Some(records) = &mut self.records else {
            return (state, 0);
        };
        records.push(AssembledFrame {
            state,
            parent,
            element,
        });
        (state, records.len() - 1)
    }

    fn enter_child(&mut self, members: &mut [Member], child: FrameState, id: usize) {
        if members.len() == 1 {
            self.lab_leaves.push(child.in_lab);
            return;
        }
        if child.boost.mag() < 1.0 {
            for member in members.iter_mut() {
                member.state = member.state.boost(-child.boost).state_clamped();
            }
        }
        self.boosts.push(child.boost);
        self.reconstruct_children(members, Some(id));
        self.boosts.pop();
    }

    fn to_lab(&self, mut v: FourVector) -> FourVector {
        if v.e <= MIN_FRAME_ENERGY {
            return FourVector::ZERO;
        }
        for &boost in self.boosts.iter().rev() {
            v = boost_if_subluminal(v, boost);
        }
        v
    }
}
