//! Composable kinematic and combinatoric jigsaws plus exact `RestFrames`
//! dependency analysis and cycle-breaking nested execution scheduling.

use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::frame::{FrameId, FrameSpec};
use crate::engine::group::{frame_set_equal, Group};
use crate::engine::state::{StateId, StateStore};
use crate::error::RjrError;
use crate::lorentz::{clamp_nonneg, get_p, FourVector, Vec3};
use crate::math;

/// Maximum combinatoric search space size (`n_comb^n_input`) guarded against
/// runaway enumeration unless overridden.
const MAX_COMBINATORIC_TRIALS: usize = 16_777_216; // 2^24

/// Opaque identifier for a [`Jigsaw`] inside a [`LabTree`](crate::engine::frame::LabTree).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JigsawId(pub usize);

impl fmt::Display for JigsawId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Jigsaw({})", self.0)
    }
}

/// Specific algorithm implemented by a [`Jigsaw`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum JigsawKind {
    /// Sets the invariant mass of an invisible state to its downstream minimum
    /// mass (`RestFrames::SetMassInvJigsaw`).
    SetMassInv,
    /// Sets the longitudinal rapidity of an invisible state along `axis` to
    /// match its visible dependency system (`RestFrames::SetRapidityInvJigsaw`).
    SetRapidityInv {
        /// Longitudinal axis (defaults to [`Vec3::Z_AXIS`]).
        axis: Vec3,
    },
    /// Splits an invisible state into `n_pairs` children minimizing the sum of
    /// squared visible+invisible masses (`RestFrames::MinMassesSqInvJigsaw`).
    MinMassesSqInv {
        /// Number of `(visible, invisible)` pairs (`>= 2`).
        n_pairs: usize,
    },
    /// Closed-form two-body contra-boost invisible split
    /// (`RestFrames::ContraBoostInvJigsaw`).
    ContraBoostInv,
    /// Combined multi-pair contra-boost invisible split
    /// (`RestFrames::CombinedCBInvJigsaw`).
    CombinedCBInv {
        /// Number of contra-boost pairs (`2 * n_cb` invisible/visible slots).
        n_cb: usize,
    },
    /// Combinatoric partition minimizing the sum of squared invariant masses
    /// (in 3D or projected transverse to `transverse_axis`) via base-`k`
    /// enumeration (`RestFrames::MinMassesSqCombJigsaw`).
    MinMassesSqComb {
        /// Number of output combinatoric partitions.
        n_comb: usize,
        /// Number of mass/object evaluation slots.
        n_mass: usize,
        /// Whether to project every dependency state perpendicular to `transverse_axis`.
        transverse: bool,
        /// Unit transverse projection axis.
        transverse_axis: Vec3,
    },
    /// Two-hemisphere combinatoric partition maximizing CM decay momentum via
    /// `O(N^3)` probe-pair plane splits when eligible, or `1 / get_p` fallback
    /// enumeration (`RestFrames::MinMassesCombJigsaw`).
    MinMassesComb {
        /// Whether to project inputs/states perpendicular to `transverse_axis`.
        transverse: bool,
        /// Unit transverse projection axis.
        transverse_axis: Vec3,
    },
}

/// Execution branch recorded when tracing an invisible jigsaw evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum InvisibleSplitBranch {
    /// `SetMassInvJigsaw` mass assignment.
    SetMass,
    /// `SetRapidityInvJigsaw` rapidity boost.
    SetRapidity,
    /// `MinMassesSqInvJigsaw` Branch A: `|BoostCM| >= 1` or an empty visible slot.
    MinMassesSqDegenerateCmOrEmpty,
    /// `MinMassesSqInvJigsaw` Branch B: `|BoostINV| >= 1` or `|BoostVIS| >= 1`.
    MinMassesSqDegenerateInvOrVis,
    /// `MinMassesSqInvJigsaw` Branch C (`N = 2`): closed-form two-body split.
    MinMassesSqTwoBody,
    /// `MinMassesSqInvJigsaw` Branch C (`N > 2`): optimal rotation + Newton-Raphson scale.
    MinMassesSqMultiBody,
    /// `ContraBoostInvJigsaw` closed-form split.
    ContraBoost,
    /// `CombinedCBInvJigsaw` multi-pair split.
    CombinedContraBoost,
}

/// Override forcing a specific combinatoric jigsaw to use a given base-`k`
/// assignment code instead of searching for the minimum metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JigsawOverride {
    /// Target combinatoric jigsaw identifier.
    pub jigsaw: JigsawId,
    /// Base-`n_comb` LSB-first assignment code (`0 .. n_comb^n_input`).
    pub code: usize,
}

/// Trace record of a single valid combinatoric candidate evaluated during search.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CombinatoricCandidateTrace {
    /// Base-`n_comb` LSB-first assignment code.
    pub code: usize,
    /// Assigned partition index (`0..n_comb`) for each input element in order.
    pub assignments: Vec<usize>,
    /// Evaluated objective metric value.
    pub metric: f64,
    /// Whether this candidate was selected (either as winner or by override).
    pub is_winner: bool,
    /// `metric - winner_metric`.
    pub delta_from_winner: f64,
}

/// Trace record of a combinatoric jigsaw execution.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CombinatoricJigsawTrace {
    /// Jigsaw identifier.
    pub jigsaw: JigsawId,
    /// Jigsaw name.
    pub name: String,
    /// Original group-element indices of the objects partitioned in this call.
    pub input_element_indices: Vec<usize>,
    /// Number of output partitions (`n_comb`).
    pub n_partitions: usize,
    /// All valid candidates evaluated (or the single overridden candidate).
    pub candidates: Vec<CombinatoricCandidateTrace>,
    /// Winning (or overridden) assignment code.
    pub winner_code: usize,
    /// Winning (or overridden) assignment vector (`0..n_comb` per input element).
    pub winner_assignments: Vec<usize>,
    /// Winning metric value.
    pub winner_metric: f64,
    /// `true` if forced by a [`JigsawOverride`].
    pub overridden: bool,
    /// `true` if `MinMassesComb` used its `O(N^3)` hemisphere algorithm.
    pub used_n3_hemisphere: bool,
}

/// Trace record of an invisible jigsaw execution.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InvisibleJigsawTrace {
    /// Jigsaw identifier.
    pub jigsaw: JigsawId,
    /// Jigsaw name.
    pub name: String,
    /// Execution branch taken.
    pub branch: InvisibleSplitBranch,
    /// Input parent invisible state four-vector.
    pub parent_p: FourVector,
    /// Minimum mass computed (if applicable).
    pub minimum_mass: Option<f64>,
    /// Output four-vectors stored in child invisible states.
    pub child_outputs: Vec<FourVector>,
}

/// Configuration and initialized wiring for a single jigsaw in a [`LabTree`](crate::engine::frame::LabTree).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Jigsaw {
    /// Unique identifier within the tree.
    pub id: JigsawId,
    /// Human-readable name.
    pub name: String,
    /// Display title.
    pub title: String,
    /// Owning group index.
    pub group: crate::engine::group::GroupId,
    /// Jigsaw algorithm variant and parameters.
    pub kind: JigsawKind,
    /// Output child frame sets (length = `n_children()`).
    pub child_frames: Vec<Vec<FrameId>>,
    /// Input dependency frame sets (length = `n_dep_slots()`).
    pub dep_frames: Vec<Vec<FrameId>>,
    /// Parent state assigned during `Group::resolve_unknowns`.
    pub parent_state: Option<StateId>,
    /// Child states created during `Group::resolve_unknowns`.
    pub child_states: Vec<StateId>,
    /// Collapsed dependency states initialized during `Jigsaw::InitializeAnalysis`.
    pub dep_states: Vec<Vec<StateId>>,
    /// All jigsaws this jigsaw depends on (from `InitializeDependancyJigsaws`).
    pub dependency_jigsaws: Vec<JigsawId>,
    /// Nested jigsaws executed inside each trial of a combinatoric jigsaw
    /// (`CombinatoricJigsaw::m_ExecuteJigsaws`).
    pub execute_jigsaws: Vec<JigsawId>,
    /// Minimum element counts per combinatoric child partition (combinatoric only).
    pub min_for_child: Vec<usize>,
    /// Exclusive flags per combinatoric child partition (combinatoric only).
    pub excl_for_child: Vec<bool>,
    /// Sum of `min_for_child` (combinatoric only).
    pub min_input_total: usize,
    /// Logical AND of `excl_for_child` (combinatoric only).
    pub excl_input_total: bool,
    /// Optional charge constraint per combinatoric child partition.
    pub charge_for_child: Vec<Option<i32>>,
    /// Optional charge constraint per combinatoric object slot.
    pub charge_for_object: Vec<Option<i32>>,
}

impl Jigsaw {
    /// Creates a new jigsaw with empty frame slots sized according to `kind`.
    pub fn new(
        id: JigsawId,
        name: impl Into<String>,
        group: crate::engine::group::GroupId,
        kind: JigsawKind,
    ) -> Self {
        let name = name.into();
        let title = name.clone();
        let n_child = kind_n_children(&kind);
        let n_deps = kind_n_dep_slots(&kind);
        Self {
            id,
            name,
            title,
            group,
            kind,
            child_frames: vec![Vec::new(); n_child],
            dep_frames: vec![Vec::new(); n_deps],
            parent_state: None,
            child_states: Vec::new(),
            dep_states: vec![Vec::new(); n_deps],
            dependency_jigsaws: Vec::new(),
            execute_jigsaws: Vec::new(),
            min_for_child: Vec::new(),
            excl_for_child: Vec::new(),
            min_input_total: 0,
            excl_input_total: true,
            charge_for_child: vec![None; n_child],
            charge_for_object: vec![None; n_deps],
        }
    }

    /// Returns `true` if this is an invisible jigsaw.
    #[inline]
    pub fn is_invisible(&self) -> bool {
        matches!(
            self.kind,
            JigsawKind::SetMassInv
                | JigsawKind::SetRapidityInv { .. }
                | JigsawKind::MinMassesSqInv { .. }
                | JigsawKind::ContraBoostInv
                | JigsawKind::CombinedCBInv { .. }
        )
    }

    /// Returns `true` if this is a combinatoric jigsaw.
    #[inline]
    pub fn is_combinatoric(&self) -> bool {
        !self.is_invisible()
    }

    /// Number of child states produced by this jigsaw (`m_Nchild`).
    #[inline]
    pub fn n_children(&self) -> usize {
        self.child_frames.len()
    }

    /// Number of dependency slots (`m_Ndeps`).
    #[inline]
    pub fn n_dep_slots(&self) -> usize {
        self.dep_frames.len()
    }

    /// Number of visible slots for an invisible jigsaw (`m_Nvis = m_Ndeps / 2`).
    #[inline]
    pub fn n_vis_slots(&self) -> usize {
        if self.is_invisible() {
            self.dep_frames.len() / 2
        } else {
            self.dep_frames.len()
        }
    }

    /// Whether this invisible jigsaw propagates mass-frame dependencies
    /// (`InvisibleJigsaw::m_InvMassDependancy`).
    #[inline]
    pub fn has_inv_mass_dependency(&self) -> bool {
        matches!(
            self.kind,
            JigsawKind::SetRapidityInv { .. }
                | JigsawKind::MinMassesSqInv { .. }
                | JigsawKind::ContraBoostInv
                | JigsawKind::CombinedCBInv { .. }
        )
    }

    /// Appends `frame` to output child slot `slot` without duplicates.
    pub fn add_child_frame(&mut self, frame: FrameId, slot: usize) {
        if slot < self.child_frames.len() && !self.child_frames[slot].contains(&frame) {
            self.child_frames[slot].push(frame);
        }
    }

    /// Appends `frame` to dependency slot `slot` without duplicates.
    pub fn add_dep_frame(&mut self, frame: FrameId, slot: usize) {
        if slot < self.dep_frames.len() && !self.dep_frames[slot].contains(&frame) {
            self.dep_frames[slot].push(frame);
        }
    }

    /// Removes all frames in `frames` from every child and dependency slot
    /// (`Jigsaw::RemoveFrames`, `Jigsaw.cc:364-380`).
    pub fn remove_frames(&mut self, frames: &[FrameId]) {
        for slot in &mut self.child_frames {
            slot.retain(|f| !frames.contains(f));
        }
        for slot in &mut self.dep_frames {
            slot.retain(|f| !frames.contains(f));
        }
    }

    /// Returns the union of all child frame slots (`Jigsaw::GetParentFrames`).
    pub fn parent_frames(&self) -> Vec<FrameId> {
        let mut out = Vec::new();
        for slot in &self.child_frames {
            for &f in slot {
                if !out.contains(&f) {
                    out.push(f);
                }
            }
        }
        out
    }

    /// Checks whether this jigsaw has valid non-empty disjoint child slots and
    /// non-empty required dependency slots (`Jigsaw::IsSoundBody`,
    /// `InvisibleJigsaw::IsSoundBody`, `CombinatoricJigsaw::IsSoundBody`).
    pub fn is_sound_body(&self) -> bool {
        let n_child = self.child_frames.len();
        if n_child == 0 {
            return false;
        }
        for i in 0..n_child {
            if self.child_frames[i].is_empty() {
                return false;
            }
            for j in (i + 1)..n_child {
                if self.child_frames[i]
                    .iter()
                    .any(|f| self.child_frames[j].contains(f))
                {
                    return false;
                }
            }
        }
        if self.is_invisible() {
            let n_vis = self.n_vis_slots();
            for i in 0..n_vis {
                if self.dep_frames[i].is_empty() {
                    return false;
                }
            }
        } else {
            for slot in &self.dep_frames {
                if slot.is_empty() {
                    return false;
                }
            }
        }
        true
    }

    /// Returns `true` iff this jigsaw is sound and its union of child frames
    /// equals `target_frames` (`Jigsaw::CanResolve`, `Jigsaw.cc:137-147`).
    pub fn can_resolve(&self, target_frames: &[FrameId]) -> bool {
        if !self.is_sound_body() {
            return false;
        }
        frame_set_equal(&self.parent_frames(), target_frames)
    }

    /// Returns `true` if `self` is a combinatoric jigsaw configured for transverse mode.
    #[inline]
    pub fn is_transverse(&self) -> bool {
        match self.kind {
            JigsawKind::MinMassesSqComb { transverse, .. }
            | JigsawKind::MinMassesComb { transverse, .. } => transverse,
            _ => false,
        }
    }

    /// Returns the unit transverse axis for combinatoric jigsaws.
    #[inline]
    pub fn transverse_axis(&self) -> Vec3 {
        match self.kind {
            JigsawKind::MinMassesSqComb {
                transverse_axis, ..
            }
            | JigsawKind::MinMassesComb {
                transverse_axis, ..
            } => transverse_axis,
            _ => Vec3::Z_AXIS,
        }
    }
}

fn kind_n_children(kind: &JigsawKind) -> usize {
    match *kind {
        JigsawKind::SetMassInv | JigsawKind::SetRapidityInv { .. } => 1,
        JigsawKind::MinMassesSqInv { n_pairs } => n_pairs,
        JigsawKind::ContraBoostInv | JigsawKind::MinMassesComb { .. } => 2,
        JigsawKind::CombinedCBInv { n_cb } => 2 * n_cb,
        JigsawKind::MinMassesSqComb { n_comb, .. } => n_comb,
    }
}

fn kind_n_dep_slots(kind: &JigsawKind) -> usize {
    match *kind {
        JigsawKind::SetMassInv => 0,
        JigsawKind::SetRapidityInv { .. } => 2,
        JigsawKind::MinMassesSqInv { n_pairs } => 2 * n_pairs,
        JigsawKind::ContraBoostInv => 4,
        JigsawKind::CombinedCBInv { n_cb } => 4 * n_cb,
        JigsawKind::MinMassesSqComb { n_mass, .. } => n_mass,
        JigsawKind::MinMassesComb { .. } => 2,
    }
}

/// Initializes dependency states for all jigsaws (`Jigsaw::InitializeAnalysis`,
/// `InvisibleJigsaw::InitializeAnalysis`, `CombinatoricJigsaw::InitializeAnalysis`),
/// computes dependency graphs (`InitializeDependancyJigsaws`), and builds the
/// top-level + nested execution lists (`LabRecoFrame::InitializeTreeJigsaws`,
/// `CombinatoricJigsaw::InitializeJigsawExecutionList`,
/// `InvisibleJigsaw::InitializeJigsawExecutionList`).
pub(crate) fn initialize_all_jigsaws(
    groups: &[Group],
    tree_group_order: &[usize],
    ungrouped_visible_states: &[StateId],
    jigsaws: &mut [Jigsaw],
    store: &StateStore,
) -> Result<Vec<JigsawId>, RjrError> {
    // 1. Collect active jigsaws in tree group order (LabRecoFrame.cc:187-212).
    let mut active_jigsaws: Vec<JigsawId> = Vec::new();
    for &g_idx in tree_group_order {
        for &jid in groups[g_idx].jigsaws() {
            if !active_jigsaws.contains(&jid) {
                active_jigsaws.push(jid);
            }
        }
    }

    // 2. Initialize dependency states and combinatoric element constraints.
    for &jid in &active_jigsaws {
        // InvisibleJigsaw::InitializeAnalysis (InvisibleJigsaw.cc:170-172):
        // if mass frames slot (m_Nvis + v) is empty, copy visible frames slot v.
        if jigsaws[jid.0].is_invisible() {
            let n_vis = jigsaws[jid.0].n_vis_slots();
            for v in 0..n_vis {
                if jigsaws[jid.0].dep_frames[n_vis + v].is_empty() {
                    let vis_frames = jigsaws[jid.0].dep_frames[v].clone();
                    jigsaws[jid.0].dep_frames[n_vis + v] = vis_frames;
                }
            }
        }

        // Jigsaw::InitializeAnalysis (Jigsaw.cc:262-325):
        // group dependency frames by owning group in tree DFS group order!
        let n_deps = jigsaws[jid.0].n_dep_slots();
        let mut resolved_dep_states = vec![Vec::new(); n_deps];

        for (d, dep_slot_states) in resolved_dep_states.iter_mut().enumerate().take(n_deps) {
            let mut per_group_frames: Vec<Vec<FrameId>> = vec![Vec::new(); tree_group_order.len()];
            let dep_frames = &jigsaws[jid.0].dep_frames[d];

            for &frame in dep_frames {
                let mut found_group = false;
                for (pos, &g_idx) in tree_group_order.iter().enumerate() {
                    if groups[g_idx].contains_frame(frame) {
                        if !per_group_frames[pos].contains(&frame) {
                            per_group_frames[pos].push(frame);
                        }
                        found_group = true;
                        break;
                    }
                }
                if !found_group {
                    let vis_sid = ungrouped_visible_states
                        .iter()
                        .copied()
                        .find(|&sid| store.get(sid).is_single_frame(frame))
                        .ok_or_else(|| RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' cannot find ungrouped state for frame {frame}",
                                jigsaws[jid.0].name
                            ),
                        })?;
                    if !dep_slot_states.contains(&vis_sid) {
                        dep_slot_states.push(vis_sid);
                    }
                }
            }

            for (pos, &g_idx) in tree_group_order.iter().enumerate() {
                if per_group_frames[pos].is_empty() {
                    continue;
                }
                let g_states = groups[g_idx].get_child_states(&per_group_frames[pos], store)?;
                for sid in g_states {
                    if !dep_slot_states.contains(&sid) {
                        dep_slot_states.push(sid);
                    }
                }
            }
        }
        jigsaws[jid.0].dep_states = resolved_dep_states;

        // CombinatoricJigsaw::InitializeAnalysis (CombinatoricJigsaw.cc:261-287).
        if jigsaws[jid.0].is_combinatoric() {
            let g_id = jigsaws[jid.0].group;
            let comb_group =
                groups[g_id.0]
                    .as_combinatoric()
                    .ok_or_else(|| RjrError::InvalidConfiguration {
                        message: format!(
                            "combinatoric jigsaw '{}' attached to non-combinatoric group",
                            jigsaws[jid.0].name
                        ),
                    })?;
            let n_comb = jigsaws[jid.0].n_children();
            let mut min_for_child = Vec::with_capacity(n_comb);
            let mut excl_for_child = Vec::with_capacity(n_comb);
            let mut min_total = 0usize;
            let mut excl_total = true;

            for c in 0..n_comb {
                let c_sid = jigsaws[jid.0].child_states[c];
                let mut n_tot = 0usize;
                let mut excl_tot = true;
                for &f in &store.get(c_sid).frames {
                    let constraint = comb_group.constraint_for(f).ok_or_else(|| {
                        RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' child frame {f} not in group '{}'",
                                jigsaws[jid.0].name, comb_group.name
                            ),
                        }
                    })?;
                    n_tot += constraint.min_elements;
                    excl_tot = excl_tot && constraint.exclusive;
                }
                min_for_child.push(n_tot);
                excl_for_child.push(excl_tot);
                min_total += n_tot;
                excl_total = excl_total && excl_tot;
            }
            let j = &mut jigsaws[jid.0];
            j.min_for_child = min_for_child;
            j.excl_for_child = excl_for_child;
            j.min_input_total = min_total;
            j.excl_input_total = excl_total;
        }
    }

    // 3. Initialize dependency jigsaw lists (InitializeDependancyJigsaws).
    for &jid in &active_jigsaws {
        let mut deps = Vec::new();
        fill_jigsaw_dependencies(jid, jigsaws, store, &mut deps);
        deps.retain(|&x| x != jid);

        if jigsaws[jid.0].is_invisible() {
            let mut mdeps = Vec::new();
            fill_invisible_mass_jigsaw_dependencies(jid, jigsaws, store, &mut mdeps);
            for x in mdeps {
                if x != jid && !deps.contains(&x) {
                    deps.push(x);
                }
            }
            let mut group_dependants = Vec::new();
            fill_group_jigsaw_dependants(jid, jigsaws, store, &mut group_dependants);
            group_dependants.retain(|&x| x != jid);
            deps.retain(|x| !group_dependants.contains(x));
        }
        jigsaws[jid.0].dependency_jigsaws = deps;
    }

    // 4. Build cycle-breaking execution list (LabRecoFrame.cc:213-227).
    let mut working_deps: Vec<Vec<JigsawId>> = jigsaws
        .iter()
        .map(|j| j.dependency_jigsaws.clone())
        .collect();
    let mut exec_jigsaws: Vec<JigsawId> = Vec::new();
    let mut todo_jigsaws: Vec<JigsawId> = Vec::new();

    for &jid in &active_jigsaws {
        init_execution_list_recursive(
            jid,
            jigsaws,
            store,
            &mut working_deps,
            &mut exec_jigsaws,
            &mut todo_jigsaws,
        )?;
    }

    Ok(todo_jigsaws)
}

fn fill_jigsaw_dependencies(
    jid: JigsawId,
    jigsaws: &[Jigsaw],
    store: &StateStore,
    out: &mut Vec<JigsawId>,
) {
    if out.contains(&jid) {
        return;
    }
    out.push(jid);

    let j = &jigsaws[jid.0];
    if let Some(ps) = j.parent_state {
        if let Some(pj) = store.get(ps).parent_jigsaw {
            fill_jigsaw_dependencies(pj, jigsaws, store, out);
        }
    }
    for slot in &j.dep_states {
        for &sid in slot {
            if let Some(pj) = store.get(sid).parent_jigsaw {
                fill_jigsaw_dependencies(pj, jigsaws, store, out);
            }
        }
    }
    // SetMassInvJigsaw::FillJigsawDependancies (SetMassInvJigsaw.cc:66-69).
    if matches!(j.kind, JigsawKind::SetMassInv) {
        fill_invisible_mass_jigsaw_dependencies(jid, jigsaws, store, out);
    }
}

fn fill_invisible_mass_jigsaw_dependencies(
    jid: JigsawId,
    jigsaws: &[Jigsaw],
    store: &StateStore,
    out: &mut Vec<JigsawId>,
) {
    let j = &jigsaws[jid.0];
    if !j.is_invisible() {
        return;
    }
    if j.has_inv_mass_dependency() {
        let n_vis = j.n_vis_slots();
        for slot in &j.dep_states[n_vis..(2 * n_vis)] {
            for &sid in slot {
                if let Some(pj) = store.get(sid).parent_jigsaw {
                    fill_jigsaw_dependencies(pj, jigsaws, store, out);
                }
            }
        }
    }
    for &csid in &j.child_states {
        if let Some(cj) = store.get(csid).child_jigsaw {
            if jigsaws[cj.0].is_invisible() {
                fill_invisible_mass_jigsaw_dependencies(cj, jigsaws, store, out);
            }
        }
    }
}

fn fill_group_jigsaw_dependencies(
    jid: JigsawId,
    jigsaws: &[Jigsaw],
    store: &StateStore,
    out: &mut Vec<JigsawId>,
) {
    if out.contains(&jid) {
        return;
    }
    out.push(jid);
    if let Some(ps) = jigsaws[jid.0].parent_state {
        if let Some(pj) = store.get(ps).parent_jigsaw {
            fill_group_jigsaw_dependencies(pj, jigsaws, store, out);
        }
    }
}

fn fill_group_jigsaw_dependants(
    jid: JigsawId,
    jigsaws: &[Jigsaw],
    store: &StateStore,
    out: &mut Vec<JigsawId>,
) {
    if out.contains(&jid) {
        return;
    }
    out.push(jid);
    for &csid in &jigsaws[jid.0].child_states {
        if let Some(cj) = store.get(csid).child_jigsaw {
            fill_group_jigsaw_dependants(cj, jigsaws, store, out);
        }
    }
}

fn init_execution_list_recursive(
    jid: JigsawId,
    jigsaws: &mut [Jigsaw],
    store: &StateStore,
    working_deps: &mut [Vec<JigsawId>],
    exec_jigsaws: &mut Vec<JigsawId>,
    todo_jigsaws: &mut Vec<JigsawId>,
) -> Result<(), RjrError> {
    if exec_jigsaws.contains(&jid) {
        return Ok(());
    }

    if jigsaws[jid.0].is_combinatoric() {
        jigsaws[jid.0].execute_jigsaws.clear();
    }

    // 1. Satisfy upstream jigsaws in the same group first.
    let mut group_deps = Vec::new();
    fill_group_jigsaw_dependencies(jid, jigsaws, store, &mut group_deps);
    group_deps.retain(|&x| x != jid);

    for &dep in group_deps.iter().rev() {
        if !exec_jigsaws.contains(&dep) {
            init_execution_list_recursive(
                dep,
                jigsaws,
                store,
                working_deps,
                exec_jigsaws,
                todo_jigsaws,
            )?;
        }
        working_deps[jid.0].retain(|&x| x != dep);
    }

    // 2. Satisfy remaining dependency jigsaws from back to front.
    let is_comb = jigsaws[jid.0].is_combinatoric();
    let mut guard = 0usize;
    let max_iter = jigsaws
        .len()
        .saturating_mul(jigsaws.len())
        .saturating_add(16);

    while !working_deps[jid.0].is_empty() {
        guard += 1;
        if guard > max_iter {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "unresolvable dependency cycle involving jigsaw '{}'",
                    jigsaws[jid.0].name
                ),
            });
        }
        let dep = *working_deps[jid.0].last().expect("non-empty working_deps");
        if exec_jigsaws.contains(&dep) {
            working_deps[jid.0].retain(|&x| x != dep);
            continue;
        }

        if is_comb && working_deps[dep.0].contains(&jid) {
            // Mutual cycle broken by nesting `dep` inside `jid`'s trial loop
            // (CombinatoricJigsaw.cc:202-211).
            let mut temp_todo = todo_jigsaws.clone();
            if !exec_jigsaws.contains(&jid) {
                exec_jigsaws.push(jid);
            }
            for &ej in &jigsaws[jid.0].execute_jigsaws {
                if !exec_jigsaws.contains(&ej) {
                    exec_jigsaws.push(ej);
                }
            }
            working_deps[jid.0].retain(|&x| x != dep);
            init_execution_list_recursive(
                dep,
                jigsaws,
                store,
                working_deps,
                exec_jigsaws,
                &mut temp_todo,
            )?;
            temp_todo.retain(|x| !todo_jigsaws.contains(x));
            exec_jigsaws.retain(|&x| x != jid);
            working_deps[jid.0].retain(|x| !exec_jigsaws.contains(x));
            for x in temp_todo {
                if !jigsaws[jid.0].execute_jigsaws.contains(&x) {
                    jigsaws[jid.0].execute_jigsaws.push(x);
                }
            }
        } else {
            init_execution_list_recursive(
                dep,
                jigsaws,
                store,
                working_deps,
                exec_jigsaws,
                todo_jigsaws,
            )?;
            working_deps[jid.0].retain(|&x| x != dep);
        }
    }

    if !exec_jigsaws.contains(&jid) {
        exec_jigsaws.push(jid);
        todo_jigsaws.push(jid);
    }
    Ok(())
}

/// Optional collector passed during event solve to record jigsaw traces.
pub(crate) struct JigsawTraceSink {
    pub include_nested_trials: bool,
    pub combinatoric_traces: Vec<CombinatoricJigsawTrace>,
    pub invisible_traces: Vec<InvisibleJigsawTrace>,
}

impl JigsawTraceSink {
    pub fn new(include_nested_trials: bool) -> Self {
        Self {
            include_nested_trials,
            combinatoric_traces: Vec::new(),
            invisible_traces: Vec::new(),
        }
    }
}

/// Evaluates `InvisibleState::GetMinimumMass()` (`InvisibleState.cc:81-88`).
pub(crate) fn state_minimum_mass(
    sid: StateId,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &StateStore,
) -> f64 {
    let s = store.get(sid);
    if let Some(cj) = s.child_jigsaw {
        return jigsaw_minimum_mass(cj, frames, jigsaws, store);
    }
    if s.frames.len() == 1 {
        frames[s.frames[0].0].min_mass
    } else {
        0.0
    }
}

/// Evaluates `InvisibleJigsaw::GetMinimumMass()` and its overrides.
pub(crate) fn jigsaw_minimum_mass(
    jid: JigsawId,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &StateStore,
) -> f64 {
    let j = &jigsaws[jid.0];
    match j.kind {
        JigsawKind::SetMassInv | JigsawKind::SetRapidityInv { .. } => {
            let mut m = 0.0;
            for &csid in &j.child_states {
                m += clamp_nonneg(state_minimum_mass(csid, frames, jigsaws, store));
            }
            m
        }
        JigsawKind::MinMassesSqInv { n_pairs } => {
            // MinMassesSqInvJigsaw.cc:56-94
            if n_pairs == 0 {
                return 0.0;
            }
            if n_pairs == 1 {
                return clamp_nonneg(state_minimum_mass(
                    j.child_states[0],
                    frames,
                    jigsaws,
                    store,
                ));
            }
            let mut p_vis = Vec::with_capacity(n_pairs);
            let mut p_vis_tot = FourVector::ZERO;
            for i in 0..n_pairs {
                let v = store.sum_four_vectors(&j.dep_states[i + n_pairs]);
                p_vis_tot += v;
                p_vis.push(v);
            }
            let boost = p_vis_tot.boost_vector();
            if boost.mag() >= 1.0 {
                let mut ecm = 0.0;
                for i in 0..n_pairs {
                    ecm += clamp_nonneg(state_minimum_mass(
                        j.child_states[i],
                        frames,
                        jigsaws,
                        store,
                    ));
                }
                return ecm;
            }
            let mut ecm = 0.0;
            for (i, pv) in p_vis.iter_mut().enumerate() {
                pv.boost_in_place(-boost);
                let p = pv.p();
                let minv = clamp_nonneg(state_minimum_mass(
                    j.child_states[i],
                    frames,
                    jigsaws,
                    store,
                ));
                ecm += (p * p + minv * minv).sqrt();
            }
            ecm
        }
        JigsawKind::ContraBoostInv => {
            // ContraBoostInvJigsaw.cc:49-83
            cb_pair_minimum_mass(
                state_minimum_mass(j.child_states[0], frames, jigsaws, store),
                state_minimum_mass(j.child_states[1], frames, jigsaws, store),
                store.sum_four_vectors(&j.dep_states[0]),
                store.sum_four_vectors(&j.dep_states[1]),
            )
        }
        JigsawKind::CombinedCBInv { n_cb } => {
            // CombinedCBInvJigsaw.cc:56-92
            if n_cb == 0 {
                return 0.0;
            }
            if n_cb == 1 {
                return cb_pair_minimum_mass(
                    state_minimum_mass(j.child_states[0], frames, jigsaws, store),
                    state_minimum_mass(j.child_states[1], frames, jigsaws, store),
                    store.sum_four_vectors(&j.dep_states[0]),
                    store.sum_four_vectors(&j.dep_states[1]),
                );
            }
            let mut m_min2 = 0.0;
            let mut minv2 = Vec::with_capacity(n_cb);
            for i in 0..n_cb {
                let m = cb_pair_minimum_mass(
                    state_minimum_mass(j.child_states[2 * i], frames, jigsaws, store),
                    state_minimum_mass(j.child_states[2 * i + 1], frames, jigsaws, store),
                    store.sum_four_vectors(&j.dep_states[2 * i]),
                    store.sum_four_vectors(&j.dep_states[2 * i + 1]),
                );
                let m2 = m * m;
                minv2.push(m2);
                m_min2 += m2;
            }

            let mut p_vis = Vec::with_capacity(n_cb);
            let mut m_vis2 = Vec::with_capacity(n_cb);
            for i in 0..n_cb {
                let pv = store.sum_four_vectors(&j.dep_states[2 * i])
                    + store.sum_four_vectors(&j.dep_states[2 * i + 1]);
                m_vis2.push(pv.m2());
                p_vis.push(pv);
            }

            for i in 0..(n_cb - 1) {
                for k in (i + 1)..n_cb {
                    let cross = clamp_nonneg((p_vis[i] + p_vis[k]).m2() - m_vis2[i] - m_vis2[k]);
                    if minv2[i] > m_vis2[i] || minv2[k] > m_vis2[k] {
                        let ri = if minv2[i] > 0.0 && m_vis2[i] <= 0.0 {
                            1.0
                        } else {
                            minv2[i] / m_vis2[i]
                        };
                        let rk = if minv2[k] > 0.0 && m_vis2[k] <= 0.0 {
                            1.0
                        } else {
                            minv2[k] / m_vis2[k]
                        };
                        let rmax = if ri > rk { ri } else { rk };
                        m_min2 += cross * rmax;
                    } else {
                        m_min2 += cross;
                        let di = minv2[i] - m_vis2[i];
                        let dk = minv2[k] - m_vis2[k];
                        let dmax = if di > dk { di } else { dk };
                        m_min2 += dmax * 2.0;
                    }
                }
            }
            clamp_nonneg(m_min2).sqrt()
        }
        JigsawKind::MinMassesSqComb { .. } | JigsawKind::MinMassesComb { .. } => 0.0,
    }
}

/// Exact `ContraBoostInvJigsaw::GetMinimumMass` / `CombinedCBInvJigsaw::GetCBMinimumMass`.
fn cb_pair_minimum_mass(
    mut minv1: f64,
    mut minv2: f64,
    pvis1: FourVector,
    pvis2: FourVector,
) -> f64 {
    let mvis1 = clamp_nonneg(pvis1.m());
    let mvis2 = clamp_nonneg(pvis2.m());
    let m12 = (pvis1 + pvis2).m();

    if minv1 < -0.5 && minv2 < -0.5 {
        return 2.0 * get_p(m12, mvis1, mvis2);
    }

    minv1 = clamp_nonneg(minv1);
    minv2 = clamp_nonneg(minv2);
    let minvmax = clamp_nonneg(minv1.max(minv2));
    let mvismin = mvis1.min(mvis2);
    let mvismax = mvis1.max(mvis2);

    if minv1 < mvis2 && minv2 < mvis1 {
        if minvmax <= mvismin {
            return clamp_nonneg(m12 * m12 + 4.0 * (minvmax - mvismin) * (minvmax + mvismax))
                .sqrt();
        }
        return m12;
    }

    if mvismin <= 0.0 && minvmax > 0.0 {
        return m12;
    }

    if mvismin <= 0.0 {
        return m12;
    }

    let num = (minv1 * minv1 - mvis2 * mvis2).max(minv2 * minv2 - mvis1 * mvis1);
    m12 * (1.0 + clamp_nonneg(num).sqrt() / mvismin)
}

/// Executes a single jigsaw (`Jigsaw::AnalyzeEvent`), recursively invoking
/// nested dependency jigsaws when needed and optionally recording traces.
pub(crate) fn execute_jigsaw(
    jid: JigsawId,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    overrides: &[JigsawOverride],
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
) -> Result<(), RjrError> {
    let j = &jigsaws[jid.0];
    match j.kind {
        JigsawKind::SetMassInv => exec_set_mass_inv(j, frames, jigsaws, store, trace, record_this),
        JigsawKind::SetRapidityInv { axis } => {
            exec_set_rapidity_inv(j, axis, store, trace, record_this)
        }
        JigsawKind::MinMassesSqInv { n_pairs } => {
            exec_min_masses_sq_inv(j, n_pairs, frames, jigsaws, store, trace, record_this)
        }
        JigsawKind::ContraBoostInv => {
            exec_contra_boost_inv(j, frames, jigsaws, store, trace, record_this)
        }
        JigsawKind::CombinedCBInv { n_cb } => {
            exec_combined_cb_inv(j, n_cb, frames, jigsaws, store, trace, record_this)
        }
        JigsawKind::MinMassesSqComb { .. } => exec_combinatoric(
            j,
            frames,
            jigsaws,
            store,
            overrides,
            trace,
            record_this,
            false,
        ),
        JigsawKind::MinMassesComb { .. } => exec_combinatoric(
            j,
            frames,
            jigsaws,
            store,
            overrides,
            trace,
            record_this,
            true,
        ),
    }
}

/// `SetMassInvJigsaw::AnalyzeEvent` (`SetMassInvJigsaw.cc:53-64`).
fn exec_set_mass_inv(
    j: &Jigsaw,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
) -> Result<(), RjrError> {
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let inv_p = store.four_vector(parent_sid);
    let m = clamp_nonneg(state_minimum_mass(
        j.child_states[0],
        frames,
        jigsaws,
        store,
    ));
    // Exact two-step construction: SetVectM followed by child State::SetFourVector.
    let updated = FourVector::from_vect_m(inv_p.vect(), m);
    store.set_four_vector(j.child_states[0], updated);
    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch: InvisibleSplitBranch::SetMass,
                parent_p: inv_p,
                minimum_mass: Some(m),
                child_outputs: vec![store.four_vector(j.child_states[0])],
            });
        }
    }
    Ok(())
}

/// `SetRapidityInvJigsaw::AnalyzeEvent` (`SetRapidityInvJigsaw.cc:51-72`).
fn exec_set_rapidity_inv(
    j: &Jigsaw,
    axis: Vec3,
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
) -> Result<(), RjrError> {
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let parent_p = store.four_vector(parent_sid);
    let mut inv_p = parent_p;
    let vis_p = store.sum_four_vectors(&j.dep_states[0]);

    let axis_u = axis.unit();
    let v_inv = inv_p.vect() - axis_u.scale(inv_p.vect().dot(axis_u));
    inv_p = FourVector::from_vect_m(v_inv, inv_p.m());

    if vis_p.e > 1e-8 {
        let boost_z = axis_u.scale(vis_p.boost_vector().dot(axis_u));
        // Preserves C++ `!(boostZ.Mag() >= 1.)` semantics (including NaN).
        if boost_z.mag().partial_cmp(&1.0) != Some(core::cmp::Ordering::Greater)
            && boost_z.mag().partial_cmp(&1.0) != Some(core::cmp::Ordering::Equal)
        {
            inv_p.boost_in_place(boost_z);
        }
    }

    store.set_four_vector(j.child_states[0], inv_p);
    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch: InvisibleSplitBranch::SetRapidity,
                parent_p,
                minimum_mass: None,
                child_outputs: vec![store.four_vector(j.child_states[0])],
            });
        }
    }
    Ok(())
}

/// `MinMassesSqInvJigsaw::AnalyzeEvent` (`MinMassesSqInvJigsaw.cc:96-306`).
fn exec_min_masses_sq_inv(
    j: &Jigsaw,
    n_pairs: usize,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
) -> Result<(), RjrError> {
    if n_pairs <= 1 {
        return Err(RjrError::InvalidConfiguration {
            message: format!(
                "MinMassesSqInvJigsaw '{}' requires at least 2 pairs, got {n_pairs}",
                j.name
            ),
        });
    }
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;

    let parent_p = store.four_vector(parent_sid);
    let mut inv = parent_p;
    let minv_tot = inv.m();

    let mut vis = FourVector::ZERO;
    let mut p_vis = Vec::with_capacity(n_pairs);
    let mut n_nonzero = 0usize;
    for i in 0..n_pairs {
        let pv = store.sum_four_vectors(&j.dep_states[i]);
        vis += pv;
        if pv.e > 1e-6 {
            n_nonzero += 1;
        }
        p_vis.push(pv);
    }

    let boost_cm = (vis + inv).boost_vector();

    // Branch A: |BoostCM| >= 1 or empty visible slot (MinMassesSqInvJigsaw.cc:121-130).
    if boost_cm.mag() >= 1.0 || n_nonzero < n_pairs {
        let m0 = clamp_nonneg(state_minimum_mass(
            j.child_states[0],
            frames,
            jigsaws,
            store,
        ));
        let p0 = FourVector::from_vect_m(inv.vect(), m0);
        store.set_four_vector(j.child_states[0], p0);
        for i in 1..n_pairs {
            let mi = clamp_nonneg(state_minimum_mass(
                j.child_states[i],
                frames,
                jigsaws,
                store,
            ));
            let pi = FourVector::from_vect_m(Vec3::ZERO, mi);
            store.set_four_vector(j.child_states[i], pi);
        }
        if record_this {
            if let Some(sink) = trace {
                sink.invisible_traces.push(InvisibleJigsawTrace {
                    jigsaw: j.id,
                    name: j.name.clone(),
                    branch: InvisibleSplitBranch::MinMassesSqDegenerateCmOrEmpty,
                    parent_p,
                    minimum_mass: Some(minv_tot),
                    child_outputs: j
                        .child_states
                        .iter()
                        .map(|&s| store.four_vector(s))
                        .collect(),
                });
            }
        }
        return Ok(());
    }

    // Boost aggregate INV and aggregate VIS directly (MinMassesSqInvJigsaw.cc:132-138), then each p_vis[i].
    inv.boost_in_place(-boost_cm);
    vis.boost_in_place(-boost_cm);
    for pv in &mut p_vis {
        pv.boost_in_place(-boost_cm);
    }

    let boost_inv = inv.boost_vector();
    let boost_vis = vis.boost_vector();

    // Branch B: |BoostINV| >= 1 or |BoostVIS| >= 1 (MinMassesSqInvJigsaw.cc:140-150).
    if boost_inv.mag() >= 1.0 || boost_vis.mag() >= 1.0 {
        let m0 = clamp_nonneg(state_minimum_mass(
            j.child_states[0],
            frames,
            jigsaws,
            store,
        ));
        let p0 = FourVector::from_vect_m(inv.vect(), m0).boost(boost_cm);
        store.set_four_vector(j.child_states[0], p0);
        for i in 1..n_pairs {
            let mi = clamp_nonneg(state_minimum_mass(
                j.child_states[i],
                frames,
                jigsaws,
                store,
            ));
            let pi = FourVector::from_vect_m(Vec3::ZERO, mi);
            store.set_four_vector(j.child_states[i], pi);
        }
        if record_this {
            if let Some(sink) = trace {
                sink.invisible_traces.push(InvisibleJigsawTrace {
                    jigsaw: j.id,
                    name: j.name.clone(),
                    branch: InvisibleSplitBranch::MinMassesSqDegenerateInvOrVis,
                    parent_p,
                    minimum_mass: Some(minv_tot),
                    child_outputs: j
                        .child_states
                        .iter()
                        .map(|&s| store.four_vector(s))
                        .collect(),
                });
            }
        }
        return Ok(());
    }

    // Branch C: normal split (MinMassesSqInvJigsaw.cc:152-186).
    let mut p_inv = Vec::with_capacity(n_pairs);
    let mut m_inv = Vec::with_capacity(n_pairs);
    for (i, &pv) in p_vis.iter().enumerate() {
        let mi = clamp_nonneg(state_minimum_mass(
            j.child_states[i],
            frames,
            jigsaws,
            store,
        ));
        m_inv.push(mi);
        let pi = pv.boost(-boost_vis);
        p_inv.push(FourVector::from_vect_m(pi.vect(), mi));
    }

    for pv in &mut p_vis {
        pv.boost_in_place(-boost_inv);
    }

    let branch = if n_pairs == 2 {
        let vdiff = (p_vis[0].vect() - p_vis[1].vect()).unit();
        let pinv = get_p(minv_tot, m_inv[0], m_inv[1]);
        p_inv[0] = FourVector::from_vect_m(vdiff.scale(pinv), m_inv[0]);
        p_inv[1] = FourVector::from_vect_m(vdiff.scale(-pinv), m_inv[1]);
        InvisibleSplitBranch::MinMassesSqTwoBody
    } else {
        apply_optimal_rotation(&p_vis, &mut p_inv);
        let k = get_p_scale(minv_tot, &p_inv, &m_inv);
        for (pi, &mi) in p_inv.iter_mut().zip(&m_inv) {
            *pi = FourVector::from_vect_m(pi.vect().scale(k), mi);
        }
        InvisibleSplitBranch::MinMassesSqMultiBody
    };

    for (i, pi) in p_inv.iter_mut().enumerate() {
        pi.boost_in_place(boost_inv);
        pi.boost_in_place(boost_cm);
        store.set_four_vector(j.child_states[i], *pi);
    }

    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch,
                parent_p,
                minimum_mass: Some(minv_tot),
                child_outputs: j
                    .child_states
                    .iter()
                    .map(|&s| store.four_vector(s))
                    .collect(),
            });
        }
    }
    Ok(())
}

/// Newton-Raphson momentum scale solver (`MinMassesSqInvJigsaw::GetPScale`,
/// `MinMassesSqInvJigsaw.cc:190-220`).
fn get_p_scale(minv: f64, p_inv: &[FourVector], m_inv: &[f64]) -> f64 {
    let n = p_inv.len();
    let mut p_inv2 = Vec::with_capacity(n);
    let mut ek = 0.0;
    let mut fk = 0.0;
    for i in 0..n {
        let p = p_inv[i].p();
        let p2 = p * p;
        p_inv2.push(p2);
        ek += (m_inv[i] * m_inv[i] + p2).sqrt();
        fk += m_inv[i];
    }
    if fk > minv || ek <= 0.0 {
        return 0.0;
    }

    let mut k2 = minv / ek;
    k2 *= k2;
    let mut dk2 = k2;
    let mut count = 0usize;
    while dk2.abs() >= 1e-10 && count < 100 {
        let mut f = -minv;
        let mut df = 0.0;
        for i in 0..n {
            let e = clamp_nonneg(m_inv[i] * m_inv[i] + k2 * p_inv2[i]).sqrt();
            f += e;
            if e > 0.0 {
                df += p_inv2[i] / e;
            }
        }
        if df == 0.0 {
            break;
        }
        dk2 = 2.0 * f / df;
        k2 -= dk2;
        count += 1;
    }
    clamp_nonneg(k2).sqrt()
}

/// Rodrigues right-handed rotation of `v` by `angle` radians around `axis`,
/// matching ROOT `TVector3::Rotate(Double_t angle, const TVector3& axis)`.
fn rotate_around(v: Vec3, angle: f64, axis: Vec3) -> Vec3 {
    let mag = axis.mag();
    if mag <= 0.0 {
        return v;
    }
    let u = axis.scale(1.0 / mag);
    let (s, c) = math::sincos(angle);
    let one_minus_c = 1.0 - c;
    let u_dot_v = u.dot(v);
    let u_cross_v = u.cross(v);
    v.scale(c) + u.scale(one_minus_c * u_dot_v) + u_cross_v.scale(s)
}

/// Optimal 2D/3D Kabsch rotation aligning `p_inv` onto `p_vis`
/// (`MinMassesSqInvJigsaw::ApplyOptimalRotation`, `MinMassesSqInvJigsaw.cc:223-306`).
fn apply_optimal_rotation(p_vis: &[FourVector], p_inv: &mut [FourVector]) {
    let n = p_inv.len();
    let mut z = Vec3::ZERO;
    let mut index = 0usize;
    while z.mag() <= 0.0 && index < n {
        z = p_inv[index].vect().cross(p_vis[index].vect());
        index += 1;
    }
    if z.mag() <= 0.0 {
        return; // already aligned
    }
    z = z.unit();

    let mut is_2d = true;
    for i in 0..n {
        if z.dot(p_vis[i].vect().unit()) > 1e-8 {
            is_2d = false;
            break;
        }
        if z.dot(p_inv[i].vect().unit()) > 1e-8 {
            is_2d = false;
            break;
        }
    }

    if is_2d {
        let mut x = Vec3::ZERO;
        for i in 0..n {
            x += p_vis[i].vect() - p_inv[i].vect();
        }
        if x.mag() <= 0.0 {
            return;
        }
        x = x.unit();
        let y = z.cross(x).unit();

        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n {
            let pv = p_vis[i].vect();
            let pi = p_inv[i].vect();
            num += pv.dot(y) * (pv.dot(x) - pi.dot(x));
            den += pv.dot(pi);
        }

        let theta = math::atan2(num, den);
        for pi in p_inv.iter_mut() {
            let rot = rotate_around(pi.vect(), theta, -z);
            *pi = FourVector::new(rot.x, rot.y, rot.z, pi.e);
        }
        return;
    }

    // 3D Kabsch alignment via 3x3 SVD of H(i, j) = sum_p p_vis[p]_i * p_inv[p]_j
    // (MinMassesSqInvJigsaw.cc:273-303).
    let mut h = [[0.0_f64; 3]; 3];
    for p in 0..n {
        let inv_a = [p_inv[p].px, p_inv[p].py, p_inv[p].pz];
        let vis_a = [p_vis[p].px, p_vis[p].py, p_vis[p].pz];
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += inv_a[j] * vis_a[i];
            }
        }
    }

    let (u, _s, v) = svd_3x3(h);
    // R = V * U^T, applied as R^T * p_inv = U * V^T * p_inv
    // (MinMassesSqInvJigsaw.cc:294-302).
    let mut r = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = v[i][0] * u[j][0] + v[i][1] * u[j][1] + v[i][2] * u[j][2];
        }
    }

    for pi in p_inv.iter_mut() {
        let vx = pi.px;
        let vy = pi.py;
        let vz = pi.pz;
        let rot = Vec3::new(
            r[0][0] * vx + r[1][0] * vy + r[2][0] * vz,
            r[0][1] * vx + r[1][1] * vy + r[2][1] * vz,
            r[0][2] * vx + r[1][2] * vy + r[2][2] * vz,
        );
        *pi = FourVector::from_vect_m(rot, pi.m());
    }
}

/// Pure-safe 3x3 Singular Value Decomposition `H = U * diag(S) * V^T` using
/// cyclic Jacobi eigendecomposition of `H^T H`.
pub(crate) fn svd_3x3(h: [[f64; 3]; 3]) -> ([[f64; 3]; 3], [f64; 3], [[f64; 3]; 3]) {
    // Form symmetric 3x3 matrix A = H^T * H.
    let mut a = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a[i][j] = h[0][i] * h[0][j] + h[1][i] * h[1][j] + h[2][i] * h[2][j];
        }
    }

    // Cyclic Jacobi diagonalization: A = V * diag(lambda) * V^T.
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _sweep in 0..32 {
        let mut max_off = 0.0_f64;
        for &(p, q) in &[(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() > max_off {
                max_off = apq.abs();
            }
            if apq.abs() <= 1e-18 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            let app = a[p][p];
            let aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            let r = 3 - p - q;
            let arp = a[r][p];
            let arq = a[r][q];
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];

            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
        if max_off <= 1e-15 {
            break;
        }
    }

    // Sort singular values descending.
    let mut order = [0usize, 1, 2];
    let lambdas = [a[0][0], a[1][1], a[2][2]];
    order.sort_by(|&i, &j| {
        lambdas[j]
            .partial_cmp(&lambdas[i])
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    let mut s = [0.0_f64; 3];
    let mut v_sorted = [[0.0_f64; 3]; 3];
    for col in 0..3 {
        let src = order[col];
        s[col] = clamp_nonneg(lambdas[src]).sqrt();
        for row in 0..3 {
            v_sorted[row][col] = v[row][src];
        }
    }

    // Compute columns of U = H * V * S^{-1}, completing orthonormal basis when rank < 3.
    let tol = (s[0] * 1e-12).max(1e-15);
    let mut u_cols = [Vec3::ZERO; 3];
    let mut rank = 0usize;
    for col in 0..3 {
        if s[col] > tol {
            let vc = Vec3::new(v_sorted[0][col], v_sorted[1][col], v_sorted[2][col]);
            let hv = Vec3::new(
                h[0][0] * vc.x + h[0][1] * vc.y + h[0][2] * vc.z,
                h[1][0] * vc.x + h[1][1] * vc.y + h[1][2] * vc.z,
                h[2][0] * vc.x + h[2][1] * vc.y + h[2][2] * vc.z,
            );
            u_cols[col] = hv.scale(1.0 / s[col]).unit();
            rank += 1;
        }
    }

    if rank == 0 {
        u_cols = [Vec3::X_AXIS, Vec3::Y_AXIS, Vec3::Z_AXIS];
    } else if rank == 1 {
        let u0 = u_cols[0];
        let trial = if u0.x.abs() < 0.9 {
            Vec3::X_AXIS
        } else {
            Vec3::Y_AXIS
        };
        let u1 = u0.cross(trial).unit();
        let u2 = u0.cross(u1).unit();
        u_cols[1] = u1;
        u_cols[2] = u2;
    } else if rank == 2 {
        // Choose sign of u2 so det(U * V^T) = +1 (proper rotation in degenerate plane).
        let u2_raw = u_cols[0].cross(u_cols[1]).unit();
        let det_v = det_3x3(v_sorted);
        let u_cand = [u_cols[0], u_cols[1], u2_raw];
        let u_mat = cols_to_mat(u_cand);
        let det_u = det_3x3(u_mat);
        u_cols[2] = if det_u * det_v < 0.0 { -u2_raw } else { u2_raw };
    }

    let u = cols_to_mat(u_cols);
    (u, s, v_sorted)
}

fn cols_to_mat(cols: [Vec3; 3]) -> [[f64; 3]; 3] {
    [
        [cols[0].x, cols[1].x, cols[2].x],
        [cols[0].y, cols[1].y, cols[2].y],
        [cols[0].z, cols[1].z, cols[2].z],
    ]
}

fn det_3x3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// `ContraBoostInvJigsaw::AnalyzeEvent` (`ContraBoostInvJigsaw.cc:85-154`).
fn exec_contra_boost_inv(
    j: &Jigsaw,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
) -> Result<(), RjrError> {
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let parent_p = store.four_vector(parent_sid);
    let mut pvis1 = store.sum_four_vectors(&j.dep_states[0]);
    let mut pvis2 = store.sum_four_vectors(&j.dep_states[1]);
    let mut inv = parent_p;

    let boost = (pvis1 + pvis2 + inv).boost_vector();
    if boost.mag() < 1.0 {
        pvis1.boost_in_place(-boost);
        pvis2.boost_in_place(-boost);
        inv.boost_in_place(-boost);
    }

    let e1 = pvis1.e;
    let e2 = pvis2.e;
    let m1 = clamp_nonneg(pvis1.m());
    let m2 = clamp_nonneg(pvis2.m());
    let p1 = pvis1.vect();
    let p2 = pvis2.vect();

    let minv1 = state_minimum_mass(j.child_states[0], frames, jigsaws, store);
    let minv2 = state_minimum_mass(j.child_states[1], frames, jigsaws, store);
    let minv = clamp_nonneg(minv1.max(minv2));
    let mvis = m1.min(m2);

    let mut c1 = 1.0;
    let mut c2 = 1.0;
    if minv < mvis {
        let mc2 = 2.0 * (e1 * e2 + p1.dot(p2));
        let k1 = (m1 + m2) * (m1 - m2) * (1.0 - minv / mvis) + mc2 - 2.0 * m1 * m2
            + (m1 + m2) * (m1 - m2).abs() * minv / mvis;
        let k2 = -(m1 + m2) * (m1 - m2) * (1.0 - minv / mvis) + mc2 - 2.0 * m1 * m2
            + (m1 + m2) * (m1 - m2).abs() * minv / mvis;
        let denom = k1 * k1 * m1 * m1 + k2 * k2 * m2 * m2 + k1 * k2 * mc2;
        if denom > 0.0 {
            let xbar = clamp_nonneg(
                (k1 + k2) * (k1 + k2) * (mc2 * mc2 - 4.0 * m1 * m1 * m2 * m2)
                    + 16.0 * minv * minv * denom,
            )
            .sqrt();
            let k_val = ((k1 * m1 * m1 - k2 * m2 * m2).abs() - 0.5 * (k2 - k1).abs() * mc2
                + 0.5 * xbar)
                / denom;
            c1 = 0.5 * (1.0 + k_val * k1);
            c2 = 0.5 * (1.0 + k_val * k2);
        }
    }

    let sum_e = e1 + e2;
    let sum_ce = c1 * e1 + c2 * e2;
    let n_scale = if sum_ce > 0.0 {
        (clamp_nonneg(sum_e * sum_e - (pvis1 + pvis2).m2() + inv.m2()).sqrt() + sum_e)
            / sum_ce
            / 2.0
    } else {
        0.0
    };

    c1 *= n_scale;
    c2 *= n_scale;

    let e_inv1 = (c1 - 1.0) * e1 + c2 * e2;
    let e_inv2 = c1 * e1 + (c2 - 1.0) * e2;
    let p_inv1 = p1.scale(c1 - 1.0) - p2.scale(c2);
    let p_inv2 = p2.scale(c2 - 1.0) - p1.scale(c1);

    let mut inv1 = FourVector::new(p_inv1.x, p_inv1.y, p_inv1.z, e_inv1);
    let mut inv2 = FourVector::new(p_inv2.x, p_inv2.y, p_inv2.z, e_inv2);

    if minv1 >= 0.0 && inv1.m() < minv1 {
        inv1 = FourVector::from_vect_m(p_inv1, minv1);
    }
    if minv2 >= 0.0 && inv2.m() < minv2 {
        inv2 = FourVector::from_vect_m(p_inv2, minv2);
    }

    if boost.mag() < 1.0 {
        inv1.boost_in_place(boost);
        inv2.boost_in_place(boost);
    }

    store.set_four_vector(j.child_states[0], inv1);
    store.set_four_vector(j.child_states[1], inv2);

    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch: InvisibleSplitBranch::ContraBoost,
                parent_p,
                minimum_mass: Some(jigsaw_minimum_mass(j.id, frames, jigsaws, store)),
                child_outputs: vec![
                    store.four_vector(j.child_states[0]),
                    store.four_vector(j.child_states[1]),
                ],
            });
        }
    }
    Ok(())
}

/// `CombinedCBInvJigsaw::AnalyzeEvent` (`CombinedCBInvJigsaw.cc:130-242`).
fn exec_combined_cb_inv(
    j: &Jigsaw,
    n_cb: usize,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
) -> Result<(), RjrError> {
    if n_cb < 1 {
        return Err(RjrError::InvalidConfiguration {
            message: format!("CombinedCBInvJigsaw '{}' requires n_cb >= 1", j.name),
        });
    }
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let parent_p = store.four_vector(parent_sid);
    let inv = parent_p;
    let mut vis = FourVector::ZERO;

    let mut pvis0 = Vec::with_capacity(n_cb);
    let mut pvis1 = Vec::with_capacity(n_cb);
    for i in 0..n_cb {
        let v0 = store.sum_four_vectors(&j.dep_states[2 * i]);
        let v1 = store.sum_four_vectors(&j.dep_states[2 * i + 1]);
        vis += v0 + v1;
        pvis0.push(v0);
        pvis1.push(v1);
    }

    let boost = (vis + inv).boost_vector();
    if boost.mag() < 1.0 {
        for i in 0..n_cb {
            pvis0[i].boost_in_place(-boost);
            pvis1[i].boost_in_place(-boost);
        }
    }

    let mut c0 = vec![1.0_f64; n_cb];
    let mut c1 = vec![1.0_f64; n_cb];
    let mut e0 = Vec::with_capacity(n_cb);
    let mut e1 = Vec::with_capacity(n_cb);
    let mut minv0 = Vec::with_capacity(n_cb);
    let mut minv1 = Vec::with_capacity(n_cb);

    for i in 0..n_cb {
        let ei0 = pvis0[i].e;
        let ei1 = pvis1[i].e;
        let m1 = clamp_nonneg(pvis0[i].m());
        let m2 = clamp_nonneg(pvis1[i].m());
        let mi0 = state_minimum_mass(j.child_states[2 * i], frames, jigsaws, store);
        let mi1 = state_minimum_mass(j.child_states[2 * i + 1], frames, jigsaws, store);
        let cb_min = cb_pair_minimum_mass(
            mi0,
            mi1,
            store.sum_four_vectors(&j.dep_states[2 * i]),
            store.sum_four_vectors(&j.dep_states[2 * i + 1]),
        );
        let cb_min2 = cb_min * cb_min;

        e0.push(ei0);
        e1.push(ei1);
        minv0.push(mi0);
        minv1.push(mi1);

        let minvmax = clamp_nonneg(mi0.max(mi1));
        let mvismin = m1.min(m2);
        if minvmax < mvismin {
            let mc2 = 2.0 * (ei0 * ei1 + pvis0[i].vect().dot(pvis1[i].vect()));
            let k1 = (m1 + m2) * (m1 - m2) * (1.0 - minvmax / mvismin) + mc2 - 2.0 * m1 * m2
                + (m1 + m2) * (m1 - m2).abs() * minvmax / mvismin;
            let k2 = -(m1 + m2) * (m1 - m2) * (1.0 - minvmax / mvismin) + mc2 - 2.0 * m1 * m2
                + (m1 + m2) * (m1 - m2).abs() * minvmax / mvismin;
            let denom = k1 * k1 * m1 * m1 + k2 * k2 * m2 * m2 + k1 * k2 * mc2;
            if denom > 0.0 {
                let xbar = clamp_nonneg(
                    (k1 + k2) * (k1 + k2) * (mc2 * mc2 - 4.0 * m1 * m1 * m2 * m2)
                        + 16.0 * minvmax * minvmax * denom,
                )
                .sqrt();
                let k_val = ((k1 * m1 * m1 - k2 * m2 * m2).abs() - 0.5 * (k2 - k1).abs() * mc2
                    + 0.5 * xbar)
                    / denom;
                c0[i] = 0.5 * (1.0 + k_val * k1);
                c1[i] = 0.5 * (1.0 + k_val * k2);
            }
        }

        let sum_e = ei0 + ei1;
        let sum_ce = c0[i] * ei0 + c1[i] * ei1;
        let n_i = if sum_ce > 0.0 {
            (clamp_nonneg(sum_e * sum_e + cb_min2 - (pvis0[i] + pvis1[i]).m2()).sqrt() + sum_e)
                / sum_ce
                / 2.0
        } else {
            0.0
        };
        c0[i] *= n_i;
        c1[i] *= n_i;
    }

    let mut sum_e = 0.0;
    let mut sum_ce = 0.0;
    for i in 0..n_cb {
        sum_e += e0[i] + e1[i];
        sum_ce += c0[i] * e0[i] + c1[i] * e1[i];
    }

    let n_tot = if sum_ce > 0.0 {
        (clamp_nonneg(sum_e * sum_e + inv.m2() - vis.m2()).sqrt() + sum_e) / sum_ce / 2.0
    } else {
        0.0
    };

    for i in 0..n_cb {
        c0[i] *= n_tot;
        c1[i] *= n_tot;

        let e_inv1 = (c0[i] - 1.0) * e0[i] + c1[i] * e1[i];
        let e_inv2 = (c1[i] - 1.0) * e1[i] + c0[i] * e0[i];
        let p_inv1 = pvis0[i].vect().scale(c0[i] - 1.0) - pvis1[i].vect().scale(c1[i]);
        let p_inv2 = pvis1[i].vect().scale(c1[i] - 1.0) - pvis0[i].vect().scale(c0[i]);

        let mut inv1 = FourVector::new(p_inv1.x, p_inv1.y, p_inv1.z, e_inv1);
        let mut inv2 = FourVector::new(p_inv2.x, p_inv2.y, p_inv2.z, e_inv2);

        if minv0[i] >= 0.0 && inv1.m() < minv0[i] {
            inv1 = FourVector::from_vect_m(p_inv1, minv0[i]);
        }
        if minv1[i] >= 0.0 && inv2.m() < minv1[i] {
            inv2 = FourVector::from_vect_m(p_inv2, minv1[i]);
        }

        if boost.mag() < 1.0 {
            inv1.boost_in_place(boost);
            inv2.boost_in_place(boost);
        }

        store.set_four_vector(j.child_states[2 * i], inv1);
        store.set_four_vector(j.child_states[2 * i + 1], inv2);
    }

    if record_this {
        if let Some(sink) = trace {
            sink.invisible_traces.push(InvisibleJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                branch: InvisibleSplitBranch::CombinedContraBoost,
                parent_p,
                minimum_mass: Some(jigsaw_minimum_mass(j.id, frames, jigsaws, store)),
                child_outputs: j
                    .child_states
                    .iter()
                    .map(|&s| store.four_vector(s))
                    .collect(),
            });
        }
    }
    Ok(())
}

/// Evaluates a combinatoric jigsaw's metric (`MinMassesSqCombJigsaw::EvaluateMetric`
/// or `MinMassesCombJigsaw::EvaluateMetric`).
fn evaluate_combinatoric_metric(j: &Jigsaw, store: &StateStore) -> f64 {
    match j.kind {
        JigsawKind::MinMassesSqComb {
            n_mass,
            transverse,
            transverse_axis,
            ..
        } => {
            // MinMassesSqCombJigsaw.cc:43-69
            let mut sum = 0.0;
            if !transverse {
                for i in 0..n_mass {
                    sum += store.sum_four_vectors(&j.dep_states[i]).m2();
                }
            } else {
                for i in 0..n_mass {
                    let mut cm = FourVector::ZERO;
                    for &sid in &j.dep_states[i] {
                        let v = store.four_vector(sid);
                        cm += v.transverse_projected(transverse_axis);
                    }
                    sum += cm.m2();
                }
            }
            sum
        }
        JigsawKind::MinMassesComb {
            transverse,
            transverse_axis,
        } => {
            // MinMassesCombJigsaw.cc:197-227
            let (p1, p2) = if !transverse {
                (
                    store.sum_four_vectors(&j.dep_states[0]),
                    store.sum_four_vectors(&j.dep_states[1]),
                )
            } else {
                let mut a = FourVector::ZERO;
                for &sid in &j.dep_states[0] {
                    a += store.four_vector(sid).transverse_projected(transverse_axis);
                }
                let mut b = FourVector::ZERO;
                for &sid in &j.dep_states[1] {
                    b += store.four_vector(sid).transverse_projected(transverse_axis);
                }
                (a, b)
            };
            let p = get_p((p1 + p2).m(), p1.m(), p2.m());
            if p <= 0.0 {
                -1.0
            } else {
                1.0 / p
            }
        }
        _ => 0.0,
    }
}

/// Executes a combinatoric jigsaw (`MinMassesSqCombJigsaw` or `MinMassesCombJigsaw`),
/// honoring any [`JigsawOverride`] and optionally recording traces.
#[allow(clippy::too_many_arguments)]
fn exec_combinatoric(
    j: &Jigsaw,
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    overrides: &[JigsawOverride],
    mut trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
    allow_n3: bool,
) -> Result<(), RjrError> {
    let parent_sid = j
        .parent_state
        .ok_or_else(|| RjrError::InvalidConfiguration {
            message: format!("jigsaw '{}' has no parent state", j.name),
        })?;
    let input_states = store.get(parent_sid).elements.clone();
    let n_input = input_states.len();
    let n_comb = j.n_children();

    if n_input < j.min_input_total {
        return Err(RjrError::InvalidInput {
            message: format!(
                "jigsaw '{}' requires at least {} input objects, got {n_input}",
                j.name, j.min_input_total
            ),
        });
    }
    if j.excl_input_total && n_input != j.min_input_total {
        return Err(RjrError::InvalidInput {
            message: format!(
                "jigsaw '{}' requires exactly {} input objects, got {n_input}",
                j.name, j.min_input_total
            ),
        });
    }

    let override_code = overrides
        .iter()
        .find(|ov| ov.jigsaw == j.id)
        .map(|ov| ov.code);

    // Check O(N^3) hemisphere eligibility for MinMassesCombJigsaw (MinMassesCombJigsaw.cc:83-96).
    let do_n3 = allow_n3
        && override_code.is_none()
        && n_input >= 2
        && frame_set_equal(&j.dep_frames[0], &j.child_frames[0])
        && frame_set_equal(&j.dep_frames[1], &j.child_frames[1])
        && j.min_for_child[0] <= 1
        && j.min_for_child[1] <= 1
        && !j.excl_for_child[0]
        && !j.excl_for_child[1]
        && j.charge_for_child.iter().all(Option::is_none)
        && j.charge_for_object.iter().all(Option::is_none);

    if do_n3 {
        return exec_min_masses_comb_n3(
            j,
            &input_states,
            frames,
            jigsaws,
            store,
            overrides,
            trace,
            record_this,
        );
    }

    // Compute total search space size with overflow and bound guard.
    let n_total_comb =
        checked_pow_usize(n_comb, n_input).ok_or_else(|| RjrError::InvalidInput {
            message: format!(
                "jigsaw '{}' combinatoric space {}^{} overflows usize",
                j.name, n_comb, n_input
            ),
        })?;

    let input_element_indices: Vec<usize> = input_states
        .iter()
        .enumerate()
        .map(|(i, &sid)| store.get(sid).source_index.unwrap_or(i))
        .collect();

    // Handle explicit override.
    if let Some(code) = override_code {
        if code >= n_total_comb {
            return Err(RjrError::InvalidOverride {
                message: format!(
                    "override code {code} for jigsaw '{}' exceeds max {}",
                    j.name,
                    n_total_comb.saturating_sub(1)
                ),
            });
        }
        let assignments = apply_code(j, &input_states, code, store);
        if !validate_child_constraints(j, store) {
            return Err(RjrError::InvalidOverride {
                message: format!(
                    "override code {code} for jigsaw '{}' violates multiplicity/charge constraints",
                    j.name
                ),
            });
        }
        for &nested in &j.execute_jigsaws {
            execute_jigsaw(
                nested,
                frames,
                jigsaws,
                store,
                overrides,
                trace.as_deref_mut(),
                record_this,
            )?;
        }
        if !validate_object_constraints(j, store) {
            return Err(RjrError::InvalidOverride {
                message: format!(
                    "override code {code} for jigsaw '{}' violates object charge constraints",
                    j.name
                ),
            });
        }
        let metric = evaluate_combinatoric_metric(j, store);
        if record_this {
            if let Some(sink) = trace {
                sink.combinatoric_traces.push(CombinatoricJigsawTrace {
                    jigsaw: j.id,
                    name: j.name.clone(),
                    input_element_indices,
                    n_partitions: n_comb,
                    candidates: vec![CombinatoricCandidateTrace {
                        code,
                        assignments: assignments.clone(),
                        metric,
                        is_winner: true,
                        delta_from_winner: 0.0,
                    }],
                    winner_code: code,
                    winner_assignments: assignments,
                    winner_metric: metric,
                    overridden: true,
                    used_n3_hemisphere: false,
                });
            }
        }
        return Ok(());
    }

    if n_total_comb > MAX_COMBINATORIC_TRIALS {
        return Err(RjrError::InvalidInput {
            message: format!(
                "jigsaw '{}' combinatoric space {}^{} = {n_total_comb} exceeds limit {MAX_COMBINATORIC_TRIALS}",
                j.name, n_comb, n_input
            ),
        });
    }

    // Standard base-k LSB-first enumeration with strict `<` tie-breaking
    // (CombinatoricJigsaw.cc:384-483).
    let mut best_code: Option<usize> = None;
    let mut best_metric = 0.0_f64;
    let record_nested_trials =
        record_this && trace.as_deref().is_some_and(|s| s.include_nested_trials);
    let mut recorded_candidates: Vec<(usize, Vec<usize>, f64)> = Vec::new();

    for c in 0..n_total_comb {
        let assignments = apply_code(j, &input_states, c, store);
        if !validate_child_constraints(j, store) {
            continue;
        }
        let mut nested_ok = true;
        for &nested in &j.execute_jigsaws {
            if execute_jigsaw(
                nested,
                frames,
                jigsaws,
                store,
                overrides,
                if record_nested_trials {
                    trace.as_deref_mut()
                } else {
                    None
                },
                record_nested_trials,
            )
            .is_err()
            {
                nested_ok = false;
                break;
            }
        }
        if !nested_ok {
            continue;
        }
        if !validate_object_constraints(j, store) {
            continue;
        }

        let metric = evaluate_combinatoric_metric(j, store);
        if record_this && trace.is_some() {
            recorded_candidates.push((c, assignments, metric));
        }

        // Exact C++ CombinatoricJigsaw.cc:450-458 strict `<` tie-breaking.
        if best_code.is_none() || metric < best_metric {
            best_metric = metric;
            best_code = Some(c);
        }
    }

    let winner_code = best_code.ok_or_else(|| RjrError::InvalidInput {
        message: format!(
            "jigsaw '{}' found no combinatoric assignment satisfying constraints",
            j.name
        ),
    })?;

    // Re-apply winning assignment and execute nested dependency jigsaws.
    let winner_assignments = apply_code(j, &input_states, winner_code, store);
    let record_winning_nested = record_this && !record_nested_trials;
    for &nested in &j.execute_jigsaws {
        execute_jigsaw(
            nested,
            frames,
            jigsaws,
            store,
            overrides,
            if record_winning_nested {
                trace.as_deref_mut()
            } else {
                None
            },
            record_winning_nested,
        )?;
    }

    if record_this {
        if let Some(sink) = trace {
            let candidates = recorded_candidates
                .into_iter()
                .map(|(code, assignments, metric)| CombinatoricCandidateTrace {
                    code,
                    assignments,
                    metric,
                    is_winner: code == winner_code,
                    delta_from_winner: metric - best_metric,
                })
                .collect();
            sink.combinatoric_traces.push(CombinatoricJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                input_element_indices,
                n_partitions: n_comb,
                candidates,
                winner_code,
                winner_assignments,
                winner_metric: best_metric,
                overridden: false,
                used_n3_hemisphere: false,
            });
        }
    }

    Ok(())
}

/// `O(N^3)` probe-pair hemisphere split for `MinMassesCombJigsaw`
/// (`MinMassesCombJigsaw.cc:106-195`).
#[allow(clippy::too_many_arguments)]
fn exec_min_masses_comb_n3(
    j: &Jigsaw,
    input_states: &[StateId],
    frames: &[FrameSpec],
    jigsaws: &[Jigsaw],
    store: &mut StateStore,
    overrides: &[JigsawOverride],
    mut trace: Option<&mut JigsawTraceSink>,
    record_this: bool,
) -> Result<(), RjrError> {
    let n_input = input_states.len();
    let mut inputs: Vec<FourVector> = Vec::with_capacity(n_input);
    for &sid in input_states {
        let mut v = store.four_vector(sid);
        if v.m() < 0.0 {
            v = FourVector::from_vect_m(v.vect(), 0.0);
        }
        inputs.push(v);
    }

    if j.is_transverse() {
        let axis = j.transverse_axis();
        for v in &mut inputs {
            *v = v.transverse_projected(axis);
        }
    }

    let mut tot = FourVector::ZERO;
    for &v in &inputs {
        tot += v;
    }
    let mut boost = tot.boost_vector();
    let bmag = boost.mag();
    if bmag >= 1.0 {
        boost = boost.scale((1.0 - 1.0e-8) / bmag);
    }
    for v in &mut inputs {
        v.boost_in_place(-boost);
    }

    let mut ip_max = [0usize; 2];
    let mut jp_max = [0usize; 2];
    let mut metric_max = -1.0_f64;

    for ip0 in 0..(n_input - 1) {
        for ip1 in (ip0 + 1)..n_input {
            let n_ref = inputs[ip0].vect().cross(inputs[ip1].vect());
            let mut n_hem = [0usize; 2];
            let mut hem = [FourVector::ZERO; 2];
            for (i, &inp) in inputs.iter().enumerate() {
                if i == ip0 || i == ip1 {
                    continue;
                }
                let ihem = usize::from(inp.vect().dot(n_ref) > 0.0);
                n_hem[ihem] += 1;
                hem[ihem] += inp;
            }
            for jp0 in 0..2 {
                for jp1 in 0..2 {
                    if jp0 == jp1 && n_hem[1 - jp0] == 0 {
                        continue;
                    }
                    let mut hem_probes = hem;
                    hem_probes[jp0] += inputs[ip0];
                    hem_probes[jp1] += inputs[ip1];
                    let metric = hem_probes[0].p() + hem_probes[1].p();
                    if metric > metric_max {
                        metric_max = metric;
                        ip_max = [ip0, ip1];
                        jp_max = [jp0, jp1];
                    }
                }
            }
        }
    }

    if metric_max < 0.0 {
        return Err(RjrError::InvalidInput {
            message: format!(
                "MinMassesCombJigsaw '{}' found no valid hemisphere split",
                j.name
            ),
        });
    }

    store.get_mut(j.child_states[0]).clear_elements();
    store.get_mut(j.child_states[1]).clear_elements();
    let mut assignments = vec![0usize; n_input];

    for k in 0..2 {
        store
            .get_mut(j.child_states[jp_max[k]])
            .add_element(input_states[ip_max[k]]);
        assignments[ip_max[k]] = jp_max[k];
    }
    let n_ref = inputs[ip_max[0]].vect().cross(inputs[ip_max[1]].vect());
    for (i, &inp) in inputs.iter().enumerate() {
        if i == ip_max[0] || i == ip_max[1] {
            continue;
        }
        let ihem = usize::from(inp.vect().dot(n_ref) > 0.0);
        store
            .get_mut(j.child_states[ihem])
            .add_element(input_states[i]);
        assignments[i] = ihem;
    }

    // Note: RestFrames MinMassesCombJigsaw.cc:185 compares child 1 to itself,
    // so no post-hoc hemisphere swap occurs in C++ RestFrames.

    for &nested in &j.execute_jigsaws {
        execute_jigsaw(
            nested,
            frames,
            jigsaws,
            store,
            overrides,
            trace.as_deref_mut(),
            record_this,
        )?;
    }

    if record_this {
        if let Some(sink) = trace {
            let mut winner_code = 0usize;
            for (i, &a) in assignments.iter().enumerate() {
                if i < usize::BITS as usize {
                    winner_code |= a << i;
                }
            }
            let input_element_indices = input_states
                .iter()
                .enumerate()
                .map(|(i, &sid)| store.get(sid).source_index.unwrap_or(i))
                .collect();
            sink.combinatoric_traces.push(CombinatoricJigsawTrace {
                jigsaw: j.id,
                name: j.name.clone(),
                input_element_indices,
                n_partitions: 2,
                candidates: vec![CombinatoricCandidateTrace {
                    code: winner_code,
                    assignments: assignments.clone(),
                    metric: metric_max,
                    is_winner: true,
                    delta_from_winner: 0.0,
                }],
                winner_code,
                winner_assignments: assignments,
                winner_metric: metric_max,
                overridden: false,
                used_n3_hemisphere: true,
            });
        }
    }

    Ok(())
}

fn apply_code(
    j: &Jigsaw,
    input_states: &[StateId],
    code: usize,
    store: &mut StateStore,
) -> Vec<usize> {
    let n_comb = j.n_children();
    for &csid in &j.child_states {
        store.get_mut(csid).clear_elements();
    }
    let mut key = code;
    let mut assignments = Vec::with_capacity(input_states.len());
    for &elem in input_states {
        let ihem = key % n_comb;
        key /= n_comb;
        store.get_mut(j.child_states[ihem]).add_element(elem);
        assignments.push(ihem);
    }
    assignments
}

fn validate_child_constraints(j: &Jigsaw, store: &StateStore) -> bool {
    for i in 0..j.n_children() {
        let n_el = store.get(j.child_states[i]).elements.len();
        if j.excl_for_child[i] {
            if n_el != j.min_for_child[i] {
                return false;
            }
        } else if n_el < j.min_for_child[i] {
            return false;
        }
        if let Some(req_q) = j.charge_for_child[i] {
            if store.charge(j.child_states[i]) != req_q {
                return false;
            }
        }
    }
    true
}

fn validate_object_constraints(j: &Jigsaw, store: &StateStore) -> bool {
    for (i, req_opt) in j.charge_for_object.iter().enumerate() {
        if let Some(req_q) = *req_opt {
            if store.sum_charges(&j.dep_states[i]) != req_q {
                return false;
            }
        }
    }
    true
}

fn checked_pow_usize(base: usize, exp: usize) -> Option<usize> {
    let mut acc = 1usize;
    for _ in 0..exp {
        acc = acc.checked_mul(base)?;
    }
    Some(acc)
}
