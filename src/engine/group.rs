//! Combinatoric and invisible frame groups, unknown-state resolution, and exact
//! `RestFrames` dependency-state collapse (`Group.cc:202-351`).

use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::frame::FrameId;
use crate::engine::jigsaw::{Jigsaw, JigsawId};
use crate::engine::state::{StateId, StateKind, StateStore};
use crate::error::RjrError;

/// Opaque identifier for a [`Group`] inside a [`LabTree`](crate::engine::frame::LabTree).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GroupId(pub usize);

impl fmt::Display for GroupId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Group({})", self.0)
    }
}

/// Classification of a frame group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum GroupKind {
    /// Visible objects distributed among visible frames via combinatoric jigsaws.
    Combinatoric,
    /// Missing momentum distributed among invisible frames via invisible jigsaws.
    Invisible,
}

/// Per-frame multiplicity constraint inside a [`CombinatoricGroup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ElementConstraint {
    /// Minimum (or exact, if `exclusive`) number of elements required in this frame.
    pub min_elements: usize,
    /// If `true`, the frame must receive **exactly** `min_elements` objects;
    /// if `false`, the frame must receive **at least** `min_elements` objects.
    pub exclusive: bool,
}

impl Default for ElementConstraint {
    fn default() -> Self {
        // Matches CombinatoricGroup::AddFrame (CombinatoricGroup.cc:75-76):
        // before SetNElementsForFrame is called, defaults to N = 0, exclusive = true.
        Self {
            min_elements: 0,
            exclusive: true,
        }
    }
}

/// Combinatoric collection of visible objects assigned to visible frames by
/// combinatoric jigsaws (`RestFrames::CombinatoricGroup`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct CombinatoricGroup {
    /// Unique identifier within the tree.
    pub id: GroupId,
    /// Group name.
    pub name: String,
    /// Display title.
    pub title: String,
    /// Visible frames owned by this group (in insertion order).
    pub frames: Vec<FrameId>,
    /// Multiplicity constraints parallel to [`Self::frames`].
    pub constraints: Vec<ElementConstraint>,
    /// Jigsaws registered on this group prior to resolution.
    pub(crate) jigsaws_to_use: Vec<JigsawId>,
    /// Jigsaws selected during unknown resolution, in resolution order.
    pub jigsaws: Vec<JigsawId>,
    /// Root combinatoric state spanning all frames of this group.
    pub(crate) parent_state: Option<StateId>,
    /// All states owned by this group (parent state followed by jigsaw child states).
    pub(crate) states: Vec<StateId>,
}

impl CombinatoricGroup {
    /// Creates a new empty combinatoric group.
    pub fn new(id: GroupId, name: impl Into<String>) -> Self {
        let name = name.into();
        let title = name.clone();
        Self {
            id,
            name,
            title,
            frames: Vec::new(),
            constraints: Vec::new(),
            jigsaws_to_use: Vec::new(),
            jigsaws: Vec::new(),
            parent_state: None,
            states: Vec::new(),
        }
    }

    /// Adds a visible frame to the group if not already present.
    pub fn add_frame(&mut self, frame: FrameId) {
        if !self.frames.contains(&frame) {
            self.frames.push(frame);
            self.constraints.push(ElementConstraint::default());
        }
    }

    /// Sets the element multiplicity constraint for `frame`
    /// (`CombinatoricGroup::SetNElementsForFrame`).
    pub fn set_min_elements(
        &mut self,
        frame: FrameId,
        min_elements: usize,
        exclusive: bool,
    ) -> Result<(), RjrError> {
        let idx = self
            .frames
            .iter()
            .position(|&f| f == frame)
            .ok_or_else(|| RjrError::InvalidConfiguration {
                message: format!(
                    "frame {frame} is not a member of combinatoric group '{}'",
                    self.name
                ),
            })?;
        self.constraints[idx] = ElementConstraint {
            min_elements,
            exclusive,
        };
        Ok(())
    }

    /// Returns the element constraint for `frame`, if `frame` belongs to this group.
    pub fn constraint_for(&self, frame: FrameId) -> Option<ElementConstraint> {
        self.frames
            .iter()
            .position(|&f| f == frame)
            .map(|idx| self.constraints[idx])
    }

    /// Returns `true` if `frame` belongs to this group.
    #[inline]
    pub fn contains_frame(&self, frame: FrameId) -> bool {
        self.frames.contains(&frame)
    }

    /// Registers a combinatoric jigsaw on this group.
    pub fn add_jigsaw(&mut self, jigsaw: JigsawId) {
        if !self.jigsaws_to_use.contains(&jigsaw) {
            self.jigsaws_to_use.push(jigsaw);
        }
    }
}

/// Group of invisible frames sharing a missing-momentum vector resolved by
/// invisible jigsaws (`RestFrames::InvisibleGroup`).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct InvisibleGroup {
    /// Unique identifier within the tree.
    pub id: GroupId,
    /// Group name.
    pub name: String,
    /// Display title.
    pub title: String,
    /// Invisible frames owned by this group (in insertion order).
    pub frames: Vec<FrameId>,
    /// Jigsaws registered on this group prior to resolution.
    pub(crate) jigsaws_to_use: Vec<JigsawId>,
    /// Jigsaws selected during unknown resolution, in resolution order.
    pub jigsaws: Vec<JigsawId>,
    /// Root invisible state spanning all frames of this group.
    pub(crate) parent_state: Option<StateId>,
    /// All states owned by this group (parent state followed by jigsaw child states).
    pub(crate) states: Vec<StateId>,
}

impl InvisibleGroup {
    /// Creates a new empty invisible group.
    pub fn new(id: GroupId, name: impl Into<String>) -> Self {
        let name = name.into();
        let title = name.clone();
        Self {
            id,
            name,
            title,
            frames: Vec::new(),
            jigsaws_to_use: Vec::new(),
            jigsaws: Vec::new(),
            parent_state: None,
            states: Vec::new(),
        }
    }

    /// Adds an invisible frame to the group if not already present.
    pub fn add_frame(&mut self, frame: FrameId) {
        if !self.frames.contains(&frame) {
            self.frames.push(frame);
        }
    }

    /// Returns `true` if `frame` belongs to this group.
    #[inline]
    pub fn contains_frame(&self, frame: FrameId) -> bool {
        self.frames.contains(&frame)
    }

    /// Registers an invisible jigsaw on this group.
    pub fn add_jigsaw(&mut self, jigsaw: JigsawId) {
        if !self.jigsaws_to_use.contains(&jigsaw) {
            self.jigsaws_to_use.push(jigsaw);
        }
    }
}

/// A frame group in a [`LabTree`](crate::engine::frame::LabTree).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Group {
    /// Combinatoric visible-object group.
    Combinatoric(CombinatoricGroup),
    /// Invisible missing-momentum group.
    Invisible(InvisibleGroup),
}

impl Group {
    /// Returns the group identifier.
    #[inline]
    pub fn id(&self) -> GroupId {
        match self {
            Self::Combinatoric(g) => g.id,
            Self::Invisible(g) => g.id,
        }
    }

    /// Returns the group name.
    #[inline]
    pub fn name(&self) -> &str {
        match self {
            Self::Combinatoric(g) => &g.name,
            Self::Invisible(g) => &g.name,
        }
    }

    /// Returns the group display title.
    #[inline]
    pub fn title(&self) -> &str {
        match self {
            Self::Combinatoric(g) => &g.title,
            Self::Invisible(g) => &g.title,
        }
    }

    /// Returns multiplicity constraints (non-empty for combinatoric groups, empty for invisible groups).
    #[inline]
    pub fn constraints(&self) -> &[ElementConstraint] {
        match self {
            Self::Combinatoric(g) => &g.constraints,
            Self::Invisible(_) => &[],
        }
    }

    /// Returns any unresolved jigsaws remaining in `jigsaws_to_use`.
    #[inline]
    pub(crate) fn unresolved_jigsaws(&self) -> &[JigsawId] {
        match self {
            Self::Combinatoric(g) => &g.jigsaws_to_use,
            Self::Invisible(g) => &g.jigsaws_to_use,
        }
    }

    /// Returns the group kind.
    #[inline]
    pub fn kind(&self) -> GroupKind {
        match self {
            Self::Combinatoric(_) => GroupKind::Combinatoric,
            Self::Invisible(_) => GroupKind::Invisible,
        }
    }

    /// Returns the frames owned by this group.
    #[inline]
    pub fn frames(&self) -> &[FrameId] {
        match self {
            Self::Combinatoric(g) => &g.frames,
            Self::Invisible(g) => &g.frames,
        }
    }

    /// Returns `true` if `frame` belongs to this group.
    #[inline]
    pub fn contains_frame(&self, frame: FrameId) -> bool {
        self.frames().contains(&frame)
    }

    /// Returns the resolved jigsaws belonging to this group.
    #[inline]
    pub fn jigsaws(&self) -> &[JigsawId] {
        match self {
            Self::Combinatoric(g) => &g.jigsaws,
            Self::Invisible(g) => &g.jigsaws,
        }
    }

    /// Returns the parent state of this group, if initialized.
    #[inline]
    pub fn parent_state(&self) -> Option<StateId> {
        match self {
            Self::Combinatoric(g) => g.parent_state,
            Self::Invisible(g) => g.parent_state,
        }
    }

    /// Returns all states owned by this group in resolution order.
    #[inline]
    pub fn states(&self) -> &[StateId] {
        match self {
            Self::Combinatoric(g) => &g.states,
            Self::Invisible(g) => &g.states,
        }
    }

    /// Returns a reference to the inner [`CombinatoricGroup`], if applicable.
    #[inline]
    pub fn as_combinatoric(&self) -> Option<&CombinatoricGroup> {
        match self {
            Self::Combinatoric(g) => Some(g),
            Self::Invisible(_) => None,
        }
    }

    /// Returns a mutable reference to the inner [`CombinatoricGroup`], if applicable.
    #[inline]
    pub fn as_combinatoric_mut(&mut self) -> Option<&mut CombinatoricGroup> {
        match self {
            Self::Combinatoric(g) => Some(g),
            Self::Invisible(_) => None,
        }
    }

    /// Returns a reference to the inner [`InvisibleGroup`], if applicable.
    #[inline]
    pub fn as_invisible(&self) -> Option<&InvisibleGroup> {
        match self {
            Self::Invisible(g) => Some(g),
            Self::Combinatoric(_) => None,
        }
    }

    /// Returns the most-refined single-frame child state for `frame`
    /// (`Group::GetChildState(const RestFrame&)`, `Group.cc:301-309`), scanning
    /// `self.states()` from back to front.
    pub(crate) fn get_child_state_for_frame(
        &self,
        frame: FrameId,
        store: &StateStore,
    ) -> Option<StateId> {
        self.states()
            .iter()
            .rev()
            .find(|&&sid| store.get(sid).is_single_frame(frame))
            .copied()
    }

    /// Exact `RestFrames::Group::GetChildStates(const RestFrameList&)`
    /// (`Group.cc:311-351`): selects states covering `target_frames`, giving
    /// preference to broader frame coverage (fewer dependencies) while allowing
    /// later equivalent state versions (e.g. post-rapidity invisible state) to
    /// replace earlier ones.
    pub(crate) fn get_child_states(
        &self,
        target_frames: &[FrameId],
        store: &StateStore,
    ) -> Result<Vec<StateId>, RjrError> {
        let mut selected: Vec<StateId> = Vec::new();

        for &sid in self.states() {
            let iframes = &store.get(sid).frames;
            if frame_set_contains(target_frames, iframes) {
                let mut is_new = true;
                for j in 0..selected.len() {
                    let jframes = &store.get(selected[j]).frames;
                    // If a new copy of an existing frame list (or superset) appears,
                    // discard the old state and insert the new one at the end.
                    if frame_set_contains(iframes, jframes) {
                        selected.remove(j);
                        break;
                    }
                    // If an existing selected state already covers a superset of
                    // iframes, discard the narrower state.
                    if frame_set_contains(jframes, iframes) {
                        is_new = false;
                        break;
                    }
                }
                if is_new && !selected.contains(&sid) {
                    selected.push(sid);
                }
            }
        }

        let mut matched_frames: Vec<FrameId> = Vec::new();
        for &sid in &selected {
            for &f in &store.get(sid).frames {
                if !matched_frames.contains(&f) {
                    matched_frames.push(f);
                }
            }
        }

        if !frame_set_equal(target_frames, &matched_frames) {
            return Err(RjrError::InvalidConfiguration {
                message: format!(
                    "group '{}' cannot resolve dependency state cover for frames {:?}",
                    self.name(),
                    target_frames
                ),
            });
        }

        Ok(selected)
    }

    /// Resolves all unknown degrees of freedom in this group by chaining its
    /// registered jigsaws from the root group state down to single-frame states
    /// (`Group::InitializeAnalysis` + `Group::ResolveUnknowns`, `Group.cc:180-288`).
    pub(crate) fn resolve_unknowns(
        &mut self,
        jigsaws: &mut [Jigsaw],
        store: &mut StateStore,
    ) -> Result<(), RjrError> {
        let (state_kind, parent_name, group_frames, mut to_use) = match self {
            Self::Combinatoric(g) => {
                let mut to_use = g.jigsaws_to_use.clone();
                for &jid in &g.jigsaws {
                    if !to_use.contains(&jid) {
                        to_use.push(jid);
                    }
                }
                g.jigsaws.clear();
                g.states.clear();
                (
                    StateKind::Combinatoric,
                    format!("{}_parent", g.name),
                    g.frames.clone(),
                    to_use,
                )
            }
            Self::Invisible(g) => {
                let mut to_use = g.jigsaws_to_use.clone();
                for &jid in &g.jigsaws {
                    if !to_use.contains(&jid) {
                        to_use.push(jid);
                    }
                }
                g.jigsaws.clear();
                g.states.clear();
                (
                    StateKind::Invisible,
                    format!("{}_parent", g.name),
                    g.frames.clone(),
                    to_use,
                )
            }
        };

        if group_frames.is_empty() {
            return Err(RjrError::InvalidConfiguration {
                message: format!("group '{}' has no assigned frames", self.name()),
            });
        }

        // Initialize parent state covering all frames of the group.
        let parent_sid = store.allocate(parent_name, state_kind);
        store.get_mut(parent_sid).add_frames(&group_frames);

        // Single-child jigsaws (e.g. SetMassInv, SetRapidityInv) automatically
        // apply to all frames of the group (Group.cc:208-213).
        for &jid in &to_use {
            let j = &mut jigsaws[jid.0];
            if j.n_children() == 1 {
                j.remove_frames(&group_frames);
                for &f in &group_frames {
                    j.add_child_frame(f, 0);
                }
            }
        }

        let mut all_states = vec![parent_sid];
        let mut to_resolve = vec![parent_sid];
        let mut used_jigsaws: Vec<JigsawId> = Vec::new();

        while !to_resolve.is_empty() {
            let sid = to_resolve[0];
            let s_frames = store.get(sid).frames.clone();

            // Find best jigsaw in `to_use` that can resolve `s_frames`
            // (Group.cc:237-255): fewest children, breaking ties by fewest dep slots.
            let mut chosen_pos: Option<usize> = None;
            for (pos, &jid) in to_use.iter().enumerate() {
                let cand = &jigsaws[jid.0];
                if !cand.can_resolve(&s_frames) {
                    continue;
                }
                match chosen_pos {
                    None => chosen_pos = Some(pos),
                    Some(prev_pos) => {
                        let prev = &jigsaws[to_use[prev_pos].0];
                        if cand.n_children() <= prev.n_children()
                            && (cand.n_children() < prev.n_children()
                                || cand.n_dep_slots() < prev.n_dep_slots())
                        {
                            chosen_pos = Some(pos);
                        }
                    }
                }
            }

            if let Some(pos) = chosen_pos {
                let jid = to_use.remove(pos);
                let n_children = jigsaws[jid.0].n_children();
                let j_name = jigsaws[jid.0].name.clone();

                // Link parent state <-> jigsaw.
                jigsaws[jid.0].parent_state = Some(sid);
                store.get_mut(sid).child_jigsaw = Some(jid);

                // Allocate or reset child states for this jigsaw.
                let mut child_sids = Vec::with_capacity(n_children);
                let child_frames_list = jigsaws[jid.0].child_frames.clone();
                for (c, c_frames) in child_frames_list.into_iter().take(n_children).enumerate() {
                    let c_sid = store.allocate(format!("{j_name}_{c}"), state_kind);
                    let c_state = store.get_mut(c_sid);
                    c_state.parent_jigsaw = Some(jid);
                    c_state.add_frames(&c_frames);
                    child_sids.push(c_sid);
                }
                jigsaws[jid.0].child_states = child_sids.clone();

                // Update state lists (Group.cc:282-285).
                for &c_sid in &child_sids {
                    if !all_states.contains(&c_sid) {
                        all_states.push(c_sid);
                    }
                }
                to_resolve.remove(0);
                for &c_sid in &child_sids {
                    if !to_resolve.contains(&c_sid) {
                        to_resolve.push(c_sid);
                    }
                }
                used_jigsaws.push(jid);
            } else {
                if s_frames.len() != 1 {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "group '{}' cannot find jigsaw to resolve state covering frames {:?}",
                            self.name(),
                            s_frames
                        ),
                    });
                }
                to_resolve.remove(0);
            }
        }

        match self {
            Self::Combinatoric(g) => {
                g.parent_state = Some(parent_sid);
                g.states = all_states;
                g.jigsaws = used_jigsaws;
                g.jigsaws_to_use = to_use;
            }
            Self::Invisible(g) => {
                g.parent_state = Some(parent_sid);
                g.states = all_states;
                g.jigsaws = used_jigsaws;
                g.jigsaws_to_use = to_use;
            }
        }

        Ok(())
    }
}

/// Set inclusion `superset ⊇ subset` matching `RFList::Contains(const RFList&)`.
#[inline]
pub(crate) fn frame_set_contains(superset: &[FrameId], subset: &[FrameId]) -> bool {
    subset.iter().all(|f| superset.contains(f))
}

/// Set equality `a == b` matching `RFList::IsSame(const RFList&)`.
#[inline]
pub(crate) fn frame_set_equal(a: &[FrameId], b: &[FrameId]) -> bool {
    frame_set_contains(a, b) && frame_set_contains(b, a)
}
