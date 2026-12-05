//! Reconstruction states (`Visible`, `Invisible`, `Combinatoric`) and their
//! exact `RestFrames` four-vector clamping and boost transport semantics.

use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::frame::FrameId;
use crate::engine::jigsaw::JigsawId;
use crate::lorentz::{FourVector, Vec3};

/// Opaque identifier for a [`State`] inside an engine state store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct StateId(pub usize);

impl fmt::Display for StateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "State({})", self.0)
    }
}

/// Kind of a `RestFrames` reconstruction state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum StateKind {
    /// Visible reconstructed object or ungrouped visible frame state.
    Visible,
    /// Invisible missing-momentum state resolved by invisible jigsaws.
    Invisible,
    /// Combinatoric collection of visible element states resolved by combinatoric jigsaws.
    Combinatoric,
}

/// A reconstruction state holding frame ownership, jigsaw links, momentum, and
/// (for combinatoric states) an ordered list of element state IDs.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct State {
    /// Unique identifier within the owning [`StateStore`].
    pub id: StateId,
    /// Human-readable state name.
    pub name: String,
    /// State classification (`Visible`, `Invisible`, or `Combinatoric`).
    pub kind: StateKind,
    /// Frames represented by this state (ordered, deduplicated as in `RFList`).
    pub frames: Vec<FrameId>,
    /// Upstream jigsaw that produces this state, if any.
    pub parent_jigsaw: Option<JigsawId>,
    /// Downstream jigsaw that consumes this state, if any.
    pub child_jigsaw: Option<JigsawId>,
    /// Internal four-vector (`State::m_P`).
    ///
    /// For [`StateKind::Combinatoric`], reads sum `elements` in stored order
    /// rather than reading `p` directly (`CombinatoricState.cc:122-124`).
    pub p: FourVector,
    /// Electric charge (default `0`).
    pub charge: i32,
    /// Ordered element [`StateId`]s for [`StateKind::Combinatoric`] states.
    pub elements: Vec<StateId>,
    /// Original input object index within the owning combinatoric group, if this
    /// is an element state.
    pub source_index: Option<usize>,
}

impl State {
    /// Creates a new state with zero four-momentum and no links.
    pub fn new(id: StateId, name: impl Into<String>, kind: StateKind) -> Self {
        Self {
            id,
            name: name.into(),
            kind,
            frames: Vec::new(),
            parent_jigsaw: None,
            child_jigsaw: None,
            p: FourVector::ZERO,
            charge: 0,
            elements: Vec::new(),
            source_index: None,
        }
    }

    /// Sets this state's four-vector using exact `RestFrames::State::SetFourVector`
    /// clamping (`FourVector::state_clamped`: `SetVectM(V.Vect(), max(0, V.M()))`).
    #[inline]
    pub fn set_four_vector(&mut self, v: FourVector) {
        self.p = v.state_clamped();
    }

    /// Appends a frame if not already present (preserving insertion order).
    pub fn add_frame(&mut self, frame: FrameId) {
        if !self.frames.contains(&frame) {
            self.frames.push(frame);
        }
    }

    /// Appends all frames in slice order without duplicates.
    pub fn add_frames(&mut self, frames: &[FrameId]) {
        for &f in frames {
            self.add_frame(f);
        }
    }

    /// Returns `true` iff this state represents solely `frame`.
    #[inline]
    pub fn is_single_frame(&self, frame: FrameId) -> bool {
        self.frames.len() == 1 && self.frames[0] == frame
    }

    /// Clears all elements from a combinatoric state.
    #[inline]
    pub fn clear_elements(&mut self) {
        self.elements.clear();
    }

    /// Appends an element state ID if not already present.
    #[inline]
    pub fn add_element(&mut self, elem: StateId) {
        if !self.elements.contains(&elem) {
            self.elements.push(elem);
        }
    }

    /// Appends element state IDs in order without duplicates.
    pub fn add_elements(&mut self, elems: &[StateId]) {
        for &e in elems {
            self.add_element(e);
        }
    }
}

/// Arena storing all [`State`] instances for a tree template or per-event solve.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct StateStore {
    states: Vec<State>,
}

impl StateStore {
    /// Creates an empty state store.
    pub fn new() -> Self {
        Self { states: Vec::new() }
    }

    /// Allocates a new state and returns its [`StateId`].
    pub fn allocate(&mut self, name: impl Into<String>, kind: StateKind) -> StateId {
        let id = StateId(self.states.len());
        self.states.push(State::new(id, name, kind));
        id
    }

    /// Returns the number of allocated states.
    #[inline]
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// Returns `true` if no states have been allocated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Returns a reference to the state with `id`.
    #[inline]
    pub fn get(&self, id: StateId) -> &State {
        &self.states[id.0]
    }

    /// Returns a mutable reference to the state with `id`.
    #[inline]
    pub fn get_mut(&mut self, id: StateId) -> &mut State {
        &mut self.states[id.0]
    }

    /// Returns a slice of all states.
    #[inline]
    pub fn as_slice(&self) -> &[State] {
        &self.states
    }

    /// Reads a state's four-vector matching `RestFrames` exact semantics:
    /// - For `Visible` and `Invisible` states, returns `state.p`.
    /// - For `Combinatoric` states, sums element states in stored order starting
    ///   from [`FourVector::ZERO`] (`CombinatoricState.cc:122-124`).
    #[inline]
    pub fn four_vector(&self, id: StateId) -> FourVector {
        let s = &self.states[id.0];
        if s.kind == StateKind::Combinatoric {
            let mut sum = FourVector::ZERO;
            for &elem in &s.elements {
                sum += self.four_vector(elem);
            }
            sum
        } else {
            s.p
        }
    }

    /// Sums the four-vectors of `ids` sequentially starting from [`FourVector::ZERO`],
    /// matching `RFList<State>::GetFourVector()` (`RFList.cc:245-251`).
    #[inline]
    pub fn sum_four_vectors(&self, ids: &[StateId]) -> FourVector {
        let mut sum = FourVector::ZERO;
        for &id in ids {
            sum += self.four_vector(id);
        }
        sum
    }

    /// Reads a state's charge matching `RestFrames`: sums element charges for
    /// combinatoric states, otherwise returns `state.charge`.
    #[inline]
    pub fn charge(&self, id: StateId) -> i32 {
        let s = &self.states[id.0];
        if s.kind == StateKind::Combinatoric {
            let mut sum = 0;
            for &elem in &s.elements {
                sum += self.charge(elem);
            }
            sum
        } else {
            s.charge
        }
    }

    /// Sums charges across a list of states matching `RFList<State>::GetCharge()`.
    #[inline]
    pub fn sum_charges(&self, ids: &[StateId]) -> i32 {
        let mut sum = 0;
        for &id in ids {
            sum += self.charge(id);
        }
        sum
    }

    /// Sets a state's four-vector through exact `State::SetFourVector` clamping.
    #[inline]
    pub fn set_four_vector(&mut self, id: StateId, v: FourVector) {
        self.states[id.0].set_four_vector(v);
    }

    /// Boosts a single state by velocity `beta` matching `State::Boost` and
    /// `CombinatoricState::Boost` (`State.cc:152-159`, `CombinatoricState.cc:117-120`):
    /// - No-op if `beta.mag() >= 1.0`.
    /// - For `Combinatoric`, boosts every element state in stored order first,
    ///   then boosts self's internal vector.
    /// - Every boosted state applies a raw `FourVector::boost` followed by
    ///   `FourVector::state_clamped` (`State::SetFourVector`).
    pub fn boost(&mut self, id: StateId, beta: Vec3) {
        if beta.mag() >= 1.0 {
            return;
        }
        if self.states[id.0].kind == StateKind::Combinatoric {
            let elems = self.states[id.0].elements.clone();
            for elem in elems {
                self.boost(elem, beta);
            }
        }
        let boosted = self.states[id.0].p.boost(beta);
        self.states[id.0].set_four_vector(boosted);
    }

    /// Boosts every state in `ids` sequentially by `beta`, matching
    /// `RFList<State>::Boost(B)` (`RFList.cc:263-271`).
    pub fn boost_list(&mut self, ids: &[StateId], beta: Vec3) {
        if beta.mag() >= 1.0 {
            return;
        }
        for &id in ids {
            self.boost(id, beta);
        }
    }
}
