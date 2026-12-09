//! Reconstruction states (`Visible`, `Invisible`, `Combinatoric`), rational
//! electric [`Charge`] (`RestFrames::RFCharge`), and exact `RestFrames`
//! four-vector clamping and boost transport semantics.

use core::cmp::Ordering;
use core::fmt;
use core::ops::{Add, AddAssign, Neg, Sub, SubAssign};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::frame::FrameId;
use crate::engine::group::GroupId;
use crate::engine::jigsaw::JigsawId;
use crate::error::RjrError;
use crate::kernels::is_valid_boost;
use crate::lorentz::{FourVector, Vec3};

/// Exact reduced rational electric charge matching `RestFrames::RFCharge`
/// (supporting fractional quark charges such as `+2/3` and `-1/3` as well as
/// integer lepton/hadron charges).
///
/// Always stored in canonical reduced form with `den >= 1`, `gcd(|num|, den) == 1`,
/// and zero represented as `0 / 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(into = "ChargeRaw", try_from = "ChargeRaw")
)]
pub struct Charge {
    num: i32,
    den: u32,
}

#[cfg(feature = "serde")]
#[derive(Serialize, Deserialize)]
struct ChargeRaw {
    num: i32,
    den: u32,
}

#[cfg(feature = "serde")]
impl From<Charge> for ChargeRaw {
    fn from(c: Charge) -> Self {
        Self {
            num: c.num,
            den: c.den,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<ChargeRaw> for Charge {
    type Error = RjrError;

    fn try_from(raw: ChargeRaw) -> Result<Self, Self::Error> {
        Self::try_new(raw.num, raw.den)
    }
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

impl Charge {
    /// Zero electric charge (`0`).
    pub const ZERO: Self = Self { num: 0, den: 1 };

    /// Constructs a reduced rational charge `num / den`.
    ///
    /// If `den == 0`, returns [`Self::ZERO`] (use [`Self::try_new`] to reject zero
    /// denominators as an error).
    #[inline]
    pub const fn new(num: i32, den: u32) -> Self {
        if den == 0 || num == 0 {
            return Self::ZERO;
        }
        let abs_num = num.unsigned_abs() as u64;
        let den_u64 = den as u64;
        let g = gcd_u64(abs_num, den_u64);
        let red_num = (abs_num / g) as i64;
        let signed_num = if num < 0 { -red_num } else { red_num };
        Self {
            num: signed_num as i32,
            den: (den_u64 / g) as u32,
        }
    }

    /// Fallible constructor returning [`RjrError::InvalidInput`] if `den == 0`.
    pub fn try_new(num: i32, den: u32) -> Result<Self, RjrError> {
        if den == 0 {
            return Err(RjrError::InvalidInput {
                message: "electric charge denominator must be non-zero".to_owned(),
            });
        }
        Ok(Self::new(num, den))
    }

    /// Constructs an integer electric charge `value / 1`.
    #[inline]
    pub const fn from_int(value: i32) -> Self {
        Self { num: value, den: 1 }
    }

    /// Returns the reduced signed numerator.
    #[inline]
    pub const fn numerator(self) -> i32 {
        self.num
    }

    /// Returns the reduced positive denominator (`>= 1`).
    #[inline]
    pub const fn denominator(self) -> u32 {
        self.den
    }

    /// Converts this charge to a floating-point value `num / den`.
    #[inline]
    pub fn as_f64(self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    fn from_i64_u64(num: i64, den: u64) -> Self {
        if den == 0 || num == 0 {
            return Self::ZERO;
        }
        let abs_num = num.unsigned_abs();
        let g = gcd_u64(abs_num, den);
        let red_num = abs_num / g;
        let red_den = den / g;
        let clamped_den = if red_den > u64::from(u32::MAX) {
            u32::MAX
        } else {
            red_den as u32
        };
        let signed_num = if num < 0 {
            if red_num > (i32::MAX as u64) {
                i32::MIN
            } else {
                -(red_num as i32)
            }
        } else if red_num > (i32::MAX as u64) {
            i32::MAX
        } else {
            red_num as i32
        };
        Self::new(signed_num, clamped_den)
    }
}

impl Default for Charge {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl From<i32> for Charge {
    #[inline]
    fn from(value: i32) -> Self {
        Self::from_int(value)
    }
}

impl PartialEq<i32> for Charge {
    #[inline]
    fn eq(&self, other: &i32) -> bool {
        self.den == 1 && self.num == *other
    }
}

impl PartialEq<Charge> for i32 {
    #[inline]
    fn eq(&self, other: &Charge) -> bool {
        other.den == 1 && other.num == *self
    }
}

impl Ord for Charge {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let lhs = i64::from(self.num) * i64::from(other.den);
        let rhs = i64::from(other.num) * i64::from(self.den);
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for Charge {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Add for Charge {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        if self.den == rhs.den {
            let num = i64::from(self.num) + i64::from(rhs.num);
            return Self::from_i64_u64(num, u64::from(self.den));
        }
        let g = gcd_u64(u64::from(self.den), u64::from(rhs.den));
        let d1 = u64::from(self.den) / g;
        let d2 = u64::from(rhs.den) / g;
        let num = i64::from(self.num) * (d2 as i64) + i64::from(rhs.num) * (d1 as i64);
        let den = d1 * u64::from(rhs.den);
        Self::from_i64_u64(num, den)
    }
}

impl AddAssign for Charge {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Charge {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl SubAssign for Charge {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Neg for Charge {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            num: self.num.saturating_neg(),
            den: self.den,
        }
    }
}

impl fmt::Display for Charge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

/// Opaque identifier for a reconstruction state inside the engine.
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
#[non_exhaustive]
pub enum StateKind {
    /// Visible reconstructed object or ungrouped visible frame state.
    Visible,
    /// Invisible missing-momentum state resolved by invisible jigsaws.
    Invisible,
    /// Combinatoric collection of visible element states resolved by combinatoric jigsaws.
    Combinatoric,
}

/// Internal reconstruction state holding frame ownership, jigsaw links, momentum,
/// charge, tags, and (for combinatoric states) an ordered list of element state IDs.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub(crate) struct State {
    /// Unique identifier within the owning [`StateStore`].
    #[allow(dead_code)]
    pub id: StateId,
    /// Human-readable state name (empty for lazily named dynamic element states).
    #[allow(dead_code)]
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
    /// Rational electric charge (default `0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub charge: Charge,
    /// User-defined per-object metadata tag bitmask (default `0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub tags: u64,
    /// Ordered element [`StateId`]s for [`StateKind::Combinatoric`] states.
    pub elements: Vec<StateId>,
    /// Owning combinatoric group for lazily named element states.
    #[allow(dead_code)]
    #[cfg_attr(feature = "serde", serde(default))]
    pub source_group: Option<GroupId>,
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
            charge: Charge::ZERO,
            tags: 0,
            elements: Vec::new(),
            source_group: None,
            source_index: None,
        }
    }

    /// Sets this state's four-vector using exact `RestFrames::State::SetFourVector`
    /// clamping (`FourVector::state_clamped`: `SetVectM(V.Vect(), max(0, V.M()))`).
    #[inline]
    pub fn set_four_vector(&mut self, v: FourVector) {
        self.p = v.state_clamped();
    }

    /// Stores an already-clamped four-vector without applying a second clamping pass.
    #[inline]
    pub fn set_four_vector_clamped(&mut self, v: FourVector) {
        self.p = v;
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

    /// Appends an element state ID without scanning for duplicates (caller ensures uniqueness).
    #[inline]
    pub fn push_element_unchecked(&mut self, elem: StateId) {
        self.elements.push(elem);
    }

    /// Appends element state IDs in order without duplicates.
    pub fn add_elements(&mut self, elems: &[StateId]) {
        for &e in elems {
            self.add_element(e);
        }
    }
}

/// Internal arena storing all [`State`] instances for a tree template or per-event solve.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub(crate) struct StateStore {
    states: Vec<State>,
}

impl StateStore {
    /// Creates an empty state store.
    pub fn new() -> Self {
        Self { states: Vec::new() }
    }

    /// Allocates a new named state and returns its [`StateId`].
    pub fn allocate(&mut self, name: impl Into<String>, kind: StateKind) -> StateId {
        let id = StateId(self.states.len());
        self.states.push(State::new(id, name, kind));
        id
    }

    /// Allocates a dynamic combinatoric element state without heap-allocating a name string.
    #[inline]
    pub fn allocate_element(
        &mut self,
        group: GroupId,
        source_index: usize,
        p: FourVector,
        charge: Charge,
        tags: u64,
    ) -> StateId {
        let id = StateId(self.states.len());
        self.states.push(State {
            id,
            name: String::new(),
            kind: StateKind::Visible,
            frames: Vec::new(),
            parent_jigsaw: None,
            child_jigsaw: None,
            p: p.state_clamped(),
            charge,
            tags,
            elements: Vec::new(),
            source_group: Some(group),
            source_index: Some(source_index),
        });
        id
    }

    /// Resets this store in place from `template` without reallocating the state
    /// arena or per-state vectors (assuming `self` was previously initialized from
    /// the same `template`).
    pub fn reset_from_template(&mut self, template: &Self) {
        let tlen = template.states.len();
        if self.states.len() < tlen {
            *self = template.clone();
            return;
        }
        self.states.truncate(tlen);
        for (dst, src) in self.states.iter_mut().zip(&template.states) {
            dst.p = src.p;
            dst.charge = src.charge;
            dst.tags = src.tags;
            dst.elements.clear();
            if !src.elements.is_empty() {
                dst.elements.extend_from_slice(&src.elements);
            }
        }
    }

    /// Returns the number of allocated states.
    #[cfg(feature = "serde")]
    #[inline]
    pub fn len(&self) -> usize {
        self.states.len()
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
    #[cfg(feature = "serde")]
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
    pub fn charge(&self, id: StateId) -> Charge {
        let s = &self.states[id.0];
        if s.kind == StateKind::Combinatoric {
            let mut sum = Charge::ZERO;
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
    pub fn sum_charges(&self, ids: &[StateId]) -> Charge {
        let mut sum = Charge::ZERO;
        for &id in ids {
            sum += self.charge(id);
        }
        sum
    }

    /// Bitwise OR of `tags` across all elements of a combinatoric state, or `state.tags` otherwise.
    #[inline]
    pub fn tags_union(&self, id: StateId) -> u64 {
        let s = &self.states[id.0];
        if s.kind == StateKind::Combinatoric {
            let mut mask = 0u64;
            for &elem in &s.elements {
                mask |= self.tags_union(elem);
            }
            mask
        } else {
            s.tags
        }
    }

    /// Sets a state's four-vector through exact `State::SetFourVector` clamping.
    #[inline]
    pub fn set_four_vector(&mut self, id: StateId, v: FourVector) {
        self.states[id.0].set_four_vector(v);
    }

    /// Stores an already-clamped four-vector directly into state `id`.
    #[inline]
    pub fn set_four_vector_clamped(&mut self, id: StateId, v: FourVector) {
        self.states[id.0].set_four_vector_clamped(v);
    }

    /// Boosts a single state by velocity `beta` matching `State::Boost` and
    /// `CombinatoricState::Boost` (`State.cc:152-159`, `CombinatoricState.cc:117-120`):
    /// - No-op if `|beta| >= 1.0` or non-finite.
    /// - For `Combinatoric`, boosts every element state in stored order first
    ///   (without heap allocation), then boosts self's internal vector.
    /// - Every boosted state applies a raw `FourVector::boost` followed by
    ///   `FourVector::state_clamped` (`State::SetFourVector`).
    pub fn boost(&mut self, id: StateId, beta: Vec3) {
        if !is_valid_boost(beta) {
            return;
        }
        if self.states[id.0].kind == StateKind::Combinatoric {
            let n = self.states[id.0].elements.len();
            for k in 0..n {
                let elem = self.states[id.0].elements[k];
                self.boost(elem, beta);
            }
        }
        let boosted = self.states[id.0].p.boost(beta);
        self.states[id.0].set_four_vector(boosted);
    }

    /// Boosts every state in `ids` sequentially by `beta`, matching
    /// `RFList<State>::Boost(B)` (`RFList.cc:263-271`).
    pub fn boost_list(&mut self, ids: &[StateId], beta: Vec3) {
        if !is_valid_boost(beta) {
            return;
        }
        for &id in ids {
            self.boost(id, beta);
        }
    }
}
