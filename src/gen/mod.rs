//! RestFrames-style deterministic toy Monte Carlo generator frames.
//!
//! Provides a pure-safe, zero-dependency decay-tree event generator mirroring
//! the `RestFrames` generator frame hierarchy (`LabGenFrame`, `ppLabGenFrame`,
//! `DecayGenFrame`, `ResonanceGenFrame`, `VisibleGenFrame`, `InvisibleGenFrame`):
//!
//! - Deterministic cross-platform PRNG ([`SeededRng`], `Xoshiro256++` seeded
//!   via `SplitMix64`) backed exclusively by vendored IEEE-754 transcendentals
//!   (`crate::math`) — zero platform `libm` calls.
//! - Exact two-body helicity decays (`get_p`) and unweighted `N`-body
//!   **Raubold-Lynch** phase-space decays.
//! - Relativistic Breit-Wigner resonances with optional mass truncation windows.
//! - Direct [`EventMapping`] -> [`MappedEvent`] bridge into
//!   [`crate::engine::EventData`] for truth-vs-reconstruction resolution and
//!   combinatoric efficiency studies.

mod phase_space;
mod rng;
mod tree;

pub use rng::{MomentumSpec, SeededRng};
pub use tree::{
    CombinatoricTruthAssignment, EventMapping, GenFrameId, GenFrameInfo, GenFrameKind, GenTree,
    GenTreeBuilder, GeneratedEvent, MappedEvent,
};
