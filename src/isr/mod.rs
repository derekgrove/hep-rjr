//! Layer 2: Fast, bit-exact solvers and five-phase introspection for Initial-State
//! Radiation (ISR) recoil RJR topologies (`CM -> ISR + S`, [arXiv:1705.10733](https://arxiv.org/abs/1705.10733)).
//!
//! - [`jets_leps_isr`]: Inclusive `JetsLeps_ISR` tree (jets partitioned between `ISR` and
//!   the decay system `S`, leptons partitioned across `S` hemispheres `a`/`b`) providing
//!   primary and extended RJR kinematic observables.
//! - [`leps_isr`]: Leptonic `Leps_ISR` tree (all jets grouped into the `ISR` recoil frame;
//!   leptons partitioned across `S` hemispheres `a`/`b`).
//! - [`trace`]: Five-phase "inside-the-box" trace (`EventTrace`, schema `"hep-rjr.trace.v1"`)
//!   with interactive frame-to-frame LCA boost queries and [`CandidateOverride`] re-evaluation.

pub mod jets_leps_isr;
pub mod leps_isr;
pub mod trace;

pub use jets_leps_isr::{
    frame_idx, EventInput, EventInputRef, JetsLepsIsrOutput, JetsLepsIsrSolver,
    JetsLepsIsrWorkspace, ObjectSide, SplitBranch, MAX_JETS, MAX_LEPTONS,
};
pub use leps_isr::{LepsIsrOutput, LepsIsrSolver, LepsIsrWorkspace};
pub use trace::{
    solve_traced, solve_traced_ref, solve_with_override, solve_with_override_ref,
    CandidateOverride, CandidateSystems, EventTrace, FrameNode, FrameNodeKind, InnerTrial,
    InputObject, ObjectKind, OuterCandidate, Phase0Inputs, Phase1SearchSpace, Phase2InvisibleSplit,
    Phase3FrameTree, Phase4Observables, SideRelabeling, SourceObjectRef, TraceOptions,
    TRACE_SCHEMA_VERSION,
};
