//! Layer 2: Fast, bit-exact compressed-ISR Recursive Jigsaw Reconstruction solvers
//! and full five-phase introspection / candidate-override API.
//!
//! - [`jets_leps_isr`]: Inclusive `t = 0` (`JetsLeps_ISR`) tree providing both primary
//!   and extended compressed-ISR kinematic observables (arXiv:1607.08307, arXiv:1705.10733).
//! - [`leps_isr`]: Leptonic `t = 1` (`Leps_ISR` / `*_LEP`) tree with all jets grouped into `ISR`.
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
