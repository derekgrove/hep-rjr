#![forbid(unsafe_code)]
#![deny(missing_docs)]
//! Fast, deterministic, inspectable Recursive Jigsaw Reconstruction (RJR) in pure Rust.
//!
//! > **Disclaimer:** `hep-rjr` is an independent, unofficial reimplementation of Recursive Jigsaw
//! > Reconstruction (RJR) built on a pure-Rust backend with a Python API, inspired by
//! > [RestFrames](http://restframes.com/) (C. Rogan,
//! > [arXiv:1607.08307](https://arxiv.org/abs/1607.08307),
//! > [arXiv:1705.10733](https://arxiv.org/abs/1705.10733)). It is not affiliated with or endorsed
//! > by the official RestFrames project.
//!
//! `hep-rjr` provides a two-layer architecture:
//!
//! 1. **[`engine`]**: A general composable RJR / `RestFrames` graph engine supporting arbitrary
//!    decay trees (`Lab`, `Decay`, `Visible`, `Invisible`, `SelfAssembling`), combinatoric and
//!    invisible groups, standard kinematic jigsaws (`SetMassInvJigsaw`, `SetRapidityInvJigsaw`,
//!    `MinMassesSqInvJigsaw`, `ContraBoostInvJigsaw`, `CombinedCBInvJigsaw`,
//!    `MinMassesSqCombJigsaw`, `MinMassesCombJigsaw`), arbitrary-frame LCA boost queries,
//!    per-edge boost vectors, and phase-by-phase tracing + candidate overrides.
//! 2. **[`isr`]**: Zero-allocation fast-path solvers and a rich 5-phase "inside-the-box"
//!    introspection API for Initial-State Radiation (ISR) recoil topologies (`CM -> ISR + S`,
//!    used in compressed-mass-spectrum searches: `JetsLeps_ISR` and `Leps_ISR`), verified
//!    bit-for-bit against `RestFrames`.
//!
//! Optional Cargo features integrate cleanly with the rest of the `hep-*` ecosystem:
//! - `columns`: lossless conversions and columnar batch runners for `hep-columns`.
//! - `root`: convenience ROOT TTree kinematic loaders for `hep-root` (including CMS NanoAOD).
//! - `rayon`: parallel event-batch execution.
//! - `serde`: versioned JSON serialization of traces, frames, boosts, and candidates for
//!   3D visualizers (and `wasm32` web viewers).

#[cfg(feature = "columns")]
pub mod columns;
pub mod engine;
pub mod error;
pub mod gen;
pub mod isr;
pub(crate) mod kernels;
pub mod lorentz;
pub(crate) mod math;
#[cfg(feature = "root")]
pub mod root;
pub mod topologies;

pub use engine::Charge;
pub use error::RjrError;
pub use lorentz::{FourVector, Vec3};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
#[allow(missing_docs)]
pub struct ReadmeDoctests;
