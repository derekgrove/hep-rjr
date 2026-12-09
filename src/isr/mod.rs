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
    JetsLepsIsrWorkspace, ObjectSide, SplitBranch, DEFAULT_MAX_TRIALS, MAX_JETS, MAX_LEPTONS,
};
pub use leps_isr::{LepsIsrOutput, LepsIsrSolver, LepsIsrWorkspace};
pub use trace::{
    solve_traced, solve_traced_ref, solve_with_override, solve_with_override_ref,
    CandidateOverride, CandidateSystems, EventTrace, FrameNode, FrameNodeKind, InnerTrial,
    InputObject, ObjectKind, OuterCandidate, Phase0Inputs, Phase1SearchSpace, Phase2InvisibleSplit,
    Phase3FrameTree, Phase4Observables, SideRelabeling, SourceObjectRef, TraceOptions,
    TRACE_SCHEMA_VERSION,
};

/// Lossless JSON serde helpers for `f64`, [`crate::lorentz::Vec3`], and
/// [`crate::lorentz::FourVector`] fields in Layer 2 outputs and traces.
///
/// Finite numbers serialize as standard JSON numbers (parsed bit-exactly when
/// `serde_json/float_roundtrip` is enabled). Non-finite values serialize as
/// `"NaN"`, `"Infinity"`, and `"-Infinity"`, and deserialization accepts JSON
/// numbers, those string tokens (as well as `"inf"`/`"-inf"`), and JSON `null`
/// (mapped to `f64::NAN` for backwards compatibility with earlier v1 traces).
#[cfg(feature = "serde")]
pub(crate) mod serde_float {
    use core::fmt;
    use serde::de::{self, Deserializer, Unexpected, Visitor};
    use serde::ser::Serializer;
    use serde::{Deserialize, Serialize};

    use crate::lorentz::{FourVector, Vec3};

    pub(crate) mod f64_exact {
        use super::*;

        pub(crate) fn serialize<S: Serializer>(v: &f64, serializer: S) -> Result<S::Ok, S::Error> {
            if v.is_nan() {
                serializer.serialize_str("NaN")
            } else if v.is_infinite() {
                if v.is_sign_positive() {
                    serializer.serialize_str("Infinity")
                } else {
                    serializer.serialize_str("-Infinity")
                }
            } else {
                serializer.serialize_f64(*v)
            }
        }

        struct F64ExactVisitor;

        impl Visitor<'_> for F64ExactVisitor {
            type Value = f64;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(
                    "a finite JSON number, null, or \"NaN\" / \"Infinity\" / \"-Infinity\"",
                )
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<f64, E> {
                Ok(v)
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<f64, E> {
                Ok(v as f64)
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<f64, E> {
                Ok(v as f64)
            }

            fn visit_unit<E: de::Error>(self) -> Result<f64, E> {
                // Backwards compatibility with earlier JSON traces that encoded NaN as null.
                Ok(f64::NAN)
            }

            fn visit_none<E: de::Error>(self) -> Result<f64, E> {
                Ok(f64::NAN)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<f64, E> {
                match v {
                    "NaN" | "nan" | "+NaN" | "-NaN" => Ok(f64::NAN),
                    "Infinity" | "+Infinity" | "inf" | "+inf" | "Inf" | "+Inf" => Ok(f64::INFINITY),
                    "-Infinity" | "-inf" | "-Inf" => Ok(f64::NEG_INFINITY),
                    other => Err(E::invalid_value(Unexpected::Str(other), &self)),
                }
            }
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<f64, D::Error> {
            deserializer.deserialize_any(F64ExactVisitor)
        }
    }

    pub(crate) mod vec3_exact {
        use super::*;

        #[derive(Serialize, Deserialize)]
        struct Vec3Wire {
            #[serde(with = "f64_exact")]
            x: f64,
            #[serde(with = "f64_exact")]
            y: f64,
            #[serde(with = "f64_exact")]
            z: f64,
        }

        pub(crate) fn serialize<S: Serializer>(v: &Vec3, serializer: S) -> Result<S::Ok, S::Error> {
            Vec3Wire {
                x: v.x,
                y: v.y,
                z: v.z,
            }
            .serialize(serializer)
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Vec3, D::Error> {
            let wire = Vec3Wire::deserialize(deserializer)?;
            Ok(Vec3::new(wire.x, wire.y, wire.z))
        }
    }

    pub(crate) mod four_vector_exact {
        use super::*;

        #[derive(Serialize, Deserialize)]
        struct FourVectorWire {
            #[serde(with = "f64_exact")]
            px: f64,
            #[serde(with = "f64_exact")]
            py: f64,
            #[serde(with = "f64_exact")]
            pz: f64,
            #[serde(with = "f64_exact")]
            e: f64,
        }

        pub(crate) fn serialize<S: Serializer>(
            v: &FourVector,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            FourVectorWire {
                px: v.px,
                py: v.py,
                pz: v.pz,
                e: v.e,
            }
            .serialize(serializer)
        }

        pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<FourVector, D::Error> {
            let wire = FourVectorWire::deserialize(deserializer)?;
            Ok(FourVector::new(wire.px, wire.py, wire.pz, wire.e))
        }
    }
}
