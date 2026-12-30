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

mod search;
mod tree;

/// Declares a per-event output struct written in ordinary struct syntax, adding what every
/// observable field needs: lossless serde and a term in `all_finite`.
macro_rules! observables {
    (
        $(#[$struct_meta:meta])*
        pub struct $Output:ident {
            $($(#[$field_meta:meta])* pub $field:ident: $Type:ty,)*
        }
    ) => {
        $(#[$struct_meta])*
        #[derive(Debug, Clone, PartialEq, Default)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub struct $Output {
            $(
                $(#[$field_meta])*
                #[cfg_attr(feature = "serde", serde(with = "super::serde_exact"))]
                pub $field: $Type,
            )*
        }

        impl $Output {
            /// Returns `true` iff every floating-point observable in this output is finite (not `NaN` or `±inf`).
            #[must_use]
            pub fn all_finite(&self) -> bool {
                $(super::Observable::is_finite_or_integral(&self.$field))&&*
            }
        }
    };
}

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

/// Field types allowed in an [`observables!`] struct.
trait Observable {
    /// `false` only for a `NaN` or infinite floating-point value.
    fn is_finite_or_integral(&self) -> bool {
        true
    }
}

impl Observable for f64 {
    fn is_finite_or_integral(&self) -> bool {
        self.is_finite()
    }
}

impl Observable for bool {}
impl Observable for usize {}
impl Observable for Vec<usize> {}

/// Lossless JSON for the floating-point fields of Layer 2 outputs and traces, used as
/// `#[serde(with = "super::serde_exact")]`.
///
/// Finite numbers serialize as standard JSON numbers (parsed bit-exactly when
/// `serde_json/float_roundtrip` is enabled). Non-finite values serialize as
/// `"NaN"`, `"Infinity"`, and `"-Infinity"`, and deserialization accepts JSON
/// numbers, those string tokens (as well as `"inf"`/`"-inf"`), and JSON `null`
/// (mapped to `f64::NAN` for backwards compatibility with earlier v1 traces).
#[cfg(feature = "serde")]
mod serde_exact {
    use core::fmt;
    use serde::de::{self, Deserialize, Deserializer, Unexpected, Visitor};
    use serde::ser::{Serialize, Serializer};

    use crate::lorentz::{FourVector, Vec3};

    /// A type with a lossless JSON form.
    pub(super) trait Exact: Sized {
        fn write<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error>;
        fn read<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error>;
    }

    pub(super) fn serialize<T: Exact, S: Serializer>(v: &T, s: S) -> Result<S::Ok, S::Error> {
        v.write(s)
    }

    pub(super) fn deserialize<'de, T: Exact, D: Deserializer<'de>>(d: D) -> Result<T, D::Error> {
        T::read(d)
    }

    impl Exact for f64 {
        fn write<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            if self.is_nan() {
                serializer.serialize_str("NaN")
            } else if *self == f64::INFINITY {
                serializer.serialize_str("Infinity")
            } else if *self == f64::NEG_INFINITY {
                serializer.serialize_str("-Infinity")
            } else {
                serializer.serialize_f64(*self)
            }
        }

        fn read<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserializer.deserialize_any(ExactF64Visitor)
        }
    }

    struct ExactF64Visitor;

    impl Visitor<'_> for ExactF64Visitor {
        type Value = f64;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter
                .write_str("a finite JSON number, null, or \"NaN\" / \"Infinity\" / \"-Infinity\"")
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

    #[derive(serde::Serialize, serde::Deserialize)]
    #[serde(remote = "Vec3")]
    struct ExactVec3 {
        #[serde(with = "super::serde_exact")]
        x: f64,
        #[serde(with = "super::serde_exact")]
        y: f64,
        #[serde(with = "super::serde_exact")]
        z: f64,
    }

    impl Exact for Vec3 {
        fn write<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            ExactVec3::serialize(self, serializer)
        }

        fn read<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            ExactVec3::deserialize(deserializer)
        }
    }

    #[derive(serde::Serialize, serde::Deserialize)]
    #[serde(remote = "FourVector")]
    struct ExactFourVector {
        #[serde(with = "super::serde_exact")]
        px: f64,
        #[serde(with = "super::serde_exact")]
        py: f64,
        #[serde(with = "super::serde_exact")]
        pz: f64,
        #[serde(with = "super::serde_exact")]
        e: f64,
    }

    impl Exact for FourVector {
        fn write<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            ExactFourVector::serialize(self, serializer)
        }

        fn read<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            ExactFourVector::deserialize(deserializer)
        }
    }

    /// Types whose ordinary serde form is already lossless.
    macro_rules! already_exact {
        ($($Type:ty),*) => {$(
            impl Exact for $Type {
                fn write<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                    self.serialize(serializer)
                }

                fn read<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                    Self::deserialize(deserializer)
                }
            }
        )*};
    }

    already_exact!(bool, usize, Vec<usize>);
}
