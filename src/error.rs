//! Error types for `hep-rjr`.

use core::fmt;

/// Errors returned when building, configuring, or evaluating an RJR tree.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum RjrError {
    /// A referenced frame ID does not exist in the tree.
    UnknownFrame {
        /// The invalid frame identifier.
        id: usize,
    },
    /// A referenced group ID does not exist in the tree.
    UnknownGroup {
        /// The invalid group identifier.
        id: usize,
    },
    /// A referenced jigsaw ID does not exist in the tree.
    UnknownJigsaw {
        /// The invalid jigsaw identifier.
        id: usize,
    },
    /// The tree topology is invalid (e.g., cyclic, disconnected, or missing lab root).
    InvalidTopology {
        /// Human-readable description of the topology defect.
        message: String,
    },
    /// A jigsaw or group configuration is invalid or inconsistent with the tree.
    InvalidConfiguration {
        /// Human-readable description of the configuration defect.
        message: String,
    },
    /// Event inputs are invalid (e.g., too few objects for minimum constraints, non-finite values, or oversized combinatorics).
    InvalidInput {
        /// Human-readable description of the input defect.
        message: String,
    },
    /// A requested candidate override is out of range or violates combinatoric constraints.
    InvalidOverride {
        /// Human-readable description of the override defect.
        message: String,
    },
    /// Columnar input arrays have mismatched lengths or invalid offsets.
    ShapeMismatch {
        /// Human-readable description of the shape mismatch.
        message: String,
    },
    /// An I/O or ROOT-reading error occurred.
    Io {
        /// Human-readable description of the I/O failure.
        message: String,
    },
}

impl RjrError {
    /// Annotates this error with a zero-based batch event index, prefixing its
    /// message with `"event {event}: ..."` while preserving the error variant.
    #[must_use]
    pub fn in_event(self, event: usize) -> Self {
        match self {
            Self::InvalidTopology { message } => Self::InvalidTopology {
                message: format!("event {event}: {message}"),
            },
            Self::InvalidConfiguration { message } => Self::InvalidConfiguration {
                message: format!("event {event}: {message}"),
            },
            Self::InvalidInput { message } => Self::InvalidInput {
                message: format!("event {event}: {message}"),
            },
            Self::InvalidOverride { message } => Self::InvalidOverride {
                message: format!("event {event}: {message}"),
            },
            Self::ShapeMismatch { message } => Self::ShapeMismatch {
                message: format!("event {event}: {message}"),
            },
            Self::Io { message } => Self::Io {
                message: format!("event {event}: {message}"),
            },
            other @ (Self::UnknownFrame { .. }
            | Self::UnknownGroup { .. }
            | Self::UnknownJigsaw { .. }) => other,
        }
    }
}

impl fmt::Display for RjrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFrame { id } => write!(f, "unknown frame id {id}"),
            Self::UnknownGroup { id } => write!(f, "unknown group id {id}"),
            Self::UnknownJigsaw { id } => write!(f, "unknown jigsaw id {id}"),
            Self::InvalidTopology { message } => write!(f, "invalid RJR topology: {message}"),
            Self::InvalidConfiguration { message } => {
                write!(f, "invalid RJR configuration: {message}")
            }
            Self::InvalidInput { message } => write!(f, "invalid RJR input: {message}"),
            Self::InvalidOverride { message } => write!(f, "invalid candidate override: {message}"),
            Self::ShapeMismatch { message } => write!(f, "columnar shape mismatch: {message}"),
            Self::Io { message } => write!(f, "I/O error: {message}"),
        }
    }
}

impl std::error::Error for RjrError {}
