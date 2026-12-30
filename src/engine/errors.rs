//! Shorthand constructors and checks for the message-carrying [`RjrError`] variants.

use crate::error::RjrError;

pub(crate) fn invalid_config(message: impl Into<String>) -> RjrError {
    RjrError::InvalidConfiguration {
        message: message.into(),
    }
}

pub(crate) fn invalid_input(message: impl Into<String>) -> RjrError {
    RjrError::InvalidInput {
        message: message.into(),
    }
}

pub(crate) fn invalid_override(message: impl Into<String>) -> RjrError {
    RjrError::InvalidOverride {
        message: message.into(),
    }
}

pub(crate) fn invalid_topology(message: impl Into<String>) -> RjrError {
    RjrError::InvalidTopology {
        message: message.into(),
    }
}

/// [`RjrError::InvalidConfiguration`] with `message` unless `condition` holds.
pub(crate) fn ensure_config(
    condition: bool,
    message: impl FnOnce() -> String,
) -> Result<(), RjrError> {
    if condition {
        Ok(())
    } else {
        Err(invalid_config(message()))
    }
}

/// [`RjrError::InvalidTopology`] with `message` unless `condition` holds.
pub(crate) fn ensure_topology(
    condition: bool,
    message: impl FnOnce() -> String,
) -> Result<(), RjrError> {
    if condition {
        Ok(())
    } else {
        Err(invalid_topology(message()))
    }
}

/// [`RjrError::InvalidInput`] with `message` unless `condition` holds.
pub(crate) fn ensure_input(
    condition: bool,
    message: impl FnOnce() -> String,
) -> Result<(), RjrError> {
    if condition {
        Ok(())
    } else {
        Err(invalid_input(message()))
    }
}
