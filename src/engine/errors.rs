//! Shorthand constructors for the message-carrying [`RjrError`] variants.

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
