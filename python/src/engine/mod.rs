//! Python classes of the general RestFrames engine (`hep_rjr::engine`).

mod batch;
mod builder;
mod event;
mod rules;
mod solved;
mod tree;

use hep_rjr::engine::{FrameId, FrameKind, GroupId, JigsawId};
use pyo3::prelude::*;

use crate::convert::resolve_id;

pub use event::PyEventData;
pub use solved::PySolvedTree;
pub use tree::PyLabTree;

fn frame_kind_str(kind: FrameKind) -> &'static str {
    match kind {
        FrameKind::Lab => "Lab",
        FrameKind::Decay => "Decay",
        FrameKind::Visible => "Visible",
        FrameKind::Invisible => "Invisible",
        FrameKind::SelfAssembling => "SelfAssembling",
        _ => "Unknown",
    }
}

fn frame_indices(frames: &[FrameId]) -> Vec<usize> {
    frames.iter().map(|f| f.0).collect()
}

fn jigsaw_indices(jigsaws: &[JigsawId]) -> Vec<usize> {
    jigsaws.iter().map(|j| j.0).collect()
}

/// Resolves an `int` frame ID or a `str` frame name.
fn resolve_frame(
    obj: &Bound<'_, PyAny>,
    arg_name: &str,
    by_name: impl FnOnce(&str) -> Option<FrameId>,
) -> PyResult<FrameId> {
    resolve_id(obj, arg_name, "frame", FrameId, by_name)
}

/// Resolves an `int` group ID or a `str` group name.
fn resolve_group(
    obj: &Bound<'_, PyAny>,
    arg_name: &str,
    by_name: impl FnOnce(&str) -> Option<GroupId>,
) -> PyResult<GroupId> {
    resolve_id(obj, arg_name, "group", GroupId, by_name)
}

/// Resolves an `int` jigsaw ID or a `str` jigsaw name.
fn resolve_jigsaw(
    obj: &Bound<'_, PyAny>,
    arg_name: &str,
    by_name: impl FnOnce(&str) -> Option<JigsawId>,
) -> PyResult<JigsawId> {
    resolve_id(obj, arg_name, "jigsaw", JigsawId, by_name)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<event::PyCombinatoricObject>()?;
    m.add_class::<PyEventData>()?;
    m.add_class::<tree::PyEngineWorkspace>()?;
    m.add_class::<rules::PyInvisibleRuleContext>()?;
    m.add_class::<rules::PyCombinatoricRuleContext>()?;
    m.add_class::<rules::PyCombinatoricSolveContext>()?;
    m.add_class::<builder::PyTreeBuilder>()?;
    m.add_class::<PyLabTree>()?;
    m.add_class::<PySolvedTree>()?;
    m.add_class::<solved::PyEngineTrace>()?;
    m.add_function(wrap_pyfunction!(tree::_unpickle_lab_tree, m)?)?;
    Ok(())
}
