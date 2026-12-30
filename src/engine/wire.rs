//! JSON representation of a [`LabTree`] and its validation on loading.

use serde::{Deserialize, Serialize};

use crate::engine::builder::TreeBuilder;
use crate::engine::errors::{ensure_config, invalid_config, invalid_topology};
use crate::engine::frame::{FrameId, FrameSpec, LabTree};
use crate::engine::group::{Group, GroupId, GroupKind};
use crate::engine::jigsaw::{
    CombinatoricSearchMode, Jigsaw, JigsawId, JigsawKindWire, RuleRegistry,
    DEFAULT_MAX_COMBINATORIC_TRIALS,
};
use crate::engine::state::{Charge, StateId, StateStore};
use crate::error::RjrError;

fn default_max_combinatoric_trials() -> usize {
    DEFAULT_MAX_COMBINATORIC_TRIALS
}

#[derive(Serialize, Deserialize)]
struct JigsawRaw {
    id: JigsawId,
    name: String,
    title: String,
    group: GroupId,
    kind: JigsawKindWire,
    child_frames: Vec<Vec<FrameId>>,
    dep_frames: Vec<Vec<FrameId>>,
    parent_state: Option<StateId>,
    child_states: Vec<StateId>,
    dep_states: Vec<Vec<StateId>>,
    dependency_jigsaws: Vec<JigsawId>,
    execute_jigsaws: Vec<JigsawId>,
    min_for_child: Vec<usize>,
    excl_for_child: Vec<bool>,
    min_input_total: usize,
    excl_input_total: bool,
    charge_for_child: Vec<Option<Charge>>,
    charge_for_object: Vec<Option<Charge>>,
    #[serde(default)]
    required_tags_for_child: Vec<u64>,
    #[serde(default)]
    forbidden_tags_for_child: Vec<u64>,
    #[serde(default)]
    search_mode: CombinatoricSearchMode,
}

impl JigsawRaw {
    fn from_jigsaw(j: &Jigsaw) -> Result<Self, String> {
        Ok(Self {
            id: j.id,
            name: j.name.clone(),
            title: j.title.clone(),
            group: j.group,
            kind: JigsawKindWire::from_kind(&j.kind)?,
            child_frames: j.child_frames.clone(),
            dep_frames: j.dep_frames.clone(),
            parent_state: j.parent_state,
            child_states: j.child_states.clone(),
            dep_states: j.dep_states.clone(),
            dependency_jigsaws: j.dependency_jigsaws.clone(),
            execute_jigsaws: j.execute_jigsaws.clone(),
            min_for_child: j.min_for_child.clone(),
            excl_for_child: j.excl_for_child.clone(),
            min_input_total: j.min_input_total,
            excl_input_total: j.excl_input_total,
            charge_for_child: j.charge_for_child.clone(),
            charge_for_object: j.charge_for_object.clone(),
            required_tags_for_child: j.required_tags_for_child.clone(),
            forbidden_tags_for_child: j.forbidden_tags_for_child.clone(),
            search_mode: j.search_mode,
        })
    }

    /// Adds the jigsaw described by the configured fields to `builder`.
    fn add_to(
        &self,
        builder: &mut TreeBuilder,
        registry: Option<&RuleRegistry>,
    ) -> Result<(), RjrError> {
        let kind = self.kind.clone().into_kind(registry)?;
        let id = builder.add_jigsaw(self.name.as_str(), self.group, kind)?;
        if self.search_mode != CombinatoricSearchMode::Exhaustive {
            builder.set_comb_search_mode(id, self.search_mode)?;
        }

        let j = &mut builder.jigsaws[id.0];
        let (n_child, n_deps) = (j.n_children(), j.n_dep_slots());
        ensure_config(
            self.child_frames.len() == n_child && self.dep_frames.len() == n_deps,
            || format!("jigsaw '{}' slot counts do not match its kind", self.name),
        )?;
        ensure_config(
            self.charge_for_child.len() == n_child
                && self.charge_for_object.len() == n_deps
                && self.required_tags_for_child.len() == n_child
                && self.forbidden_tags_for_child.len() == n_child,
            || {
                format!(
                    "jigsaw '{}' constraint vector lengths do not match slot counts",
                    self.name
                )
            },
        )?;
        j.title.clone_from(&self.title);
        j.child_frames.clone_from(&self.child_frames);
        j.dep_frames.clone_from(&self.dep_frames);
        j.charge_for_child.clone_from(&self.charge_for_child);
        j.charge_for_object.clone_from(&self.charge_for_object);
        j.required_tags_for_child
            .clone_from(&self.required_tags_for_child);
        j.forbidden_tags_for_child
            .clone_from(&self.forbidden_tags_for_child);
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct LabTreeRaw {
    lab_frame: FrameId,
    frames: Vec<FrameSpec>,
    groups: Vec<Group>,
    tree_group_order: Vec<usize>,
    jigsaws: Vec<JigsawRaw>,
    execution_order: Vec<JigsawId>,
    template_states: StateStore,
    ungrouped_visible_states: Vec<StateId>,
    #[serde(default = "default_max_combinatoric_trials")]
    max_combinatoric_trials: usize,
}

impl Serialize for LabTree {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        LabTreeRaw::from_tree(self)
            .map_err(serde::ser::Error::custom)?
            .serialize(serializer)
    }
}

impl TryFrom<LabTreeRaw> for LabTree {
    type Error = RjrError;

    fn try_from(raw: LabTreeRaw) -> Result<Self, Self::Error> {
        raw.into_lab_tree(None)
    }
}

impl LabTreeRaw {
    fn from_tree(tree: &LabTree) -> Result<Self, String> {
        Ok(Self {
            lab_frame: tree.lab_frame,
            frames: tree.frames.clone(),
            groups: tree.groups.clone(),
            tree_group_order: tree.tree_group_order.clone(),
            jigsaws: tree
                .jigsaws
                .iter()
                .map(JigsawRaw::from_jigsaw)
                .collect::<Result<_, _>>()?,
            execution_order: tree.execution_order.clone(),
            template_states: tree.template_states.clone(),
            ungrouped_visible_states: tree.ungrouped_visible_states.clone(),
            max_combinatoric_trials: tree.max_combinatoric_trials,
        })
    }

    /// Rebuilds the tree from its configured fields. The ids and wiring stored
    /// next to them must be those that the [`TreeBuilder`] derives.
    fn into_lab_tree(mut self, registry: Option<&RuleRegistry>) -> Result<LabTree, RjrError> {
        // Tag constraints are absent from JSON written before they existed.
        for j in &mut self.jigsaws {
            let n_child = j.child_frames.len();
            for tags in [
                &mut j.required_tags_for_child,
                &mut j.forbidden_tags_for_child,
            ] {
                if tags.is_empty() {
                    *tags = vec![0; n_child];
                }
            }
        }

        let tree = self.to_builder(registry)?.build()?;
        let mut rebuilt = Self::from_tree(&tree).map_err(invalid_config)?;
        // Renaming a group or jigsaw in the JSON need not rename its states.
        self.template_states.clear_names();
        rebuilt.template_states.clear_names();
        let json = |raw: &Self| {
            serde_json::to_value(raw).map_err(|e| invalid_config(format!("invalid LabTree: {e}")))
        };
        ensure_config(json(&self)? == json(&rebuilt)?, || {
            "stored tree is inconsistent with its frames, groups and jigsaws".to_owned()
        })?;
        Ok(tree)
    }

    fn to_builder(&self, registry: Option<&RuleRegistry>) -> Result<TreeBuilder, RjrError> {
        let (lab, frames) = self
            .frames
            .split_first()
            .ok_or_else(|| invalid_topology("tree has no frames"))?;
        let mut builder = TreeBuilder::new(lab.name.as_str());
        builder.set_frame_title(builder.lab_frame(), lab.title.as_str())?;
        builder.set_max_combinatoric_trials(self.max_combinatoric_trials)?;

        for f in frames {
            let parent = f
                .parent
                .ok_or_else(|| invalid_topology(format!("frame '{}' has no parent", f.name)))?;
            let id = builder.add_frame(f.name.as_str(), f.kind, parent)?;
            builder.set_frame_title(id, f.title.as_str())?;
            if f.kind.is_invisible() {
                builder.set_invisible_min_mass(id, f.min_mass)?;
            }
            if f.kind.is_visible() {
                builder.set_visible_charge(id, f.charge)?;
            }
        }
        for g in &self.groups {
            let id = match g.kind() {
                GroupKind::Combinatoric => builder.add_combinatoric_group(g.name()),
                GroupKind::Invisible => builder.add_invisible_group(g.name()),
            };
            *builder.groups[id.0].title_mut() = g.title().to_owned();
            for &frame in g.frames() {
                builder.add_frame_to_group(id, frame)?;
            }
            for (&frame, c) in g.frames().iter().zip(g.constraints()) {
                builder.set_min_elements(id, frame, c.min_elements, c.exclusive)?;
            }
        }
        for j in &self.jigsaws {
            j.add_to(&mut builder, registry)?;
        }
        Ok(builder)
    }
}

impl LabTree {
    /// Serializes this `LabTree` as a compact JSON string.
    ///
    /// Trees containing anonymous custom jigsaw rules cannot be serialized;
    /// register them with a stable `rule_name` (via `add_named_*` or
    /// `InvisibleRule::rule_name` / `CombinatoricRule::rule_name`) to enable
    /// round-tripping with [`Self::from_json_str_with_registry`].
    pub fn to_json_string(&self) -> Result<String, RjrError> {
        serde_json::to_string(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize LabTree: {e}"),
        })
    }

    /// Serializes this `LabTree` as a pretty-printed JSON string.
    pub fn to_json_pretty(&self) -> Result<String, RjrError> {
        serde_json::to_string_pretty(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize LabTree: {e}"),
        })
    }

    /// Deserializes and validates a `LabTree` from JSON (built-in jigsaws only).
    pub fn from_json_str(json: &str) -> Result<Self, RjrError> {
        let raw: LabTreeRaw = serde_json::from_str(json).map_err(|e| RjrError::Io {
            message: format!("failed to parse LabTree JSON: {e}"),
        })?;
        raw.into_lab_tree(None)
    }

    /// Deserializes and validates a `LabTree` from JSON, resolving named custom
    /// jigsaw rules against `registry`.
    pub fn from_json_str_with_registry(
        json: &str,
        registry: &RuleRegistry,
    ) -> Result<Self, RjrError> {
        let raw: LabTreeRaw = serde_json::from_str(json).map_err(|e| RjrError::Io {
            message: format!("failed to parse LabTree JSON: {e}"),
        })?;
        raw.into_lab_tree(Some(registry))
    }
}
