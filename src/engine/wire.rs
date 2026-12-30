//! JSON representation of a [`LabTree`] and its validation on loading.

use serde::{Deserialize, Serialize};

use crate::engine::builder::validate_tree_dfs;
use crate::engine::frame::{next_tree_uid, FrameId, FrameKind, FrameSpec, LabTree};
use crate::engine::group::{Group, GroupId};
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

    fn into_jigsaw(self, registry: Option<&RuleRegistry>) -> Result<Jigsaw, RjrError> {
        let kind = self.kind.into_kind(registry)?;
        let n_child = kind.n_children();
        let req_tags = if self.required_tags_for_child.is_empty() {
            vec![0; n_child]
        } else {
            self.required_tags_for_child
        };
        let forb_tags = if self.forbidden_tags_for_child.is_empty() {
            vec![0; n_child]
        } else {
            self.forbidden_tags_for_child
        };
        Ok(Jigsaw {
            id: self.id,
            name: self.name,
            title: self.title,
            group: self.group,
            kind,
            child_frames: self.child_frames,
            dep_frames: self.dep_frames,
            parent_state: self.parent_state,
            child_states: self.child_states,
            dep_states: self.dep_states,
            dependency_jigsaws: self.dependency_jigsaws,
            execute_jigsaws: self.execute_jigsaws,
            min_for_child: self.min_for_child,
            excl_for_child: self.excl_for_child,
            min_input_total: self.min_input_total,
            excl_input_total: self.excl_input_total,
            charge_for_child: self.charge_for_child,
            charge_for_object: self.charge_for_object,
            required_tags_for_child: req_tags,
            forbidden_tags_for_child: forb_tags,
            search_mode: self.search_mode,
        })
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
        let mut raw_jigsaws = Vec::with_capacity(self.jigsaws.len());
        for j in &self.jigsaws {
            raw_jigsaws.push(JigsawRaw::from_jigsaw(j).map_err(serde::ser::Error::custom)?);
        }
        let raw = LabTreeRaw {
            lab_frame: self.lab_frame,
            frames: self.frames.clone(),
            groups: self.groups.clone(),
            tree_group_order: self.tree_group_order.clone(),
            jigsaws: raw_jigsaws,
            execution_order: self.execution_order.clone(),
            template_states: self.template_states.clone(),
            ungrouped_visible_states: self.ungrouped_visible_states.clone(),
            max_combinatoric_trials: self.max_combinatoric_trials,
        };
        raw.serialize(serializer)
    }
}

impl TryFrom<LabTreeRaw> for LabTree {
    type Error = RjrError;

    fn try_from(raw: LabTreeRaw) -> Result<Self, Self::Error> {
        raw.into_lab_tree(None)
    }
}

impl LabTreeRaw {
    fn into_lab_tree(self, registry: Option<&RuleRegistry>) -> Result<LabTree, RjrError> {
        let n_frames = self.frames.len();
        let n_groups = self.groups.len();
        let n_jigsaws = self.jigsaws.len();
        let n_states = self.template_states.len();

        if n_frames == 0 || self.lab_frame.0 >= n_frames {
            return Err(RjrError::InvalidTopology {
                message: format!(
                    "invalid lab_frame {} for tree with {n_frames} frames",
                    self.lab_frame.0
                ),
            });
        }
        if self.frames[self.lab_frame.0].kind != FrameKind::Lab
            || self.frames[self.lab_frame.0].parent.is_some()
        {
            return Err(RjrError::InvalidTopology {
                message: "root lab_frame must have FrameKind::Lab and no parent".to_owned(),
            });
        }
        if self.max_combinatoric_trials == 0 {
            return Err(RjrError::InvalidConfiguration {
                message: "max_combinatoric_trials must be >= 1".to_owned(),
            });
        }

        // Validate every frame record and all FrameId / GroupId / StateId indices.
        for (idx, f) in self.frames.iter().enumerate() {
            if f.id != FrameId(idx) {
                return Err(RjrError::InvalidTopology {
                    message: format!("frame at index {idx} has mismatched id {}", f.id),
                });
            }
            if !f.min_mass.is_finite() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("frame '{}' has non-finite min_mass", f.name),
                });
            }
            if idx != self.lab_frame.0 {
                if f.kind == FrameKind::Lab {
                    return Err(RjrError::InvalidTopology {
                        message: format!("non-root frame '{}' has FrameKind::Lab", f.name),
                    });
                }
                match f.parent {
                    Some(p) if p.0 < n_frames => {}
                    _ => {
                        return Err(RjrError::InvalidTopology {
                            message: format!(
                                "frame '{}' has missing or out-of-range parent",
                                f.name
                            ),
                        });
                    }
                }
            }
            if f.kind.is_terminal() && !f.children.is_empty() {
                return Err(RjrError::InvalidTopology {
                    message: format!("terminal frame '{}' cannot have children", f.name),
                });
            }
            if !f.kind.is_terminal() && f.children.is_empty() {
                return Err(RjrError::InvalidTopology {
                    message: format!("non-terminal frame '{}' has no children", f.name),
                });
            }
            if f.child_states.len() != f.children.len() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "frame '{}' child_states len ({}) != children len ({})",
                        f.name,
                        f.child_states.len(),
                        f.children.len()
                    ),
                });
            }
            for &c in &f.children {
                if c.0 >= n_frames {
                    return Err(RjrError::InvalidTopology {
                        message: format!(
                            "frame '{}' child id {} out of range ({n_frames})",
                            f.name, c.0
                        ),
                    });
                }
                if self.frames[c.0].parent != Some(f.id) {
                    return Err(RjrError::InvalidTopology {
                        message: format!(
                            "frame '{}' child '{}' does not point back to parent",
                            f.name, self.frames[c.0].name
                        ),
                    });
                }
            }
            for slot in &f.child_states {
                for &sid in slot {
                    if sid.0 >= n_states {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "frame '{}' child state id {} out of range ({n_states})",
                                f.name, sid.0
                            ),
                        });
                    }
                }
            }
            if let Some(g) = f.group {
                if g.0 >= n_groups {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "frame '{}' group id {} out of range ({n_groups})",
                            f.name, g.0
                        ),
                    });
                }
            } else if f.kind.is_invisible() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("invisible frame '{}' has no owning group", f.name),
                });
            }
        }

        // Acyclic & reachable from lab_frame, and lab_frame has exactly 1 child.
        let mut visited = vec![false; n_frames];
        validate_tree_dfs(&self.frames, self.lab_frame, &mut visited)?;
        for (idx, &seen) in visited.iter().enumerate() {
            if !seen {
                return Err(RjrError::InvalidTopology {
                    message: format!(
                        "frame '{}' ({idx}) is unreachable from lab root",
                        self.frames[idx].name
                    ),
                });
            }
        }
        let lab_children = self.frames[self.lab_frame.0].children.len();
        if lab_children != 1 {
            return Err(RjrError::InvalidTopology {
                message: format!("lab frame must have exactly one child, found {lab_children}"),
            });
        }

        // Validate groups.
        for (idx, g) in self.groups.iter().enumerate() {
            if g.id() != GroupId(idx) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("group at index {idx} has mismatched id {}", g.id()),
                });
            }
            if g.frames().is_empty() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("group '{}' has no frames", g.name()),
                });
            }
            if let Some(cg) = g.as_combinatoric() {
                if cg.constraints.len() != cg.frames.len() {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "combinatoric group '{}' constraints len ({}) != frames len ({})",
                            cg.name,
                            cg.constraints.len(),
                            cg.frames.len()
                        ),
                    });
                }
            }
            let expected_inv = g.as_invisible().is_some();
            for &fid in g.frames() {
                if fid.0 >= n_frames {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("group '{}' frame id {} out of range", g.name(), fid.0),
                    });
                }
                let f = &self.frames[fid.0];
                if f.group != Some(g.id()) {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "group '{}' references frame '{}' whose group is {:?}",
                            g.name(),
                            f.name,
                            f.group
                        ),
                    });
                }
                if expected_inv && !f.kind.is_invisible() {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "invisible group '{}' contains non-invisible frame '{}'",
                            g.name(),
                            f.name
                        ),
                    });
                }
                if !expected_inv && !f.kind.is_visible() {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "combinatoric group '{}' contains non-visible frame '{}'",
                            g.name(),
                            f.name
                        ),
                    });
                }
            }
            match g.parent_state() {
                Some(ps) if ps.0 < n_states => {}
                _ => {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "group '{}' has missing or out-of-range parent_state",
                            g.name()
                        ),
                    });
                }
            }
            for &sid in g.states() {
                if sid.0 >= n_states {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("group '{}' state id {} out of range", g.name(), sid.0),
                    });
                }
            }
            for &jid in g.jigsaws() {
                if jid.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("group '{}' jigsaw id {} out of range", g.name(), jid.0),
                    });
                }
            }
        }

        // Validate tree_group_order.
        let mut seen_groups = vec![false; n_groups];
        for &g_idx in &self.tree_group_order {
            if g_idx >= n_groups || seen_groups[g_idx] {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "invalid or duplicate group index {g_idx} in tree_group_order"
                    ),
                });
            }
            seen_groups[g_idx] = true;
        }
        if seen_groups.iter().any(|&s| !s) {
            return Err(RjrError::InvalidConfiguration {
                message: "tree_group_order does not cover all groups".to_owned(),
            });
        }

        // Resolve and validate jigsaws.
        let mut jigsaws = Vec::with_capacity(n_jigsaws);
        for (idx, jraw) in self.jigsaws.into_iter().enumerate() {
            let j = jraw.into_jigsaw(registry)?;
            if j.id != JigsawId(idx) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("jigsaw at index {idx} has mismatched id {}", j.id),
                });
            }
            if j.group.0 >= n_groups {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("jigsaw '{}' group id {} out of range", j.name, j.group.0),
                });
            }
            j.kind.validate()?;
            let is_inv = j.is_invisible();
            if is_inv != self.groups[j.group.0].as_invisible().is_some() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "jigsaw '{}' kind is incompatible with group '{}'",
                        j.name,
                        self.groups[j.group.0].name()
                    ),
                });
            }
            let expected_children = j.kind.n_children();
            let expected_deps = j.kind.n_dep_slots();
            if j.child_frames.len() != expected_children
                || j.child_states.len() != expected_children
                || j.dep_frames.len() != expected_deps
                || j.dep_states.len() != expected_deps
            {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("jigsaw '{}' slot counts do not match its kind", j.name),
                });
            }
            match j.parent_state {
                Some(ps) if ps.0 < n_states => {}
                _ => {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "jigsaw '{}' has missing or out-of-range parent_state",
                            j.name
                        ),
                    });
                }
            }
            for slot in &j.child_frames {
                for &fid in slot {
                    if fid.0 >= n_frames {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' child_frame {} out of range",
                                j.name, fid.0
                            ),
                        });
                    }
                }
            }
            for slot in &j.dep_frames {
                for &fid in slot {
                    if fid.0 >= n_frames {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' dep_frame {} out of range",
                                j.name, fid.0
                            ),
                        });
                    }
                }
            }
            for &sid in &j.child_states {
                if sid.0 >= n_states {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("jigsaw '{}' child_state {} out of range", j.name, sid.0),
                    });
                }
            }
            for slot in &j.dep_states {
                for &sid in slot {
                    if sid.0 >= n_states {
                        return Err(RjrError::InvalidConfiguration {
                            message: format!(
                                "jigsaw '{}' dep_state {} out of range",
                                j.name, sid.0
                            ),
                        });
                    }
                }
            }
            for &dj in &j.dependency_jigsaws {
                if dj.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "jigsaw '{}' dependency_jigsaw {} out of range",
                            j.name, dj.0
                        ),
                    });
                }
            }
            for &ej in &j.execute_jigsaws {
                if ej.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "jigsaw '{}' execute_jigsaw {} out of range",
                            j.name, ej.0
                        ),
                    });
                }
            }
            if !is_inv {
                if j.min_for_child.len() != expected_children
                    || j.excl_for_child.len() != expected_children
                    || j.charge_for_child.len() != expected_children
                    || j.charge_for_object.len() != expected_deps
                    || j.required_tags_for_child.len() != expected_children
                    || j.forbidden_tags_for_child.len() != expected_children
                {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "combinatoric jigsaw '{}' constraint vector lengths do not match slot counts",
                            j.name
                        ),
                    });
                }
                if let CombinatoricSearchMode::Beam { width: 0 } = j.search_mode {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("jigsaw '{}' beam width must be >= 1", j.name),
                    });
                }
            }
            jigsaws.push(j);
        }

        // Verify execute_jigsaws graph is acyclic.
        let mut j_color = vec![0u8; n_jigsaws]; // 0 = unvisited, 1 = visiting, 2 = done
        for idx in 0..n_jigsaws {
            if j_color[idx] == 0 {
                validate_jigsaw_exec_acyclic(&jigsaws, idx, &mut j_color)?;
            }
        }

        // Validate execution_order.
        let mut seen_exec = vec![false; n_jigsaws];
        for &jid in &self.execution_order {
            if jid.0 >= n_jigsaws || seen_exec[jid.0] {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("invalid or duplicate jigsaw {} in execution_order", jid.0),
                });
            }
            seen_exec[jid.0] = true;
        }

        // Validate template_states integrity and acyclicity.
        for (idx, st) in self.template_states.as_slice().iter().enumerate() {
            if st.id != StateId(idx) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("template state at index {idx} has mismatched id {}", st.id),
                });
            }
            if !st.p.is_finite() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("template state {} has non-finite four-vector", st.id),
                });
            }
            for &fid in &st.frames {
                if fid.0 >= n_frames {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("template state {} frame {} out of range", st.id, fid.0),
                    });
                }
            }
            if let Some(pj) = st.parent_jigsaw {
                if pj.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "template state {} parent_jigsaw {} out of range",
                            st.id, pj.0
                        ),
                    });
                }
            }
            if let Some(cj) = st.child_jigsaw {
                if cj.0 >= n_jigsaws {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "template state {} child_jigsaw {} out of range",
                            st.id, cj.0
                        ),
                    });
                }
            }
            for &eid in &st.elements {
                if eid.0 >= n_states || eid == st.id {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("template state {} has invalid element {}", st.id, eid.0),
                    });
                }
            }
        }
        let mut st_color = vec![0u8; n_states];
        for idx in 0..n_states {
            if st_color[idx] == 0 {
                validate_state_elements_acyclic(&self.template_states, idx, &mut st_color)?;
            }
        }
        let mut mm_color = vec![0u8; n_states];
        for idx in 0..n_states {
            if mm_color[idx] == 0 {
                validate_state_min_mass_acyclic(
                    &self.template_states,
                    &jigsaws,
                    idx,
                    &mut mm_color,
                )?;
            }
        }

        // Validate ungrouped_visible_states.
        for &sid in &self.ungrouped_visible_states {
            if sid.0 >= n_states {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("ungrouped visible state {} out of range", sid.0),
                });
            }
            let st = self.template_states.get(sid);
            if st.frames.len() != 1 {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "ungrouped visible state {} must cover exactly 1 frame",
                        sid.0
                    ),
                });
            }
            let f = &self.frames[st.frames[0].0];
            if !f.kind.is_visible() || f.group.is_some() {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "ungrouped visible state {} references non-ungrouped-visible frame '{}'",
                        sid.0, f.name
                    ),
                });
            }
        }

        Ok(LabTree {
            tree_uid: next_tree_uid(),
            lab_frame: self.lab_frame,
            frames: self.frames,
            groups: self.groups,
            tree_group_order: self.tree_group_order,
            jigsaws,
            execution_order: self.execution_order,
            template_states: self.template_states,
            ungrouped_visible_states: self.ungrouped_visible_states,
            max_combinatoric_trials: self.max_combinatoric_trials,
        })
    }
}

fn validate_jigsaw_exec_acyclic(
    jigsaws: &[Jigsaw],
    idx: usize,
    color: &mut [u8],
) -> Result<(), RjrError> {
    color[idx] = 1;
    for &ej in &jigsaws[idx].execute_jigsaws {
        match color[ej.0] {
            1 => {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("cycle in execute_jigsaws involving '{}'", jigsaws[idx].name),
                });
            }
            0 => validate_jigsaw_exec_acyclic(jigsaws, ej.0, color)?,
            _ => {}
        }
    }
    color[idx] = 2;
    Ok(())
}

fn validate_state_elements_acyclic(
    store: &StateStore,
    idx: usize,
    color: &mut [u8],
) -> Result<(), RjrError> {
    color[idx] = 1;
    for &eid in &store.get(StateId(idx)).elements {
        match color[eid.0] {
            1 => {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("cycle in state elements involving state {idx}"),
                });
            }
            0 => validate_state_elements_acyclic(store, eid.0, color)?,
            _ => {}
        }
    }
    color[idx] = 2;
    Ok(())
}

fn validate_state_min_mass_acyclic(
    store: &StateStore,
    jigsaws: &[Jigsaw],
    idx: usize,
    color: &mut [u8],
) -> Result<(), RjrError> {
    color[idx] = 1;
    if let Some(cj) = store.get(StateId(idx)).child_jigsaw {
        for &csid in &jigsaws[cj.0].child_states {
            match color[csid.0] {
                1 => {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!("cycle in state child_jigsaw graph involving state {idx}"),
                    });
                }
                0 => validate_state_min_mass_acyclic(store, jigsaws, csid.0, color)?,
                _ => {}
            }
        }
    }
    color[idx] = 2;
    Ok(())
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
