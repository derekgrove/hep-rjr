//! Topology introspection, Graphviz DOT & Mermaid diagram exporters, human-readable
//! summaries, and declarative name-based [`TreeSpec`] configuration loader/exporter.

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::engine::frame::{FrameId, FrameKind, LabTree, TreeBuilder};
use crate::engine::group::{Group, GroupKind};
use crate::engine::jigsaw::{
    CombinatoricSearchMode, JigsawId, JigsawKind, DEFAULT_MAX_COMBINATORIC_TRIALS,
};
use crate::engine::solve::SolvedTree;
use crate::engine::state::Charge;
use crate::error::RjrError;
use crate::lorentz::Vec3;

fn escape_dot(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            other => out.push(other),
        }
    }
    out
}

fn escape_mermaid(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("#quot;"),
            '\n' | '\r' => out.push(' '),
            other => out.push(other),
        }
    }
    out
}

fn frame_kind_label(kind: FrameKind) -> &'static str {
    match kind {
        FrameKind::Lab => "Lab",
        FrameKind::Decay => "Decay",
        FrameKind::Visible => "Visible",
        FrameKind::Invisible => "Invisible",
        FrameKind::SelfAssembling => "SelfAssembling",
    }
}

fn frame_dot_style(kind: FrameKind, generated: bool) -> (&'static str, &'static str, &'static str) {
    match (kind, generated) {
        (FrameKind::Lab, _) => ("doubleoctagon", "filled", "#e2e8f0"),
        (FrameKind::Decay, false) => ("ellipse", "filled", "#dbeafe"),
        (FrameKind::Decay, true) => ("ellipse", "filled,bold", "#bfdbfe"),
        (FrameKind::SelfAssembling, _) => ("hexagon", "filled", "#ede9fe"),
        (FrameKind::Visible, false) => ("box", "filled,rounded", "#dcfce7"),
        (FrameKind::Visible, true) => ("box", "filled,rounded,bold", "#bbf7d0"),
        (FrameKind::Invisible, _) => ("box", "filled,dashed", "#fee2e2"),
    }
}

fn jigsaw_kind_summary(kind: &JigsawKind) -> String {
    match kind {
        JigsawKind::SetMassInv => "SetMassInv".to_owned(),
        JigsawKind::SetRapidityInv { .. } => "SetRapidityInv".to_owned(),
        JigsawKind::MinMassesSqInv { n_pairs } => format!("MinMassesSqInv({n_pairs})"),
        JigsawKind::ContraBoostInv => "ContraBoostInv".to_owned(),
        JigsawKind::CombinedCBInv { n_cb } => format!("CombinedCBInv({n_cb})"),
        JigsawKind::MinMassDiffInv { n_pairs } => format!("MinMassDiffInv({n_pairs})"),
        JigsawKind::MaxProbBreitWignerInv { pole_masses, .. } => {
            format!("MaxProbBreitWignerInv({})", pole_masses.len())
        }
        JigsawKind::MinMassesSqComb {
            n_comb,
            n_mass,
            transverse,
            ..
        } => {
            if *transverse {
                format!("MinMassesSqComb({n_comb}x{n_mass}, T)")
            } else {
                format!("MinMassesSqComb({n_comb}x{n_mass})")
            }
        }
        JigsawKind::MinMassesComb { transverse, .. } => {
            if *transverse {
                "MinMassesComb(T)".to_owned()
            } else {
                "MinMassesComb".to_owned()
            }
        }
        JigsawKind::MinMassChi2Comb {
            n_comb,
            n_mass,
            transverse,
            ..
        } => {
            if *transverse {
                format!("MinMassChi2Comb({n_comb}x{n_mass}, T)")
            } else {
                format!("MinMassChi2Comb({n_comb}x{n_mass})")
            }
        }
        JigsawKind::MinMassDiffComb {
            n_comb,
            n_mass,
            transverse,
            ..
        } => {
            if *transverse {
                format!("MinMassDiffComb({n_comb}x{n_mass}, T)")
            } else {
                format!("MinMassDiffComb({n_comb}x{n_mass})")
            }
        }
        JigsawKind::MaxProbBreitWignerComb {
            n_comb,
            n_mass,
            transverse,
            ..
        } => {
            if *transverse {
                format!("MaxProbBreitWignerComb({n_comb}x{n_mass}, T)")
            } else {
                format!("MaxProbBreitWignerComb({n_comb}x{n_mass})")
            }
        }
        JigsawKind::CustomInv { rule_name, .. } => match rule_name {
            Some(n) => format!("CustomInv({n})"),
            None => "CustomInv".to_owned(),
        },
        JigsawKind::CustomComb {
            rule_name,
            transverse,
            ..
        } => match (rule_name, *transverse) {
            (Some(n), true) => format!("CustomComb({n}, T)"),
            (Some(n), false) => format!("CustomComb({n})"),
            (None, true) => "CustomComb(T)".to_owned(),
            (None, false) => "CustomComb".to_owned(),
        },
    }
}

impl LabTree {
    /// Renders this topology as a valid Graphviz DOT directed graph showing the
    /// frame hierarchy (shape- and color-coded by [`FrameKind`]), group
    /// membership clusters, and jigsaw execution / nesting edges.
    pub fn to_dot(&self) -> String {
        let mut out = String::new();
        let lab_name = escape_dot(&self.frames[self.lab_frame.0].name);
        let _ = writeln!(out, "digraph \"{lab_name}\" {{");
        let _ = writeln!(out, "  rankdir=TB;");
        let _ = writeln!(out, "  node [fontname=\"Helvetica\", fontsize=10];");
        let _ = writeln!(out, "  edge [fontname=\"Helvetica\", fontsize=9];");

        // Top-level rank map for jigsaw execution order labels.
        let mut top_order: BTreeMap<JigsawId, usize> = BTreeMap::new();
        for (pos, &jid) in self.execution_order.iter().enumerate() {
            top_order.insert(jid, pos + 1);
        }

        // Frame nodes.
        for f in &self.frames {
            let (shape, style, fill) = frame_dot_style(f.kind, false);
            let mut label = format!("{}\\n[{}]", escape_dot(&f.name), frame_kind_label(f.kind));
            if let Some(gid) = f.group {
                let _ = write!(label, "\\ngroup: {}", escape_dot(self.groups[gid.0].name()));
            }
            if f.kind.is_invisible() && f.min_mass != 0.0 {
                let _ = write!(label, "\\nmin_m = {}", f.min_mass);
            }
            if f.kind.is_visible() && f.charge != Charge::ZERO {
                let _ = write!(label, "\\nQ = {}", f.charge);
            }
            let _ = writeln!(
                out,
                "  f{} [label=\"{label}\", shape={shape}, style=\"{style}\", fillcolor=\"{fill}\"];",
                f.id.0
            );
        }

        // Parent -> child decay tree edges.
        for f in &self.frames {
            for &c in &f.children {
                let _ = writeln!(out, "  f{} -> f{};", f.id.0, c.0);
            }
        }

        // Disjoint group clusters.
        for g in &self.groups {
            let (kind_str, color) = match g.kind() {
                GroupKind::Combinatoric => ("Combinatoric", "#15803d"),
                GroupKind::Invisible => ("Invisible", "#b91c1c"),
            };
            let _ = writeln!(out, "  subgraph cluster_group_{} {{", g.id().0);
            let _ = writeln!(
                out,
                "    label=\"Group: {} ({kind_str})\";",
                escape_dot(g.name())
            );
            let _ = writeln!(out, "    style=dashed;");
            let _ = writeln!(out, "    color=\"{color}\";");
            for &fid in g.frames() {
                let _ = writeln!(out, "    f{};", fid.0);
            }
            let _ = writeln!(out, "  }}");
        }

        // Jigsaws & execution order cluster.
        if !self.jigsaws.is_empty() {
            let _ = writeln!(out, "  subgraph cluster_jigsaws {{");
            let _ = writeln!(out, "    label=\"Jigsaws (Execution Order)\";");
            let _ = writeln!(out, "    style=dotted;");
            let _ = writeln!(out, "    color=\"#b45309\";");
            for j in &self.jigsaws {
                let badge = match top_order.get(&j.id) {
                    Some(ord) => format!("#{ord}"),
                    None => "nested".to_owned(),
                };
                let kind_str = jigsaw_kind_summary(&j.kind);
                let _ = writeln!(
                    out,
                    "    j{} [label=\"[{badge}] {}\\n{}\", shape=component, style=filled, fillcolor=\"#fef3c7\"];",
                    j.id.0,
                    escape_dot(&j.name),
                    escape_dot(&kind_str)
                );
            }
            for win in self.execution_order.windows(2) {
                let _ = writeln!(
                    out,
                    "    j{} -> j{} [style=dashed, color=\"#b45309\", label=\"next\"];",
                    win[0].0, win[1].0
                );
            }
            for j in &self.jigsaws {
                for &nested in &j.execute_jigsaws {
                    let _ = writeln!(
                        out,
                        "    j{} -> j{} [style=dotted, color=\"#7c3aed\", label=\"nested\"];",
                        j.id.0, nested.0
                    );
                }
            }
            let _ = writeln!(out, "  }}");

            // Link each jigsaw to the frames it resolves without constraining tree ranks.
            for j in &self.jigsaws {
                let mut targets = BTreeSet::new();
                for slot in &j.child_frames {
                    for &fid in slot {
                        targets.insert(fid);
                    }
                }
                for fid in targets {
                    let _ = writeln!(
                        out,
                        "  j{} -> f{} [style=dotted, color=\"#64748b\", constraint=false];",
                        j.id.0, fid.0
                    );
                }
            }
        }

        let _ = writeln!(out, "}}");
        out
    }

    /// Renders this topology as a valid Mermaid `flowchart TD` diagram showing
    /// the frame tree, group subgraphs, and jigsaw execution / nesting order.
    pub fn to_mermaid(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "flowchart TD");
        let _ = writeln!(
            out,
            "  classDef lab fill:#e2e8f0,stroke:#334155,stroke-width:2px;"
        );
        let _ = writeln!(out, "  classDef decay fill:#dbeafe,stroke:#1d4ed8;");
        let _ = writeln!(out, "  classDef sa fill:#ede9fe,stroke:#6d28d9;");
        let _ = writeln!(out, "  classDef vis fill:#dcfce7,stroke:#15803d;");
        let _ = writeln!(
            out,
            "  classDef inv fill:#fee2e2,stroke:#b91c1c,stroke-dasharray: 4 3;"
        );
        let _ = writeln!(out, "  classDef jigsaw fill:#fef3c7,stroke:#b45309;");

        let mut top_order: BTreeMap<JigsawId, usize> = BTreeMap::new();
        for (pos, &jid) in self.execution_order.iter().enumerate() {
            top_order.insert(jid, pos + 1);
        }

        // Frame nodes.
        for f in &self.frames {
            let name = escape_mermaid(&f.name);
            let kind = frame_kind_label(f.kind);
            let node_decl = match f.kind {
                FrameKind::Lab => format!("f{}([\"{name} ({kind})\"])", f.id.0),
                FrameKind::Decay => format!("f{}(\"{name} ({kind})\")", f.id.0),
                FrameKind::SelfAssembling => format!("f{}{{{{\"{name} ({kind})\"}}}}", f.id.0),
                FrameKind::Visible | FrameKind::Invisible => {
                    format!("f{}[\"{name} ({kind})\"]", f.id.0)
                }
            };
            let class_name = match f.kind {
                FrameKind::Lab => "lab",
                FrameKind::Decay => "decay",
                FrameKind::SelfAssembling => "sa",
                FrameKind::Visible => "vis",
                FrameKind::Invisible => "inv",
            };
            let _ = writeln!(out, "  {node_decl}:::{class_name}");
        }

        // Tree edges.
        for f in &self.frames {
            for &c in &f.children {
                let _ = writeln!(out, "  f{} --> f{}", f.id.0, c.0);
            }
        }

        // Group subgraphs.
        for g in &self.groups {
            let kind_str = match g.kind() {
                GroupKind::Combinatoric => "Combinatoric",
                GroupKind::Invisible => "Invisible",
            };
            let _ = writeln!(
                out,
                "  subgraph g{}[\"Group: {} ({kind_str})\"]",
                g.id().0,
                escape_mermaid(g.name())
            );
            for &fid in g.frames() {
                let _ = writeln!(out, "    f{}", fid.0);
            }
            let _ = writeln!(out, "  end");
        }

        // Jigsaw subgraph.
        if !self.jigsaws.is_empty() {
            let _ = writeln!(out, "  subgraph jigsaws[\"Jigsaws (Execution Order)\"]");
            for j in &self.jigsaws {
                let badge = match top_order.get(&j.id) {
                    Some(ord) => format!("#{ord}"),
                    None => "nested".to_owned(),
                };
                let kind_str = escape_mermaid(&jigsaw_kind_summary(&j.kind));
                let _ = writeln!(
                    out,
                    "    j{}[\"[{badge}] {} ({kind_str})\"]:::jigsaw",
                    j.id.0,
                    escape_mermaid(&j.name)
                );
            }
            for win in self.execution_order.windows(2) {
                let _ = writeln!(out, "    j{} -.->|\"next\"| j{}", win[0].0, win[1].0);
            }
            for j in &self.jigsaws {
                for &nested in &j.execute_jigsaws {
                    let _ = writeln!(out, "    j{} ==>|\"nested\"| j{}", j.id.0, nested.0);
                }
            }
            let _ = writeln!(out, "  end");

            for j in &self.jigsaws {
                let mut targets = BTreeSet::new();
                for slot in &j.child_frames {
                    for &fid in slot {
                        targets.insert(fid);
                    }
                }
                for fid in targets {
                    let _ = writeln!(out, "  j{} -.-> f{}", j.id.0, fid.0);
                }
            }
        }

        out
    }

    /// Returns a human-readable multi-line topology summary listing the frame
    /// hierarchy, groups, constraints, jigsaws, execution order, and nested
    /// dependencies.
    pub fn summary(&self) -> String {
        let mut out = String::new();
        let lab_name = &self.frames[self.lab_frame.0].name;
        let _ = writeln!(
            out,
            "LabTree '{}' ({} frames, {} groups, {} jigsaws, max_trials={})",
            lab_name,
            self.frames.len(),
            self.groups.len(),
            self.jigsaws.len(),
            self.max_combinatoric_trials
        );

        let _ = writeln!(out, "Frames:");
        self.write_frame_summary_dfs(self.lab_frame, 1, &mut out);

        if !self.groups.is_empty() {
            let _ = writeln!(out, "Groups:");
            for g in &self.groups {
                let kind_str = match g.kind() {
                    GroupKind::Combinatoric => "Combinatoric",
                    GroupKind::Invisible => "Invisible",
                };
                let _ = write!(out, "  - {} [{kind_str}]: ", g.name());
                match g {
                    Group::Combinatoric(cg) => {
                        for (idx, (&fid, c)) in cg.frames.iter().zip(&cg.constraints).enumerate() {
                            if idx > 0 {
                                let _ = write!(out, ", ");
                            }
                            let mode = if c.exclusive { "exact" } else { "min" };
                            let _ = write!(
                                out,
                                "{} ({mode}={})",
                                self.frames[fid.0].name, c.min_elements
                            );
                        }
                    }
                    Group::Invisible(ig) => {
                        for (idx, &fid) in ig.frames.iter().enumerate() {
                            if idx > 0 {
                                let _ = write!(out, ", ");
                            }
                            let _ = write!(out, "{}", self.frames[fid.0].name);
                        }
                    }
                }
                let _ = writeln!(out);
            }
        }

        if !self.jigsaws.is_empty() {
            let _ = writeln!(out, "Jigsaws:");
            for j in &self.jigsaws {
                let kind_str = jigsaw_kind_summary(&j.kind);
                let g_name = self.groups[j.group.0].name();
                let _ = write!(out, "  - {} [{kind_str}, group={g_name}]", j.name);
                if j.search_mode != CombinatoricSearchMode::Exhaustive {
                    let _ = write!(out, " search={:?}", j.search_mode);
                }
                if !j.execute_jigsaws.is_empty() {
                    let nested_names: Vec<&str> = j
                        .execute_jigsaws
                        .iter()
                        .map(|nid| self.jigsaws[nid.0].name.as_str())
                        .collect();
                    let _ = write!(out, " nests=[{}]", nested_names.join(", "));
                }
                if !j.dependency_jigsaws.is_empty() {
                    let dep_names: Vec<&str> = j
                        .dependency_jigsaws
                        .iter()
                        .map(|did| self.jigsaws[did.0].name.as_str())
                        .collect();
                    let _ = write!(out, " deps=[{}]", dep_names.join(", "));
                }
                let _ = writeln!(out);
            }
        }

        let _ = writeln!(out, "Execution Order:");
        for (idx, &jid) in self.execution_order.iter().enumerate() {
            self.write_exec_order_dfs(jid, &format!("{}", idx + 1), 1, &mut out);
        }

        out
    }

    fn write_frame_summary_dfs(&self, fid: FrameId, indent: usize, out: &mut String) {
        let f = &self.frames[fid.0];
        for _ in 0..indent {
            out.push_str("  ");
        }
        let _ = write!(out, "{} [{}]", f.name, frame_kind_label(f.kind));
        if let Some(gid) = f.group {
            let _ = write!(out, " group={}", self.groups[gid.0].name());
        }
        if f.kind.is_invisible() && f.min_mass != 0.0 {
            let _ = write!(out, " min_mass={}", f.min_mass);
        }
        if f.kind.is_visible() && f.charge != Charge::ZERO {
            let _ = write!(out, " charge={}", f.charge);
        }
        let _ = writeln!(out);
        for &c in &f.children {
            self.write_frame_summary_dfs(c, indent + 1, out);
        }
    }

    fn write_exec_order_dfs(&self, jid: JigsawId, prefix: &str, indent: usize, out: &mut String) {
        let j = &self.jigsaws[jid.0];
        for _ in 0..indent {
            out.push_str("  ");
        }
        let _ = writeln!(
            out,
            "{prefix}. {} ({})",
            j.name,
            jigsaw_kind_summary(&j.kind)
        );
        for (idx, &nested) in j.execute_jigsaws.iter().enumerate() {
            self.write_exec_order_dfs(nested, &format!("{prefix}.{}", idx + 1), indent + 1, out);
        }
    }

    /// Exports this [`LabTree`] as a declarative, name-based [`TreeSpec`].
    ///
    /// Returns [`RjrError::InvalidConfiguration`] if the tree contains custom
    /// trait-object jigsaws (`CustomInv` / `CustomComb`) or non-unique frame /
    /// group names.
    pub fn to_spec(&self) -> Result<TreeSpec, RjrError> {
        let mut frame_names = BTreeSet::new();
        for f in &self.frames {
            if !frame_names.insert(f.name.as_str()) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("cannot export TreeSpec: duplicate frame name '{}'", f.name),
                });
            }
        }
        let mut group_names = BTreeSet::new();
        for g in &self.groups {
            if !group_names.insert(g.name()) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!(
                        "cannot export TreeSpec: duplicate group name '{}'",
                        g.name()
                    ),
                });
            }
        }

        let lab_spec = &self.frames[self.lab_frame.0];
        let lab = lab_spec.name.clone();
        let lab_title = (lab_spec.title != lab_spec.name).then(|| lab_spec.title.clone());

        // Emit non-lab frames in DFS parent-before-child order.
        let mut frames = Vec::with_capacity(self.frames.len().saturating_sub(1));
        let mut stack = vec![self.lab_frame];
        let mut ordered = Vec::with_capacity(self.frames.len());
        while let Some(fid) = stack.pop() {
            ordered.push(fid);
            for &c in self.frames[fid.0].children.iter().rev() {
                stack.push(c);
            }
        }
        for fid in ordered {
            if fid == self.lab_frame {
                continue;
            }
            let f = &self.frames[fid.0];
            let parent_id = f.parent.ok_or_else(|| RjrError::InvalidTopology {
                message: format!("non-lab frame '{}' has no parent", f.name),
            })?;
            frames.push(FrameSpecEntry {
                name: f.name.clone(),
                title: (f.title != f.name).then(|| f.title.clone()),
                kind: f.kind,
                parent: self.frames[parent_id.0].name.clone(),
                min_mass: f.min_mass,
                charge: f.charge,
            });
        }

        let mut groups = Vec::with_capacity(self.groups.len());
        for g in &self.groups {
            let g_frames: Vec<String> = g
                .frames()
                .iter()
                .map(|fid| self.frames[fid.0].name.clone())
                .collect();
            let constraints = match g {
                Group::Combinatoric(cg) => cg
                    .frames
                    .iter()
                    .zip(&cg.constraints)
                    .map(|(&fid, c)| FrameConstraintSpec {
                        frame: self.frames[fid.0].name.clone(),
                        min_elements: c.min_elements,
                        exclusive: c.exclusive,
                    })
                    .collect(),
                Group::Invisible(_) => Vec::new(),
            };
            groups.push(GroupSpecEntry {
                name: g.name().to_owned(),
                kind: g.kind(),
                frames: g_frames,
                constraints,
            });
        }

        let mut jigsaws = Vec::with_capacity(self.jigsaws.len());
        for j in &self.jigsaws {
            let (kind_spec, transverse, transverse_axis) = match &j.kind {
                JigsawKind::SetMassInv => (JigsawKindSpec::SetMassInv, false, None),
                JigsawKind::SetRapidityInv { axis } => (
                    JigsawKindSpec::SetRapidityInv {
                        axis: (*axis != Vec3::Z_AXIS).then_some(*axis),
                    },
                    false,
                    None,
                ),
                JigsawKind::MinMassesSqInv { n_pairs } => (
                    JigsawKindSpec::MinMassesSqInv { n_pairs: *n_pairs },
                    false,
                    None,
                ),
                JigsawKind::ContraBoostInv => (JigsawKindSpec::ContraBoostInv, false, None),
                JigsawKind::CombinedCBInv { n_cb } => {
                    (JigsawKindSpec::CombinedCBInv { n_cb: *n_cb }, false, None)
                }
                JigsawKind::MinMassDiffInv { n_pairs } => (
                    JigsawKindSpec::MinMassDiffInv { n_pairs: *n_pairs },
                    false,
                    None,
                ),
                JigsawKind::MaxProbBreitWignerInv {
                    pole_masses,
                    widths,
                } => (
                    JigsawKindSpec::MaxProbBreitWignerInv {
                        pole_masses: pole_masses.clone(),
                        widths: widths.clone(),
                    },
                    false,
                    None,
                ),
                JigsawKind::MinMassesSqComb {
                    n_comb,
                    n_mass,
                    transverse,
                    transverse_axis,
                } => (
                    JigsawKindSpec::MinMassesSqComb {
                        n_comb: *n_comb,
                        n_mass: *n_mass,
                    },
                    *transverse,
                    (*transverse).then_some(*transverse_axis),
                ),
                JigsawKind::MinMassesComb {
                    transverse,
                    transverse_axis,
                } => (
                    JigsawKindSpec::MinMassesComb,
                    *transverse,
                    (*transverse).then_some(*transverse_axis),
                ),
                JigsawKind::MinMassChi2Comb {
                    n_comb,
                    n_mass,
                    pole_masses,
                    sigmas,
                    transverse,
                    transverse_axis,
                } => (
                    JigsawKindSpec::MinMassChi2Comb {
                        n_comb: *n_comb,
                        n_mass: *n_mass,
                        pole_masses: pole_masses.clone(),
                        sigmas: sigmas.clone(),
                    },
                    *transverse,
                    (*transverse).then_some(*transverse_axis),
                ),
                JigsawKind::MinMassDiffComb {
                    n_comb,
                    n_mass,
                    transverse,
                    transverse_axis,
                } => (
                    JigsawKindSpec::MinMassDiffComb {
                        n_comb: *n_comb,
                        n_mass: *n_mass,
                    },
                    *transverse,
                    (*transverse).then_some(*transverse_axis),
                ),
                JigsawKind::MaxProbBreitWignerComb {
                    n_comb,
                    n_mass,
                    pole_masses,
                    widths,
                    transverse,
                    transverse_axis,
                } => (
                    JigsawKindSpec::MaxProbBreitWignerComb {
                        n_comb: *n_comb,
                        n_mass: *n_mass,
                        pole_masses: pole_masses.clone(),
                        widths: widths.clone(),
                    },
                    *transverse,
                    (*transverse).then_some(*transverse_axis),
                ),
                JigsawKind::CustomInv { .. } | JigsawKind::CustomComb { .. } => {
                    return Err(RjrError::InvalidConfiguration {
                        message: format!(
                            "TreeSpec only supports built-in jigsaw kinds; jigsaw '{}' is custom",
                            j.name
                        ),
                    });
                }
            };

            let mut visible_frames = Vec::new();
            let mut dependency_frames = Vec::new();
            let mut mass_frames = Vec::new();
            let mut invisible_frames = Vec::new();
            let mut comb_frames = Vec::new();
            let mut object_frames = Vec::new();

            if j.is_invisible() {
                let n_vis = j.n_vis_slots();
                let mut any_vis = false;
                let mut any_dep = false;
                let mut vis_slots = vec![Vec::new(); n_vis];
                let mut dep_slots = vec![Vec::new(); n_vis];
                for slot in 0..n_vis {
                    let has_non_vis = j.dep_frames[slot]
                        .iter()
                        .any(|fid| !self.frames[fid.0].kind.is_visible());
                    let names: Vec<String> = j.dep_frames[slot]
                        .iter()
                        .map(|fid| self.frames[fid.0].name.clone())
                        .collect();
                    if !names.is_empty() {
                        if has_non_vis {
                            dep_slots[slot] = names;
                            any_dep = true;
                        } else {
                            vis_slots[slot] = names;
                            any_vis = true;
                        }
                    }
                }
                if any_vis {
                    visible_frames = vis_slots;
                }
                if any_dep {
                    dependency_frames = dep_slots;
                }

                let mut any_mass = false;
                let mut mass_slots = vec![Vec::new(); n_vis];
                for (slot, mass_slot) in mass_slots.iter_mut().enumerate() {
                    let names: Vec<String> = j.dep_frames[n_vis + slot]
                        .iter()
                        .map(|fid| self.frames[fid.0].name.clone())
                        .collect();
                    if !names.is_empty() {
                        *mass_slot = names;
                        any_mass = true;
                    }
                }
                if any_mass {
                    mass_frames = mass_slots;
                }

                if j.n_children() > 1 {
                    invisible_frames = j
                        .child_frames
                        .iter()
                        .map(|slot| {
                            slot.iter()
                                .map(|fid| self.frames[fid.0].name.clone())
                                .collect()
                        })
                        .collect();
                }
            } else {
                comb_frames = j
                    .child_frames
                    .iter()
                    .map(|slot| {
                        slot.iter()
                            .map(|fid| self.frames[fid.0].name.clone())
                            .collect()
                    })
                    .collect();
                object_frames = j
                    .dep_frames
                    .iter()
                    .map(|slot| {
                        slot.iter()
                            .map(|fid| self.frames[fid.0].name.clone())
                            .collect()
                    })
                    .collect();
            }

            let comb_charges = if j.charge_for_child.iter().any(Option::is_some) {
                j.charge_for_child.clone()
            } else {
                Vec::new()
            };
            let object_charges = if j.charge_for_object.iter().any(Option::is_some) {
                j.charge_for_object.clone()
            } else {
                Vec::new()
            };
            let required_tags = if j.required_tags_for_child.iter().any(|&t| t != 0) {
                j.required_tags_for_child.clone()
            } else {
                Vec::new()
            };
            let forbidden_tags = if j.forbidden_tags_for_child.iter().any(|&t| t != 0) {
                j.forbidden_tags_for_child.clone()
            } else {
                Vec::new()
            };

            jigsaws.push(JigsawSpecEntry {
                name: j.name.clone(),
                group: self.groups[j.group.0].name().to_owned(),
                kind: kind_spec,
                visible_frames,
                dependency_frames,
                mass_frames,
                invisible_frames,
                comb_frames,
                object_frames,
                transverse,
                transverse_axis,
                comb_charges,
                object_charges,
                required_tags,
                forbidden_tags,
                search_mode: j.search_mode,
            });
        }

        Ok(TreeSpec {
            lab,
            lab_title,
            max_combinatoric_trials: (self.max_combinatoric_trials
                != DEFAULT_MAX_COMBINATORIC_TRIALS)
                .then_some(self.max_combinatoric_trials),
            frames,
            groups,
            jigsaws,
        })
    }

    /// Builds and validates a [`LabTree`] from a declarative [`TreeSpec`].
    pub fn from_spec(spec: &TreeSpec) -> Result<Self, RjrError> {
        spec.build()
    }
}

impl SolvedTree {
    /// Renders this reconstructed event tree as a valid Graphviz DOT graph
    /// annotated with per-frame reconstructed invariant masses (`M`), lab
    /// transverse momenta (`pT`), edge Lorentz factors (`gamma`), and all
    /// dynamically assembled [`FrameKind::SelfAssembling`] leaves.
    pub fn to_dot(&self) -> String {
        let mut out = String::new();
        let lab_id = self.lab_frame();
        let lab_name = self.frame(lab_id).map_or("SolvedTree", |f| f.name.as_str());
        let _ = writeln!(out, "digraph \"{}_solved\" {{", escape_dot(lab_name));
        let _ = writeln!(out, "  rankdir=TB;");
        let _ = writeln!(out, "  node [fontname=\"Helvetica\", fontsize=10];");
        let _ = writeln!(out, "  edge [fontname=\"Helvetica\", fontsize=9];");

        // Traverse active post-assembly tree reachable from `lab_id` so replaced
        // pre-assembly placeholders are not duplicated alongside generated leaves.
        let mut active = Vec::new();
        let mut visited = BTreeSet::new();
        let mut stack = vec![lab_id];
        while let Some(fid) = stack.pop() {
            if !visited.insert(fid) {
                continue;
            }
            active.push(fid);
            if let Ok(sf) = self.frame(fid) {
                for &c in sf.children.iter().rev() {
                    stack.push(c);
                }
            }
        }

        for &fid in &active {
            let Ok(sf) = self.frame(fid) else { continue };
            let (shape, style, fill) = frame_dot_style(sf.kind, sf.is_generated);
            let mass = sf.p_in_prod.m();
            let pt = self.four_vector(fid).map_or(0.0, |v| v.pt());
            let gen_tag = if sf.is_generated { ", gen" } else { "" };
            let mut label = format!(
                "{}\\n[{}{gen_tag}]\\nM = {mass:.3}\\npT = {pt:.3}",
                escape_dot(&sf.name),
                frame_kind_label(sf.kind)
            );
            if sf.kind.is_visible() && sf.charge != Charge::ZERO {
                let _ = write!(label, "\\nQ = {}", sf.charge);
            }
            let _ = writeln!(
                out,
                "  f{} [label=\"{label}\", shape={shape}, style=\"{style}\", fillcolor=\"{fill}\"];",
                fid.0
            );
        }

        for &fid in &active {
            let Ok(sf) = self.frame(fid) else { continue };
            for &child_id in &sf.children {
                let gamma = self.gamma_in_parent(child_id).unwrap_or(1.0);
                let _ = writeln!(
                    out,
                    "  f{} -> f{} [label=\"gamma = {gamma:.3}\"];",
                    fid.0, child_id.0
                );
            }
        }

        let _ = writeln!(out, "}}");
        out
    }
}

/// Declarative specification of a single non-lab frame inside a [`TreeSpec`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FrameSpecEntry {
    /// Unique frame name.
    pub name: String,
    /// Optional display title (defaults to `name`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub title: Option<String>,
    /// Frame kind (`Decay`, `Visible`, `Invisible`, or `SelfAssembling`).
    pub kind: FrameKind,
    /// Name of the parent frame in the tree.
    pub parent: String,
    /// Minimum mass constraint for `Invisible` frames (defaults to `0.0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub min_mass: f64,
    /// Static electric charge for `Visible` frames (defaults to `0`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub charge: Charge,
}

/// Declarative per-frame multiplicity constraint inside a combinatoric [`GroupSpecEntry`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FrameConstraintSpec {
    /// Target visible frame name belonging to the enclosing group.
    pub frame: String,
    /// Minimum (or exact, if `exclusive`) element count required.
    pub min_elements: usize,
    /// Whether `min_elements` is an exact (`true`) or lower-bound (`false`) constraint.
    pub exclusive: bool,
}

/// Declarative specification of a frame group inside a [`TreeSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct GroupSpecEntry {
    /// Unique group name.
    pub name: String,
    /// Group kind (`Combinatoric` or `Invisible`).
    pub kind: GroupKind,
    /// Names of frames assigned to this group.
    pub frames: Vec<String>,
    /// Per-frame multiplicity constraints (for `Combinatoric` groups).
    #[cfg_attr(feature = "serde", serde(default))]
    pub constraints: Vec<FrameConstraintSpec>,
}

/// Built-in jigsaw algorithm specification used by [`JigsawSpecEntry`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum JigsawKindSpec {
    /// `RestFrames::SetMassInvJigsaw`.
    SetMassInv,
    /// `RestFrames::SetRapidityInvJigsaw` with optional custom longitudinal axis
    /// (defaults to [`Vec3::Z_AXIS`]).
    SetRapidityInv {
        /// Optional longitudinal axis.
        #[cfg_attr(
            feature = "serde",
            serde(default, skip_serializing_if = "Option::is_none")
        )]
        axis: Option<Vec3>,
    },
    /// `RestFrames::MinMassesSqInvJigsaw`.
    MinMassesSqInv {
        /// Number of `(visible, invisible)` pairs (`>= 2`).
        n_pairs: usize,
    },
    /// `RestFrames::ContraBoostInvJigsaw`.
    ContraBoostInv,
    /// `RestFrames::CombinedCBInvJigsaw`.
    CombinedCBInv {
        /// Number of contra-boost pairs (`2 * n_cb` slots).
        n_cb: usize,
    },
    /// `RestFrames::MinMassDiffInvJigsaw`.
    MinMassDiffInv {
        /// Number of `(visible, invisible)` pairs (`>= 2`).
        n_pairs: usize,
    },
    /// `RestFrames::MaxProbBreitWignerInvJigsaw`.
    MaxProbBreitWignerInv {
        /// Resonance pole masses (`>= 0`).
        pole_masses: Vec<f64>,
        /// Resonance widths (`> 0`).
        widths: Vec<f64>,
    },
    /// `RestFrames::MinMassesSqCombJigsaw`.
    MinMassesSqComb {
        /// Number of output partitions (`>= 2`).
        n_comb: usize,
        /// Number of object evaluation slots (`>= 1`).
        n_mass: usize,
    },
    /// `RestFrames::MinMassesCombJigsaw`.
    MinMassesComb,
    /// `RestFrames::MinMassChi2CombJigsaw`.
    MinMassChi2Comb {
        /// Number of output partitions (`>= 2`).
        n_comb: usize,
        /// Number of object evaluation slots (`>= 1`).
        n_mass: usize,
        /// Target masses per object slot.
        pole_masses: Vec<f64>,
        /// Mass uncertainties per object slot.
        sigmas: Vec<f64>,
    },
    /// `RestFrames::MinMassDiffCombJigsaw`.
    MinMassDiffComb {
        /// Number of output partitions (`>= 2`).
        n_comb: usize,
        /// Number of object evaluation slots (`>= 2`).
        n_mass: usize,
    },
    /// `RestFrames::MaxProbBreitWignerCombJigsaw`.
    MaxProbBreitWignerComb {
        /// Number of output partitions (`>= 2`).
        n_comb: usize,
        /// Number of object evaluation slots (`>= 1`).
        n_mass: usize,
        /// Resonance pole masses.
        pole_masses: Vec<f64>,
        /// Resonance widths.
        widths: Vec<f64>,
    },
}

/// Declarative specification of a jigsaw inside a [`TreeSpec`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct JigsawSpecEntry {
    /// Jigsaw name.
    pub name: String,
    /// Owning group name.
    pub group: String,
    /// Built-in jigsaw algorithm and parameters.
    pub kind: JigsawKindSpec,
    /// Visible dependency frame names per slot (for invisible jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub visible_frames: Vec<Vec<String>>,
    /// General visible+invisible dependency frame names per slot (for invisible jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub dependency_frames: Vec<Vec<String>>,
    /// Mass-frame dependency names per slot (for invisible jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub mass_frames: Vec<Vec<String>>,
    /// Invisible child frame names per slot (for multi-child invisible jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub invisible_frames: Vec<Vec<String>>,
    /// Combinatoric output frame names per partition slot (for combinatoric jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub comb_frames: Vec<Vec<String>>,
    /// Object evaluation frame names per slot (for combinatoric jigsaws).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub object_frames: Vec<Vec<String>>,
    /// Whether transverse projection mode is enabled (for combinatoric jigsaws).
    #[cfg_attr(feature = "serde", serde(default))]
    pub transverse: bool,
    /// Optional transverse projection axis (defaults to [`Vec3::Z_AXIS`] when `transverse` is `true`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub transverse_axis: Option<Vec3>,
    /// Optional electric charge constraints per combinatoric child slot.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub comb_charges: Vec<Option<Charge>>,
    /// Optional electric charge constraints per combinatoric object slot.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub object_charges: Vec<Option<Charge>>,
    /// Required metadata tag bitmasks per combinatoric child slot.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub required_tags: Vec<u64>,
    /// Forbidden metadata tag bitmasks per combinatoric child slot.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub forbidden_tags: Vec<u64>,
    /// Combinatoric search strategy (`Exhaustive` or `Beam`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub search_mode: CombinatoricSearchMode,
}

/// Declarative, human-readable, name-based configuration describing an entire
/// RJR [`LabTree`] without requiring internal numeric IDs.
///
/// Supports lossless round-tripping with [`LabTree::to_spec`] and JSON
/// import/export under the `serde` feature.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct TreeSpec {
    /// Name of the root [`FrameKind::Lab`] frame.
    pub lab: String,
    /// Optional custom display title for the root lab frame.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub lab_title: Option<String>,
    /// Optional cap on exhaustive combinatoric trials per jigsaw.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub max_combinatoric_trials: Option<usize>,
    /// Non-lab frames in the decay tree.
    pub frames: Vec<FrameSpecEntry>,
    /// Frame groups (`Combinatoric` and `Invisible`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub groups: Vec<GroupSpecEntry>,
    /// Built-in jigsaws attached to groups.
    #[cfg_attr(feature = "serde", serde(default))]
    pub jigsaws: Vec<JigsawSpecEntry>,
}

impl TreeSpec {
    /// Parses a [`TreeSpec`] from a JSON string (requires the `serde` feature).
    #[cfg(feature = "serde")]
    pub fn from_json_str(json: &str) -> Result<Self, RjrError> {
        serde_json::from_str(json).map_err(|e| RjrError::Io {
            message: format!("failed to parse TreeSpec JSON: {e}"),
        })
    }

    /// Serializes this [`TreeSpec`] as a compact JSON string (requires the `serde` feature).
    #[cfg(feature = "serde")]
    pub fn to_json_string(&self) -> Result<String, RjrError> {
        serde_json::to_string(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize TreeSpec: {e}"),
        })
    }

    /// Serializes this [`TreeSpec`] as a pretty-printed JSON string (requires the `serde` feature).
    #[cfg(feature = "serde")]
    pub fn to_json_pretty(&self) -> Result<String, RjrError> {
        serde_json::to_string_pretty(self).map_err(|e| RjrError::Io {
            message: format!("failed to serialize TreeSpec: {e}"),
        })
    }

    /// Validates and compiles this declarative specification into a [`LabTree`].
    pub fn build(&self) -> Result<LabTree, RjrError> {
        let mut b = TreeBuilder::new(&self.lab);
        let lab_id = b.lab_frame();
        if let Some(ref title) = self.lab_title {
            b.set_frame_title(lab_id, title)?;
        }
        if let Some(max_trials) = self.max_combinatoric_trials {
            b.set_max_combinatoric_trials(max_trials)?;
        }

        let mut frame_ids: BTreeMap<&str, FrameId> = BTreeMap::new();
        frame_ids.insert(self.lab.as_str(), lab_id);

        // Validate unique frame names before inserting.
        let mut seen_names = BTreeSet::new();
        seen_names.insert(self.lab.as_str());
        for f in &self.frames {
            if !seen_names.insert(f.name.as_str()) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("TreeSpec contains duplicate frame name '{}'", f.name),
                });
            }
            if f.kind == FrameKind::Lab {
                return Err(RjrError::InvalidTopology {
                    message: format!("TreeSpec frame '{}' cannot have FrameKind::Lab", f.name),
                });
            }
        }

        // Insert frames in parent-before-child order while preserving input order
        // whenever parents already precede children.
        let mut inserted = vec![false; self.frames.len()];
        let mut remaining = self.frames.len();
        while remaining > 0 {
            let mut progressed = false;
            for (idx, f) in self.frames.iter().enumerate() {
                if inserted[idx] {
                    continue;
                }
                let Some(&parent_id) = frame_ids.get(f.parent.as_str()) else {
                    continue;
                };
                let fid = match f.kind {
                    FrameKind::Decay => b.add_decay_frame(&f.name, parent_id)?,
                    FrameKind::Visible => b.add_visible_frame(&f.name, parent_id)?,
                    FrameKind::Invisible => b.add_invisible_frame(&f.name, parent_id)?,
                    FrameKind::SelfAssembling => b.add_self_assembling_frame(&f.name, parent_id)?,
                    FrameKind::Lab => unreachable!("checked above"),
                };
                if let Some(ref title) = f.title {
                    b.set_frame_title(fid, title)?;
                }
                if f.min_mass != 0.0 {
                    b.set_invisible_min_mass(fid, f.min_mass)?;
                }
                if f.charge != Charge::ZERO {
                    b.set_visible_charge(fid, f.charge)?;
                }
                frame_ids.insert(f.name.as_str(), fid);
                inserted[idx] = true;
                remaining -= 1;
                progressed = true;
            }
            if !progressed {
                let first_bad = self
                    .frames
                    .iter()
                    .enumerate()
                    .find(|(idx, _)| !inserted[*idx])
                    .map(|(_, f)| format!("'{}' (parent '{}')", f.name, f.parent))
                    .unwrap_or_default();
                return Err(RjrError::InvalidTopology {
                    message: format!("TreeSpec frame has unknown or cyclic parent: {first_bad}"),
                });
            }
        }

        let resolve_frame = |name: &str| -> Result<FrameId, RjrError> {
            frame_ids
                .get(name)
                .copied()
                .ok_or_else(|| RjrError::InvalidConfiguration {
                    message: format!("TreeSpec references unknown frame '{name}'"),
                })
        };

        // Groups and constraints.
        let mut group_ids = BTreeMap::new();
        for g in &self.groups {
            if group_ids.contains_key(g.name.as_str()) {
                return Err(RjrError::InvalidConfiguration {
                    message: format!("TreeSpec contains duplicate group name '{}'", g.name),
                });
            }
            let gid = match g.kind {
                GroupKind::Combinatoric => b.add_combinatoric_group(&g.name),
                GroupKind::Invisible => b.add_invisible_group(&g.name),
            };
            for fname in &g.frames {
                let fid = resolve_frame(fname)?;
                b.add_frame_to_group(gid, fid)?;
            }
            for c in &g.constraints {
                let fid = resolve_frame(&c.frame)?;
                b.set_min_elements(gid, fid, c.min_elements, c.exclusive)?;
            }
            group_ids.insert(g.name.as_str(), gid);
        }

        // Jigsaws.
        for j in &self.jigsaws {
            let gid = group_ids.get(j.group.as_str()).copied().ok_or_else(|| {
                RjrError::InvalidConfiguration {
                    message: format!(
                        "TreeSpec jigsaw '{}' references unknown group '{}'",
                        j.name, j.group
                    ),
                }
            })?;

            let (jid, is_invisible) = match &j.kind {
                JigsawKindSpec::SetMassInv => (b.add_set_mass_inv_jigsaw(&j.name, gid)?, true),
                JigsawKindSpec::SetRapidityInv { axis } => {
                    let id = b.add_set_rapidity_inv_jigsaw(&j.name, gid)?;
                    if let Some(a) = *axis {
                        b.set_rapidity_axis(id, a)?;
                    }
                    (id, true)
                }
                JigsawKindSpec::MinMassesSqInv { n_pairs } => (
                    b.add_min_masses_sq_inv_jigsaw(&j.name, gid, *n_pairs)?,
                    true,
                ),
                JigsawKindSpec::ContraBoostInv => {
                    (b.add_contra_boost_inv_jigsaw(&j.name, gid)?, true)
                }
                JigsawKindSpec::CombinedCBInv { n_cb } => {
                    (b.add_combined_cb_inv_jigsaw(&j.name, gid, *n_cb)?, true)
                }
                JigsawKindSpec::MinMassDiffInv { n_pairs } => (
                    b.add_min_mass_diff_inv_jigsaw(&j.name, gid, *n_pairs)?,
                    true,
                ),
                JigsawKindSpec::MaxProbBreitWignerInv {
                    pole_masses,
                    widths,
                } => (
                    b.add_max_prob_bw_inv_jigsaw(
                        &j.name,
                        gid,
                        pole_masses.clone(),
                        widths.clone(),
                    )?,
                    true,
                ),
                JigsawKindSpec::MinMassesSqComb { n_comb, n_mass } => (
                    b.add_min_masses_sq_comb_jigsaw(&j.name, gid, *n_comb, *n_mass)?,
                    false,
                ),
                JigsawKindSpec::MinMassesComb => {
                    (b.add_min_masses_comb_jigsaw(&j.name, gid)?, false)
                }
                JigsawKindSpec::MinMassChi2Comb {
                    n_comb,
                    n_mass,
                    pole_masses,
                    sigmas,
                } => (
                    b.add_min_mass_chi2_comb_jigsaw(
                        &j.name,
                        gid,
                        *n_comb,
                        *n_mass,
                        pole_masses.clone(),
                        sigmas.clone(),
                    )?,
                    false,
                ),
                JigsawKindSpec::MinMassDiffComb { n_comb, n_mass } => (
                    b.add_min_mass_diff_comb_jigsaw(&j.name, gid, *n_comb, *n_mass)?,
                    false,
                ),
                JigsawKindSpec::MaxProbBreitWignerComb {
                    n_comb,
                    n_mass,
                    pole_masses,
                    widths,
                } => (
                    b.add_max_prob_bw_comb_jigsaw(
                        &j.name,
                        gid,
                        *n_comb,
                        *n_mass,
                        pole_masses.clone(),
                        widths.clone(),
                    )?,
                    false,
                ),
            };

            if is_invisible {
                for (slot, names) in j.visible_frames.iter().enumerate() {
                    for fname in names {
                        b.add_inv_visible_frame(jid, resolve_frame(fname)?, slot)?;
                    }
                }
                for (slot, names) in j.dependency_frames.iter().enumerate() {
                    for fname in names {
                        b.add_inv_dependency_frame(jid, resolve_frame(fname)?, slot)?;
                    }
                }
                for (slot, names) in j.mass_frames.iter().enumerate() {
                    for fname in names {
                        b.add_inv_mass_frame(jid, resolve_frame(fname)?, slot)?;
                    }
                }
                for (slot, names) in j.invisible_frames.iter().enumerate() {
                    for fname in names {
                        b.add_inv_invisible_frame(jid, resolve_frame(fname)?, slot)?;
                    }
                }
            } else {
                for (slot, names) in j.comb_frames.iter().enumerate() {
                    for fname in names {
                        b.add_comb_frame(jid, resolve_frame(fname)?, slot)?;
                    }
                }
                for (slot, names) in j.object_frames.iter().enumerate() {
                    for fname in names {
                        b.add_object_frame(jid, resolve_frame(fname)?, slot)?;
                    }
                }
                if j.transverse {
                    b.set_jigsaw_transverse(jid, true, j.transverse_axis.unwrap_or(Vec3::Z_AXIS))?;
                }
                for (slot, q_opt) in j.comb_charges.iter().enumerate() {
                    if let Some(q) = *q_opt {
                        b.set_comb_charge(jid, slot, q)?;
                    }
                }
                for (slot, q_opt) in j.object_charges.iter().enumerate() {
                    if let Some(q) = *q_opt {
                        b.set_object_charge(jid, slot, q)?;
                    }
                }
                for (slot, &tags) in j.required_tags.iter().enumerate() {
                    if tags != 0 {
                        b.set_comb_required_tags(jid, slot, tags)?;
                    }
                }
                for (slot, &tags) in j.forbidden_tags.iter().enumerate() {
                    if tags != 0 {
                        b.set_comb_forbidden_tags(jid, slot, tags)?;
                    }
                }
                if j.search_mode != CombinatoricSearchMode::Exhaustive {
                    b.set_comb_search_mode(jid, j.search_mode)?;
                }
            }
        }

        b.build()
    }
}
