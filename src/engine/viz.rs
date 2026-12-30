//! Graphviz DOT and Mermaid diagram exporters and human-readable summaries.

use core::fmt::{self, Write as _};
use std::collections::BTreeSet;

use crate::engine::frame::{FrameId, FrameKind, FrameSpec, LabTree};
use crate::engine::group::GroupKind;
use crate::engine::jigsaw::{CombinatoricSearchMode, Jigsaw, JigsawId, JigsawKind};
use crate::engine::solve::SolvedTree;
use crate::engine::state::Charge;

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

/// Short description of a jigsaw kind, e.g. `MinMassesSqComb(2x2, T)`.
fn jigsaw_kind_summary(kind: &JigsawKind) -> String {
    let (name, parameters) = match kind {
        JigsawKind::SetMassInv => ("SetMassInv", None),
        JigsawKind::SetRapidityInv { .. } => ("SetRapidityInv", None),
        JigsawKind::MinMassesSqInv { n_pairs } => ("MinMassesSqInv", Some(n_pairs.to_string())),
        JigsawKind::ContraBoostInv => ("ContraBoostInv", None),
        JigsawKind::CombinedCBInv { n_cb } => ("CombinedCBInv", Some(n_cb.to_string())),
        JigsawKind::MinMassDiffInv { n_pairs } => ("MinMassDiffInv", Some(n_pairs.to_string())),
        JigsawKind::MaxProbBreitWignerInv { pole_masses, .. } => {
            ("MaxProbBreitWignerInv", Some(pole_masses.len().to_string()))
        }
        JigsawKind::MinMassesSqComb { n_comb, n_mass, .. } => {
            ("MinMassesSqComb", Some(format!("{n_comb}x{n_mass}")))
        }
        JigsawKind::MinMassesComb { .. } => ("MinMassesComb", None),
        JigsawKind::MinMassChi2Comb { n_comb, n_mass, .. } => {
            ("MinMassChi2Comb", Some(format!("{n_comb}x{n_mass}")))
        }
        JigsawKind::MinMassDiffComb { n_comb, n_mass, .. } => {
            ("MinMassDiffComb", Some(format!("{n_comb}x{n_mass}")))
        }
        JigsawKind::MaxProbBreitWignerComb { n_comb, n_mass, .. } => {
            ("MaxProbBreitWignerComb", Some(format!("{n_comb}x{n_mass}")))
        }
        JigsawKind::CustomInv { rule_name, .. } => ("CustomInv", rule_name.clone()),
        JigsawKind::CustomComb { rule_name, .. } => ("CustomComb", rule_name.clone()),
    };
    let is_transverse = matches!(kind.transverse_mode(), Some((true, _)));
    match (parameters, is_transverse) {
        (None, false) => name.to_owned(),
        (None, true) => format!("{name}(T)"),
        (Some(parameters), false) => format!("{name}({parameters})"),
        (Some(parameters), true) => format!("{name}({parameters}, T)"),
    }
}

/// Frames resolved by a jigsaw, in id order.
fn resolved_frames(j: &Jigsaw) -> BTreeSet<FrameId> {
    j.child_frames.iter().flatten().copied().collect()
}

/// Text written by `write`.
fn written(write: impl FnOnce(&mut String) -> fmt::Result) -> String {
    let mut out = String::new();
    write(&mut out).expect("writing to a String does not fail");
    out
}

const DOT_LAYOUT: &str = r#"  rankdir=TB;
  node [fontname="Helvetica", fontsize=10];
  edge [fontname="Helvetica", fontsize=9];
"#;

const MERMAID_CLASSES: &str = "  classDef lab fill:#e2e8f0,stroke:#334155,stroke-width:2px;
  classDef decay fill:#dbeafe,stroke:#1d4ed8;
  classDef sa fill:#ede9fe,stroke:#6d28d9;
  classDef vis fill:#dcfce7,stroke:#15803d;
  classDef inv fill:#fee2e2,stroke:#b91c1c,stroke-dasharray: 4 3;
  classDef jigsaw fill:#fef3c7,stroke:#b45309;
";

impl LabTree {
    /// Renders this topology as a valid Graphviz DOT directed graph showing the
    /// frame hierarchy (shape- and color-coded by [`FrameKind`]), group
    /// membership clusters, and jigsaw execution / nesting edges.
    pub fn to_dot(&self) -> String {
        written(|out| self.write_dot(out))
    }

    fn write_dot(&self, out: &mut String) -> fmt::Result {
        let lab_name = escape_dot(&self.frames[self.lab_frame.0].name);
        writeln!(out, "digraph \"{lab_name}\" {{")?;
        out.push_str(DOT_LAYOUT);

        for f in &self.frames {
            let (shape, style, fill) = frame_dot_style(f.kind, false);
            let id = f.id.0;
            write!(out, "  f{id} [label=\"{}", escape_dot(&f.name))?;
            write!(out, "\\n[{:?}]", f.kind)?;
            if let Some(gid) = f.group {
                write!(out, "\\ngroup: {}", escape_dot(self.groups[gid.0].name()))?;
            }
            if f.kind.is_invisible() && f.min_mass != 0.0 {
                write!(out, "\\nmin_m = {}", f.min_mass)?;
            }
            if f.kind.is_visible() && f.charge != Charge::ZERO {
                write!(out, "\\nQ = {}", f.charge)?;
            }
            writeln!(
                out,
                "\", shape={shape}, style=\"{style}\", fillcolor=\"{fill}\"];"
            )?;
        }
        for f in &self.frames {
            for &c in &f.children {
                writeln!(out, "  f{} -> f{};", f.id.0, c.0)?;
            }
        }

        for g in &self.groups {
            let color = match g.kind() {
                GroupKind::Combinatoric => "#15803d",
                GroupKind::Invisible => "#b91c1c",
            };
            let name = escape_dot(g.name());
            writeln!(out, "  subgraph cluster_group_{} {{", g.id().0)?;
            writeln!(out, "    label=\"Group: {name} ({:?})\";", g.kind())?;
            writeln!(out, "    style=dashed;")?;
            writeln!(out, "    color=\"{color}\";")?;
            for &fid in g.frames() {
                writeln!(out, "    f{};", fid.0)?;
            }
            writeln!(out, "  }}")?;
        }

        if !self.jigsaws.is_empty() {
            writeln!(out, "  subgraph cluster_jigsaws {{")?;
            writeln!(out, "    label=\"Jigsaws (Execution Order)\";")?;
            writeln!(out, "    style=dotted;")?;
            writeln!(out, "    color=\"#b45309\";")?;
            for j in &self.jigsaws {
                writeln!(
                    out,
                    "    j{} [label=\"[{}] {}\\n{}\", shape=component, style=filled, fillcolor=\"#fef3c7\"];",
                    j.id.0,
                    self.execution_badge(j.id),
                    escape_dot(&j.name),
                    escape_dot(&jigsaw_kind_summary(&j.kind))
                )?;
            }
            for pair in self.execution_order.windows(2) {
                writeln!(
                    out,
                    "    j{} -> j{} [style=dashed, color=\"#b45309\", label=\"next\"];",
                    pair[0].0, pair[1].0
                )?;
            }
            for j in &self.jigsaws {
                for nested in &j.execute_jigsaws {
                    writeln!(
                        out,
                        "    j{} -> j{} [style=dotted, color=\"#7c3aed\", label=\"nested\"];",
                        j.id.0, nested.0
                    )?;
                }
            }
            writeln!(out, "  }}")?;

            // Link each jigsaw to the frames it resolves without constraining tree ranks.
            for j in &self.jigsaws {
                for fid in resolved_frames(j) {
                    writeln!(
                        out,
                        "  j{} -> f{} [style=dotted, color=\"#64748b\", constraint=false];",
                        j.id.0, fid.0
                    )?;
                }
            }
        }
        writeln!(out, "}}")
    }

    /// Renders this topology as a valid Mermaid `flowchart TD` diagram showing
    /// the frame tree, group subgraphs, and jigsaw execution / nesting order.
    pub fn to_mermaid(&self) -> String {
        written(|out| self.write_mermaid(out))
    }

    fn write_mermaid(&self, out: &mut String) -> fmt::Result {
        writeln!(out, "flowchart TD")?;
        out.push_str(MERMAID_CLASSES);

        for f in &self.frames {
            let (open, close, class) = match f.kind {
                FrameKind::Lab => ("([", "])", "lab"),
                FrameKind::Decay => ("(", ")", "decay"),
                FrameKind::SelfAssembling => ("{{", "}}", "sa"),
                FrameKind::Visible => ("[", "]", "vis"),
                FrameKind::Invisible => ("[", "]", "inv"),
            };
            let label = format!("{} ({:?})", escape_mermaid(&f.name), f.kind);
            writeln!(out, "  f{}{open}\"{label}\"{close}:::{class}", f.id.0)?;
        }
        for f in &self.frames {
            for &c in &f.children {
                writeln!(out, "  f{} --> f{}", f.id.0, c.0)?;
            }
        }

        for g in &self.groups {
            let label = format!("Group: {} ({:?})", escape_mermaid(g.name()), g.kind());
            writeln!(out, "  subgraph g{}[\"{label}\"]", g.id().0)?;
            for &fid in g.frames() {
                writeln!(out, "    f{}", fid.0)?;
            }
            writeln!(out, "  end")?;
        }

        if !self.jigsaws.is_empty() {
            writeln!(out, "  subgraph jigsaws[\"Jigsaws (Execution Order)\"]")?;
            for j in &self.jigsaws {
                writeln!(
                    out,
                    "    j{}[\"[{}] {} ({})\"]:::jigsaw",
                    j.id.0,
                    self.execution_badge(j.id),
                    escape_mermaid(&j.name),
                    escape_mermaid(&jigsaw_kind_summary(&j.kind))
                )?;
            }
            for pair in self.execution_order.windows(2) {
                writeln!(out, "    j{} -.->|\"next\"| j{}", pair[0].0, pair[1].0)?;
            }
            for j in &self.jigsaws {
                for nested in &j.execute_jigsaws {
                    writeln!(out, "    j{} ==>|\"nested\"| j{}", j.id.0, nested.0)?;
                }
            }
            writeln!(out, "  end")?;

            for j in &self.jigsaws {
                for fid in resolved_frames(j) {
                    writeln!(out, "  j{} -.-> f{}", j.id.0, fid.0)?;
                }
            }
        }
        Ok(())
    }

    /// Position of a jigsaw in the top-level execution order, or `nested`.
    fn execution_badge(&self, id: JigsawId) -> String {
        match self.execution_order.iter().position(|&x| x == id) {
            Some(position) => format!("#{}", position + 1),
            None => "nested".to_owned(),
        }
    }

    /// Returns a human-readable multi-line topology summary listing the frame
    /// hierarchy, groups, constraints, jigsaws, execution order, and nested
    /// dependencies.
    pub fn summary(&self) -> String {
        written(|out| self.write_summary(out))
    }

    fn write_summary(&self, out: &mut String) -> fmt::Result {
        writeln!(
            out,
            "LabTree '{}' ({} frames, {} groups, {} jigsaws, max_trials={})",
            self.frames[self.lab_frame.0].name,
            self.frames.len(),
            self.groups.len(),
            self.jigsaws.len(),
            self.max_combinatoric_trials
        )?;
        writeln!(out, "Frames:")?;
        self.write_frame_summary(self.lab_frame, 1, out)?;

        if !self.groups.is_empty() {
            writeln!(out, "Groups:")?;
        }
        for g in &self.groups {
            let mut members: Vec<String> = g
                .frames()
                .iter()
                .map(|fid| self.frames[fid.0].name.clone())
                .collect();
            for (member, c) in members.iter_mut().zip(g.constraints()) {
                let mode = if c.exclusive { "exact" } else { "min" };
                write!(member, " ({mode}={})", c.min_elements)?;
            }
            let (name, kind) = (g.name(), g.kind());
            writeln!(out, "  - {name} [{kind:?}]: {}", members.join(", "))?;
        }

        if !self.jigsaws.is_empty() {
            writeln!(out, "Jigsaws:")?;
        }
        let names = |jigsaws: &[JigsawId]| -> String {
            let names: Vec<&str> = jigsaws
                .iter()
                .map(|jid| self.jigsaws[jid.0].name.as_str())
                .collect();
            names.join(", ")
        };
        for j in &self.jigsaws {
            let kind = jigsaw_kind_summary(&j.kind);
            let group = self.groups[j.group.0].name();
            write!(out, "  - {} [{kind}, group={group}]", j.name)?;
            if j.search_mode != CombinatoricSearchMode::Exhaustive {
                write!(out, " search={:?}", j.search_mode)?;
            }
            if !j.execute_jigsaws.is_empty() {
                write!(out, " nests=[{}]", names(&j.execute_jigsaws))?;
            }
            if !j.dependency_jigsaws.is_empty() {
                write!(out, " deps=[{}]", names(&j.dependency_jigsaws))?;
            }
            writeln!(out)?;
        }

        writeln!(out, "Execution Order:")?;
        for (idx, &jid) in self.execution_order.iter().enumerate() {
            self.write_execution_order(jid, &format!("{}", idx + 1), 1, out)?;
        }
        Ok(())
    }

    fn write_frame_summary(&self, fid: FrameId, depth: usize, out: &mut String) -> fmt::Result {
        let f: &FrameSpec = &self.frames[fid.0];
        write!(out, "{}{} [{:?}]", "  ".repeat(depth), f.name, f.kind)?;
        if let Some(gid) = f.group {
            write!(out, " group={}", self.groups[gid.0].name())?;
        }
        if f.kind.is_invisible() && f.min_mass != 0.0 {
            write!(out, " min_mass={}", f.min_mass)?;
        }
        if f.kind.is_visible() && f.charge != Charge::ZERO {
            write!(out, " charge={}", f.charge)?;
        }
        writeln!(out)?;
        for &c in &f.children {
            self.write_frame_summary(c, depth + 1, out)?;
        }
        Ok(())
    }

    fn write_execution_order(
        &self,
        jid: JigsawId,
        number: &str,
        depth: usize,
        out: &mut String,
    ) -> fmt::Result {
        let j = &self.jigsaws[jid.0];
        let kind = jigsaw_kind_summary(&j.kind);
        writeln!(out, "{}{number}. {} ({kind})", "  ".repeat(depth), j.name)?;
        for (idx, &nested) in j.execute_jigsaws.iter().enumerate() {
            self.write_execution_order(nested, &format!("{number}.{}", idx + 1), depth + 1, out)?;
        }
        Ok(())
    }
}

impl SolvedTree {
    /// Renders this reconstructed event tree as a valid Graphviz DOT graph
    /// annotated with per-frame reconstructed invariant masses (`M`), lab
    /// transverse momenta (`pT`), edge Lorentz factors (`gamma`), and all
    /// dynamically assembled [`FrameKind::SelfAssembling`] leaves.
    pub fn to_dot(&self) -> String {
        written(|out| self.write_dot(out))
    }

    fn write_dot(&self, out: &mut String) -> fmt::Result {
        let lab = self.frame(self.lab_frame());
        let lab_name = lab.map_or("SolvedTree", |f| f.name.as_str());
        writeln!(out, "digraph \"{}_solved\" {{", escape_dot(lab_name))?;
        out.push_str(DOT_LAYOUT);

        // Only the frames below the lab: those replaced by generated ones are left out.
        let frames = self.descendant_frames(self.lab_frame()).unwrap_or_default();
        for &fid in &frames {
            let sf = &self.frames[fid.0];
            let (shape, style, fill) = frame_dot_style(sf.kind, sf.is_generated);
            let generated = if sf.is_generated { ", gen" } else { "" };
            write!(out, "  f{} [label=\"{}", fid.0, escape_dot(&sf.name))?;
            write!(out, "\\n[{:?}{generated}]", sf.kind)?;
            write!(out, "\\nM = {:.3}", sf.p_in_prod.m())?;
            let pt = self.four_vector(fid).map_or(0.0, |p| p.pt());
            write!(out, "\\npT = {pt:.3}")?;
            if sf.kind.is_visible() && sf.charge != Charge::ZERO {
                write!(out, "\\nQ = {}", sf.charge)?;
            }
            writeln!(
                out,
                "\", shape={shape}, style=\"{style}\", fillcolor=\"{fill}\"];"
            )?;
        }
        for &fid in &frames {
            for &child in &self.frames[fid.0].children {
                let gamma = self.gamma_in_parent(child).unwrap_or(1.0);
                writeln!(
                    out,
                    "  f{} -> f{} [label=\"gamma = {gamma:.3}\"];",
                    fid.0, child.0
                )?;
            }
        }
        writeln!(out, "}}")
    }
}
