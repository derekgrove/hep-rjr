#!/usr/bin/env python3
"""Example 2 (Python): Custom pair-production tree (X -> Xa(Va, Ia) + Xb(Vb, Ib))
comparing ContraBoostInv and MinMassesSqInv via hep_rjr.TreeBuilder.

Computes identical observables to the side-by-side Rust (`examples/custom_pair_contraboost.rs`)
and C++ RestFrames (`restframes.cc`) implementations, and optionally saves a static
`tree_diagram` schematic plus a `jigsaw_comparison` overlay when `--plots-dir` is passed
(requires `pip install "hep-rjr[plots]"`).

Run with:
    python examples/side_by_side/02_custom_pair_contraboost/run.py
    python examples/side_by_side/02_custom_pair_contraboost/run.py --plots-dir /tmp/rjr_ex2_plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import hep_rjr


def build_pair_tree(use_contraboost: bool) -> hep_rjr.LabTree:
    b = hep_rjr.TreeBuilder("LAB")
    x = b.add_decay_frame("X", "LAB")
    xa = b.add_decay_frame("Xa", x)
    xb = b.add_decay_frame("Xb", x)
    va = b.add_visible_frame("Va", xa)
    ia = b.add_invisible_frame("Ia", xa)
    vb = b.add_visible_frame("Vb", xb)
    ib = b.add_invisible_frame("Ib", xb)

    inv = b.add_invisible_group("INV")
    b.add_frame_to_group(inv, ia)
    b.add_frame_to_group(inv, ib)

    b.add_set_mass_inv_jigsaw("InvM", inv)
    inv_eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)
    b.add_inv_visible_frame(inv_eta, x, 0)

    if use_contraboost:
        inv_split = b.add_contra_boost_inv_jigsaw("InvSplit", inv)
    else:
        inv_split = b.add_min_masses_sq_inv_jigsaw("InvSplit", inv, 2)
    b.add_inv_visible_frame(inv_split, va, 0)
    b.add_inv_visible_frame(inv_split, vb, 1)
    b.add_inv_invisible_frame(inv_split, ia, 0)
    b.add_inv_invisible_frame(inv_split, ib, 1)
    return b.build()


def run_single_event() -> tuple[hep_rjr.LabTree, hep_rjr.LabTree]:
    va_p = (115.0, 0.55, 0.72, 12.0)
    vb_p = (92.0, -0.68, -2.15, 8.5)
    met = hep_rjr.Vec3(-68.0, 54.0, 0.0)

    tree_cb = build_pair_tree(use_contraboost=True)
    tree_mm = build_pair_tree(use_contraboost=False)

    for label, tree in [("ContraBoostInv", tree_cb), ("MinMassesSqInv", tree_mm)]:
        solved = tree.analyze(
            visible={"Va": va_p, "Vb": vb_p},
            invisible_met={"INV": met},
        )
        _, gamma_xa = solved.edge_boost("Xa")
        _, gamma_xb = solved.edge_boost("Xb")

        print(f"=== hep-rjr (Python) — {label} ===")
        print(f"M_X                = {solved.mass('X'):.12f}")
        print(f"M_Xa               = {solved.mass('Xa'):.12f}")
        print(f"M_Xb               = {solved.mass('Xb'):.12f}")
        print(f"M_Ia               = {solved.mass('Ia'):.12f}")
        print(f"M_Ib               = {solved.mass('Ib'):.12f}")
        print(f"cos_X              = {solved.cos_decay_angle('X'):.12f}")
        print(f"cos_Xa             = {solved.cos_decay_angle('Xa'):.12f}")
        print(f"cos_Xb             = {solved.cos_decay_angle('Xb'):.12f}")
        print(f"dphi_decay_planes  = {solved.delta_phi_decay_planes('Xa', 'Xb'):.12f}")
        print(f"gamma(X -> Xa)     = {gamma_xa:.12f}")
        print(f"gamma(X -> Xb)     = {gamma_xb:.12f}")
        print()

    return tree_cb, tree_mm


def render_optional_plots(
    tree_cb: hep_rjr.LabTree,
    tree_mm: hep_rjr.LabTree,
    plots_dir: Path,
) -> None:
    from hep_rjr import diagnostics as diag

    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Static tree & jigsaw schematic.
    diag.tree_diagram(
        tree_cb,
        title="Pair-Production Decay Tree (ContraBoostInv)",
        out=plots_dir / "pair_tree_diagram.png",
    )

    # 2. Direct jigsaw rule comparison across 600 toy events.
    rng = np.random.default_rng(7)
    events = [
        {
            "visible": {
                "Va": (float(rng.uniform(45, 160)), float(rng.normal(0, 1.0)), float(rng.uniform(-3.14, 3.14)), 10.0),
                "Vb": (float(rng.uniform(45, 160)), float(rng.normal(0, 1.0)), float(rng.uniform(-3.14, 3.14)), 10.0),
            },
            "invisible_met": {
                "INV": hep_rjr.Vec3(float(rng.normal(0, 85)), float(rng.normal(0, 85)), 0.0),
            },
        }
        for _ in range(600)
    ]
    diag.jigsaw_comparison(
        {
            "ContraBoostInv (M_{Xa} = M_{Xb})": (tree_cb, events, "Xa"),
            "MinMassesSqInv (M_{Xa})": (tree_mm, events, "Xa"),
        },
        bins=32,
        x_title="Reconstructed parent mass M_{Xa} [GeV]",
        title="Invisible Jigsaw Rule Comparison",
        out=plots_dir / "jigsaw_comparison.png",
    )
    print(f"Saved diagnostic plots to {plots_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="hep-rjr custom pair-tree side-by-side example")
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Optional directory to render hep-fig diagnostic plots",
    )
    args = parser.parse_args()
    tree_cb, tree_mm = run_single_event()
    if args.plots_dir is not None:
        render_optional_plots(tree_cb, tree_mm, args.plots_dir)


if __name__ == "__main__":
    main()
