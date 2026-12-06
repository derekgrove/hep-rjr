#!/usr/bin/env python3
"""Example 1 (Python): ISR-recoil topology (JetsLeps_ISR) for compressed mass spectra.

Computes identical observables to the side-by-side Rust (`examples/isr_recoil.rs`)
and C++ RestFrames (`restframes.cc`) implementations, demonstrates five-phase
combinatoric tracing and vectorized batch processing, and optionally renders
diagnostic plots with custom binning when `--plots-dir` is passed (requires
`pip install "hep-rjr[plots]"`).

Run with:
    python examples/side_by_side/01_isr_recoil/run.py
    python examples/side_by_side/01_isr_recoil/run.py --plots-dir /tmp/rjr_ex1_plots
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

import hep_rjr


def run_single_event() -> None:
    # 4 jets, 2 leptons, and MET: (pT, eta, phi, m) in GeV.
    jets = [
        (310.0, 0.42, 0.15, 18.5),
        (78.0, -0.65, 2.85, 9.2),
        (52.0, 0.88, -2.55, 7.1),
        (34.0, -0.20, 0.45, 5.4),
    ]
    leptons = [
        (28.0, -0.35, 2.95, 0.10566),
        (19.0, 0.62, -2.40, 0.000511),
    ]
    met = (265.0, -2.98)

    # 1. Fast single-event solve.
    out = hep_rjr.solve_jets_leps_isr(jets, leptons, met)
    print("=== hep-rjr (Python) — JetsLeps_ISR ===")
    print(f"ISR jet indices : {out.index_jet_isr}")
    print(f"S   jet indices : {out.index_jet_s}")
    print(f"PTISR           = {out.pt_isr:.12f}")
    print(f"RISR            = {out.r_isr:.12f}")
    print(f"Mperp           = {out.m_perp:.12f}")
    print(f"gammaT          = {out.gamma_t:.12f}")
    print(f"M_S             = {out.m_s:.12f}")
    print(f"cos_CM          = {out.cos_cm:.12f}")
    print(f"cos_S           = {out.cos_s:.12f}")
    print(f"dphi_CM_I       = {out.dphi_cm_i:.12f}")
    print(f"M_X2a           = {out.m_x2a:.12f}")
    print(f"M_X2b           = {out.m_x2b:.12f}")

    # 2. Inside-the-box introspection & runner-up "what-if" flip.
    trace = hep_rjr.trace_jets_leps_isr(jets, leptons, met)
    alt = trace.select_candidate(1).observables()
    margin_pct = 100.0 * (trace.runner_up_margin or 0.0)
    print("\n--- Phase 1 Combinatoric Introspection ---")
    print(
        f"Evaluated {trace.n_outer_candidates} outer ISR/S partitions "
        f"(runner-up margin = {margin_pct:.4f}%)"
    )
    print(
        f"Winner    : PTISR = {out.pt_isr:.4f} GeV, RISR = {out.r_isr:.6f}, "
        f"Mperp = {out.m_perp:.4f} GeV"
    )
    print(
        f"Runner-up : PTISR = {alt.pt_isr:.4f} GeV, RISR = {alt.r_isr:.6f}, "
        f"Mperp = {alt.m_perp:.4f} GeV"
    )


def run_batch_and_optional_plots(plots_dir: Path | None) -> None:
    """Demonstrate GIL-free parallel batch solving and customizable diagnostic plots."""
    rng = np.random.default_rng(2026)
    n_events = 2000

    jet_offsets = [0]
    jet_pt, jet_eta, jet_phi, jet_m = [], [], [], []
    lep_offsets = [0]
    lep_pt, lep_eta, lep_phi, lep_m = [], [], [], []
    met_pt = np.empty(n_events, dtype=np.float64)
    met_phi = np.empty(n_events, dtype=np.float64)
    traces = []

    for i in range(n_events):
        n_j = int(rng.choice([2, 3, 4, 5], p=[0.30, 0.35, 0.25, 0.10]))
        phi_isr = float(rng.uniform(-math.pi, math.pi))
        pt_isr_true = float(rng.uniform(200.0, 750.0))

        ev_jets = [
            (
                pt_isr_true * float(rng.uniform(0.85, 1.05)),
                float(rng.normal(0.0, 1.0)),
                phi_isr + float(rng.normal(0.0, 0.08)),
                float(rng.uniform(10.0, 30.0)),
            )
        ]
        for _ in range(1, n_j):
            ev_jets.append(
                (
                    float(rng.uniform(25.0, 85.0)),
                    float(rng.normal(0.0, 1.2)),
                    phi_isr + math.pi + float(rng.normal(0.0, 0.8)),
                    float(rng.uniform(5.0, 15.0)),
                )
            )
        for pt, eta, phi, m in ev_jets:
            jet_pt.append(pt)
            jet_eta.append(eta)
            jet_phi.append(phi)
            jet_m.append(m)
        jet_offsets.append(len(jet_pt))

        n_l = int(rng.choice([0, 1, 2], p=[0.25, 0.45, 0.30]))
        ev_leps = [
            (
                float(rng.uniform(12.0, 45.0)),
                float(rng.normal(0.0, 1.1)),
                phi_isr + math.pi + float(rng.normal(0.0, 0.7)),
                0.10566,
            )
            for _ in range(n_l)
        ]
        for pt, eta, phi, m in ev_leps:
            lep_pt.append(pt)
            lep_eta.append(eta)
            lep_phi.append(phi)
            lep_m.append(m)
        lep_offsets.append(len(lep_pt))

        # Recoil MET aligned opposite the ISR jet at ~0.85 mass ratio.
        met_pt[i] = max(50.0, 0.85 * pt_isr_true + float(rng.normal(0.0, 22.0)))
        met_phi[i] = phi_isr + math.pi + float(rng.normal(0.0, 0.12))

        if plots_dir is not None and i < 600:
            traces.append(hep_rjr.trace_jets_leps_isr(ev_jets, ev_leps, (met_pt[i], met_phi[i])))

    res = hep_rjr.jets_leps_isr(
        (
            np.asarray(jet_offsets, dtype=np.int64),
            np.asarray(jet_pt, dtype=np.float64),
            np.asarray(jet_eta, dtype=np.float64),
            np.asarray(jet_phi, dtype=np.float64),
            np.asarray(jet_m, dtype=np.float64),
        ),
        (
            np.asarray(lep_offsets, dtype=np.int64),
            np.asarray(lep_pt, dtype=np.float64),
            np.asarray(lep_eta, dtype=np.float64),
            np.asarray(lep_phi, dtype=np.float64),
            np.asarray(lep_m, dtype=np.float64),
        ),
        met_pt,
        met_phi,
        parallel=True,
    )
    valid = np.asarray(res.valid)
    print(
        f"\nBatch solved {int(valid.sum())}/{n_events} valid events: "
        f"median PTISR = {np.median(res.pt_isr[valid]):.1f} GeV, "
        f"median RISR = {np.median(res.r_isr[valid]):.3f}"
    )

    if plots_dir is not None:
        from hep_rjr import diagnostics as diag

        plots_dir.mkdir(parents=True, exist_ok=True)
        diag.tree_diagram(
            hep_rjr.LabTree.jets_leps_isr(),
            title="JetsLeps_ISR Decay Tree & Jigsaw Schedule",
            out=plots_dir / "tree_diagram.png",
        )
        diag.isr_plateau(
            res,
            bins=(32, 28),
            profile_bins=14,
            reference_ratio=0.85,
            reference_label="m_{X1}/m_{X2} = 0.85",
            title="ISR Recoil Plateau",
            out=plots_dir / "isr_plateau.png",
        )
        diag.overview(
            res,
            traces=traces,
            reference_ratio=0.85,
            bins={"plateau": (30, 26), "margin": 28, "angular": 24, "boost": 30},
            profile_bins=12,
            title="JetsLeps_ISR Diagnostic Overview",
            out=plots_dir / "overview.png",
        )
        print(f"Saved diagnostic plots to {plots_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="hep-rjr ISR-recoil side-by-side example")
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Optional directory to render hep-fig diagnostic plots",
    )
    args = parser.parse_args()
    run_single_event()
    run_batch_and_optional_plots(args.plots_dir)


if __name__ == "__main__":
    main()
