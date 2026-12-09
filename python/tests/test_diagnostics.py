"""Unit tests for :mod:`hep_rjr.diagnostics` (``hep-fig`` v1.0+ integration).

Runs cleanly under NumPy-only environments, standalone environments without the
native ``hep_rjr._hep_rjr`` extension built yet, and full environments with both
``hep_rjr`` and ``hep-fig>=1.0`` (exercising all 10 diagnostic builders, value-level
numeric assertions via ``fig.to_dict()``, serialization, PNG/PDF rendering, stub
consistency, and edge cases).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import importlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

_DIAGNOSTICS_PATH = Path(__file__).resolve().parents[1] / "python" / "hep_rjr" / "diagnostics.py"
_DIAGNOSTICS_PYI_PATH = Path(__file__).resolve().parents[1] / "python" / "hep_rjr" / "diagnostics.pyi"

try:
    import hep_rjr  # type: ignore[import-not-found]
    from hep_rjr import diagnostics as diag_mod
except ImportError:
    hep_rjr = None
    _spec = importlib.util.spec_from_file_location("hep_rjr_diagnostics_standalone", _DIAGNOSTICS_PATH)
    assert _spec is not None and _spec.loader is not None
    diag_mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = diag_mod
    _spec.loader.exec_module(diag_mod)

try:
    import hep_fig  # type: ignore[import-not-found]
except ImportError:
    hep_fig = None

try:
    import awkward as ak  # type: ignore[import-not-found]
except ImportError:
    ak = None

PNG_SIG = b"\x89PNG\r\n\x1a\n"
PDF_SIG = b"%PDF-"

EXPECTED_EXPORTS = {
    "isr_plateau",
    "combinatoric_margin",
    "jigsaw_comparison",
    "correlation_matrix",
    "boost_ladder",
    "candidate_sensitivity",
    "overview",
    "tree_diagram",
    "resolution_profile",
    "combinatoric_efficiency",
}


def _make_synthetic_sample(
    n_events: int = 80,
    seed: int = 42,
    include_zero_jet: bool = True,
):
    """Generate a deterministic synthetic ISR-recoil sample with 2..5 jets and 0..2 leptons."""
    rng = np.random.default_rng(seed)

    jet_offsets = [0]
    jet_pt: list[float] = []
    jet_eta: list[float] = []
    jet_phi: list[float] = []
    jet_m: list[float] = []

    lep_offsets = [0]
    lep_pt: list[float] = []
    lep_eta: list[float] = []
    lep_phi: list[float] = []
    lep_m: list[float] = []

    met_pt = np.empty(n_events, dtype=np.float64)
    met_phi = np.empty(n_events, dtype=np.float64)

    event_tuples: list[tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]], tuple[float, float]]] = []

    for i in range(n_events):
        if include_zero_jet and i == n_events - 1:
            n_j = 0
        else:
            n_j = int(rng.choice([2, 3, 4, 5], p=[0.30, 0.35, 0.25, 0.10]))

        phi_isr = float(rng.uniform(-math.pi, math.pi))
        pt_isr_true = float(rng.uniform(180.0, 680.0))

        ev_jets: list[tuple[float, float, float, float]] = []
        if n_j >= 1:
            # Leading ISR-like jet
            j0 = (
                pt_isr_true * float(rng.uniform(0.75, 1.05)),
                float(rng.normal(0.0, 1.1)),
                phi_isr + float(rng.normal(0.0, 0.12)),
                float(rng.uniform(8.0, 35.0)),
            )
            ev_jets.append(j0)
            # Soft recoil / sparticle-system jets opposite ISR
            for _ in range(1, n_j):
                pt_s = float(rng.uniform(25.0, 110.0))
                phi_s = phi_isr + math.pi + float(rng.normal(0.0, 0.9))
                ev_jets.append(
                    (
                        pt_s,
                        float(rng.normal(0.0, 1.3)),
                        phi_s,
                        float(rng.uniform(4.0, 18.0)),
                    )
                )

        n_l = int(rng.choice([0, 1, 2], p=[0.25, 0.45, 0.30]))
        ev_leps: list[tuple[float, float, float, float]] = []
        for _ in range(n_l):
            ev_leps.append(
                (
                    float(rng.uniform(10.0, 55.0)),
                    float(rng.normal(0.0, 1.2)),
                    phi_isr + math.pi + float(rng.normal(0.0, 0.8)),
                    0.10566,
                )
            )

        # MET mostly recoiling opposite the ISR axis with true R_ISR ~ 0.80
        m_pt = float(max(30.0, pt_isr_true * rng.normal(0.80, 0.08)))
        m_phi = phi_isr + math.pi + float(rng.normal(0.0, 0.18))
        met_pt[i] = m_pt
        met_phi[i] = m_phi

        for j in ev_jets:
            jet_pt.append(j[0])
            jet_eta.append(j[1])
            jet_phi.append(j[2])
            jet_m.append(j[3])
        jet_offsets.append(len(jet_pt))

        for l in ev_leps:
            lep_pt.append(l[0])
            lep_eta.append(l[1])
            lep_phi.append(l[2])
            lep_m.append(l[3])
        lep_offsets.append(len(lep_pt))

        event_tuples.append((ev_jets, ev_leps, (m_pt, m_phi)))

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

    valid_flags = np.asarray(res.valid, dtype=bool)
    traces = [
        hep_rjr.trace_jets_leps_isr(ev_j, ev_l, ev_m)
        for (ev_j, ev_l, ev_m), is_valid in zip(event_tuples, valid_flags)
        if is_valid
    ]
    return res, traces, event_tuples


def _build_pair_tree(use_contraboost: bool) -> hep_rjr.LabTree:
    """Build a minimal 2-hemisphere decay tree with ContraBoost or MinMassesSq jigsaw."""
    b = hep_rjr.TreeBuilder("LAB")
    x = b.add_decay_frame("X", b.lab_frame)
    xa = b.add_decay_frame("Xa", x)
    xb = b.add_decay_frame("Xb", x)
    va = b.add_visible_frame("Va", xa)
    vb = b.add_visible_frame("Vb", xb)
    ia = b.add_invisible_frame("Ia", xa)
    ib = b.add_invisible_frame("Ib", xb)

    inv = b.add_invisible_group("INV")
    b.add_frame_to_group(inv, ia)
    b.add_frame_to_group(inv, ib)
    b.add_set_mass_inv_jigsaw("InvM", inv)
    eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)
    b.add_inv_visible_frame(eta, x, 0)
    if use_contraboost:
        split = b.add_contra_boost_inv_jigsaw("Split", inv)
    else:
        split = b.add_min_masses_sq_inv_jigsaw("Split", inv, 2)
    b.add_inv_visible_frame(split, va, 0)
    b.add_inv_visible_frame(split, vb, 1)
    b.add_inv_invisible_frame(split, ia, 0)
    b.add_inv_invisible_frame(split, ib, 1)
    return b.build()


@unittest.skipIf(hep_rjr is None, "native hep_rjr extension is not built in this environment")
class TestDiagnosticsLazyImport(unittest.TestCase):
    def test_import_diagnostics_without_hep_fig(self) -> None:
        """Importing ``hep_rjr.diagnostics`` must succeed even when ``hep_fig`` is absent."""
        from hep_rjr import diagnostics

        self.assertIs(hep_rjr.diagnostics, diagnostics)
        self.assertEqual(set(diagnostics.__all__), EXPECTED_EXPORTS)

    def test_topology_and_fast_trace_getters(self) -> None:
        """``LabTree.topology()`` and O(1) ``EventTrace`` getters work without ``hep-fig``."""
        topo = hep_rjr.LabTree.jets_leps_isr().topology()
        self.assertEqual(topo["lab_frame"], 0)
        self.assertEqual(len(topo["frames"]), 16)
        self.assertEqual(len(topo["groups"]), 3)
        self.assertEqual(len(topo["jigsaws"]), 6)
        self.assertEqual(len(topo["execution_order"]), 2)

        _, traces, _ = _make_synthetic_sample(n_events=6, seed=11)
        tr = traces[0]
        self.assertEqual(tr.n_recorded_candidates, len(tr.candidates()))
        self.assertIsInstance(tr.m_i, float)
        self.assertTrue(math.isfinite(tr.m_i))
        if tr.n_recorded_candidates >= 2:
            self.assertIsNotNone(tr.runner_up_margin)
            self.assertGreaterEqual(tr.runner_up_margin, 0.0)

        one_jet = hep_rjr.trace_jets_leps_isr(
            [(220.0, 0.3, 0.5, 12.0)],
            [(40.0, 0.2, 2.5, 0.1)],
            (180.0, -2.6),
        )
        self.assertEqual(one_jet.n_outer_candidates, 1)
        self.assertEqual(one_jet.n_recorded_candidates, 1)
        self.assertIsNone(one_jet.runner_up_margin)

    def test_helpful_import_error_when_hep_fig_missing(self) -> None:
        """Calling any builder without ``hep_fig`` raises a clear ImportError."""
        from hep_rjr import diagnostics

        res, traces, _ = _make_synthetic_sample(n_events=6, seed=7)
        with mock.patch.dict(sys.modules, {"hep_fig": None}):
            with self.assertRaises(ImportError) as ctx:
                diagnostics.isr_plateau(res)
            msg = str(ctx.exception)
            self.assertIn("hep-fig>=1.0", msg)
            self.assertIn('hep-rjr[plots]', msg)

            with self.assertRaises(ImportError):
                diagnostics.combinatoric_margin(traces)
            with self.assertRaises(ImportError):
                diagnostics.correlation_matrix(res)
            with self.assertRaises(ImportError):
                diagnostics.overview(res)
            with self.assertRaises(ImportError):
                diagnostics.tree_diagram(hep_rjr.LabTree.jets_leps_isr())

    def test_top_level_import_does_not_pull_hep_fig(self) -> None:
        """Reloading ``hep_rjr`` in isolation never imports ``hep_fig`` eagerly."""
        saved_hf = sys.modules.pop("hep_fig", None)
        saved_diag = sys.modules.pop("hep_rjr.diagnostics", None)
        try:
            with mock.patch.dict(sys.modules, {"hep_fig": None}):
                reloaded = importlib.reload(hep_rjr)
                self.assertIn("diagnostics", reloaded.__all__)
                self.assertNotIn("hep_rjr.diagnostics", sys.modules)
        finally:
            if saved_hf is not None:
                sys.modules["hep_fig"] = saved_hf
            if saved_diag is not None:
                sys.modules["hep_rjr.diagnostics"] = saved_diag


@unittest.skipIf(hep_rjr is None, "native hep_rjr extension is not built in this environment")
@unittest.skipIf(hep_fig is None, "hep-fig>=1.0 is not installed in this environment")
class TestDiagnosticsRendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.res, cls.traces, cls.event_tuples = _make_synthetic_sample(
            n_events=80,
            seed=123,
            include_zero_jet=True,
        )

    def _assert_renderable_figure(
        self,
        fig,
        *,
        expect_builder_json: bool = True,
        check_save: bool = True,
    ) -> None:
        self.assertIsInstance(fig, hep_fig.Figure)
        if expect_builder_json:
            spec = fig.to_dict()
            self.assertIsInstance(spec, dict)
            self.assertIn("panels", spec)
            raw_json = fig.to_json()
            parsed = json.loads(raw_json)
            self.assertEqual(parsed["layout"], spec["layout"])
        png = fig.to_png(dpi=96.0)
        self.assertIsInstance(png, bytes)
        self.assertTrue(png.startswith(PNG_SIG))
        self.assertGreater(len(png), 1000)

        if check_save:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_png = Path(tmpdir) / "plot.png"
                tmp_pdf = Path(tmpdir) / "plot.pdf"
                fig.save(tmp_png, dpi=96.0)
                fig.save(tmp_pdf)
                self.assertTrue(tmp_png.exists())
                self.assertTrue(tmp_png.read_bytes().startswith(PNG_SIG))
                self.assertTrue(tmp_pdf.exists())
                self.assertTrue(tmp_pdf.read_bytes().startswith(PDF_SIG))

    def test_1_isr_plateau(self) -> None:
        from hep_rjr import diagnostics

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "plateau.png"
            fig = diagnostics.isr_plateau(
                self.res,
                reference_ratio=0.80,
                reference_label="m_{X1}/m_{X2} = 0.80",
                title="ISR Plateau Check",
                out=out_path,
                dpi=96.0,
            )
            self.assertTrue(out_path.exists())
            self.assertTrue(out_path.read_bytes().startswith(PNG_SIG))
        self._assert_renderable_figure(fig)

        # Also test experiment metadata forwarding + no profile/IQR mode
        fig_cms = diagnostics.isr_plateau(
            self.res,
            bins=20,
            show_profile=False,
            show_iqr=False,
            experiment="cms",
            status="Simulation",
            lumi="138 fb^{-1} (13 TeV)",
        )
        self.assertEqual(fig_cms.to_dict()["experiment"], "cms")
        self._assert_renderable_figure(fig_cms, check_save=False)

    def test_2_combinatoric_margin(self) -> None:
        from hep_rjr import diagnostics

        fig = diagnostics.combinatoric_margin(
            self.traces,
            ambiguous_threshold=0.03,
            title="Combinatoric Decision Margin",
        )
        self._assert_renderable_figure(fig)

        # Custom groups mode
        half = len(self.traces) // 2
        fig_custom = diagnostics.combinatoric_margin(
            groups={"Sample A": self.traces[:half], "Sample B": self.traces[half:]},
            bins=20,
        )
        self._assert_renderable_figure(fig_custom, check_save=False)

    def test_3_jigsaw_comparison_arrays_and_labtree(self) -> None:
        from hep_rjr import diagnostics

        # Mode 1: 1D arrays with ratio pad + reference lines
        m_a = np.asarray(self.res.m_perp)[np.asarray(self.res.valid)]
        m_b = m_a * 1.08 + 5.0
        fig_arr = diagnostics.jigsaw_comparison(
            {"Baseline": m_a, "Scaled": m_b},
            reference_lines={"M_{#Delta}": float(np.median(m_a))},
            title="Jigsaw Comparison",
        )
        self.assertEqual(len(fig_arr.to_dict()["panels"]), 2)
        self._assert_renderable_figure(fig_arr)

        # Mode 2: (LabTree, events, frame) mode using ContraBoost vs MinMassesSq
        tree_cb = _build_pair_tree(use_contraboost=True)
        tree_mm = _build_pair_tree(use_contraboost=False)
        rng = np.random.default_rng(99)
        tree_events = []
        for _ in range(30):
            va = (float(rng.uniform(40, 140)), float(rng.normal(0, 1.0)), float(rng.uniform(-3, 3)), 10.0)
            vb = (float(rng.uniform(40, 140)), float(rng.normal(0, 1.0)), float(rng.uniform(-3, 3)), 10.0)
            met = hep_rjr.Vec3(float(rng.normal(0, 80)), float(rng.normal(0, 80)), 0.0)
            tree_events.append({"visible": {"Va": va, "Vb": vb}, "invisible_met": {"INV": met}})

        fig_tree = diagnostics.jigsaw_comparison(
            {
                "ContraBoost": (tree_cb, tree_events, "Xa"),
                "MinMassesSq": (tree_mm, tree_events, "Xa"),
            },
            bins=20,
            x_title="M_{Xa} [GeV]",
            normalize=True,
            ratio=True,
        )
        self._assert_renderable_figure(fig_tree, check_save=False)

        # Single series / no ratio pad
        fig_single = diagnostics.jigsaw_comparison({"Only": m_a}, ratio=False, normalize=False)
        self.assertEqual(len(fig_single.to_dict()["panels"]), 1)
        self._assert_renderable_figure(fig_single, check_save=False)

    def test_4_correlation_matrix(self) -> None:
        from hep_rjr import diagnostics

        # Pearson with traces (9x9 with dividers [4, 7])
        fig_p = diagnostics.correlation_matrix(
            self.res,
            traces=self.traces,
            method="pearson",
            title="Observable Correlations (Pearson)",
        )
        self._assert_renderable_figure(fig_p, expect_builder_json=False)

        # Spearman without traces (7x7 with divider [4])
        fig_s = diagnostics.correlation_matrix(
            self.res,
            traces=None,
            method="spearman",
            title="Observable Correlations (Spearman)",
        )
        self._assert_renderable_figure(fig_s, expect_builder_json=False, check_save=False)

        # Custom observables mapping
        valid = np.asarray(self.res.valid)
        fig_custom = diagnostics.correlation_matrix(
            self.res,
            observables={
                "p_{T}^{ISR}": np.asarray(self.res.pt_isr)[valid],
                "R_{ISR}": np.asarray(self.res.r_isr)[valid],
                "M_{#perp}": np.asarray(self.res.m_perp)[valid],
            },
        )
        self._assert_renderable_figure(fig_custom, expect_builder_json=False, check_save=False)

        with self.assertRaises(ValueError):
            diagnostics.correlation_matrix(self.res, method="kendall")

    def test_5_boost_ladder(self) -> None:
        from hep_rjr import diagnostics

        # gamma mode on EventTrace (defaults to log_x=True, log_y=True)
        fig_g = diagnostics.boost_ladder(
            self.traces,
            quantity="gamma",
            warn_gamma=20.0,
            title="Edge Lorentz Boost Ladder",
        )
        self.assertTrue(fig_g.to_dict()["panels"][0]["y_axis"].get("log"))
        self._assert_renderable_figure(fig_g)

        # Explicit linear-y override for gamma
        fig_lin = diagnostics.boost_ladder(
            self.traces,
            quantity="gamma",
            log_y=False,
        )
        self.assertFalse(fig_lin.to_dict()["panels"][0]["y_axis"].get("log", False))
        self._assert_renderable_figure(fig_lin, check_save=False)

        # beta mode on EventTrace (defaults to log_x=False, log_y=False)
        fig_b = diagnostics.boost_ladder(
            self.traces,
            quantity="beta",
            title="Edge Velocity Ladder",
        )
        self.assertFalse(fig_b.to_dict()["panels"][0]["y_axis"].get("log", False))
        self._assert_renderable_figure(fig_b, check_save=False)

        # SolvedTree mode from TreeBuilder/LabTree
        tree = _build_pair_tree(use_contraboost=True)
        rng = np.random.default_rng(17)
        solved_list = [
            tree.analyze(
                visible={
                    "Va": (float(rng.uniform(40, 120)), float(rng.normal(0, 1)), float(rng.uniform(-3, 3)), 10.0),
                    "Vb": (float(rng.uniform(40, 120)), float(rng.normal(0, 1)), float(rng.uniform(-3, 3)), 10.0),
                },
                invisible_met={"INV": hep_rjr.Vec3(float(rng.normal(0, 70)), float(rng.normal(0, 70)), 0.0)},
            )
            for _ in range(25)
        ]
        fig_solved = diagnostics.boost_ladder(
            solved_list,
            frames=("X", "Xa", "Xb"),
            quantity="gamma",
        )
        self._assert_renderable_figure(fig_solved, check_save=False)

    def test_6_candidate_sensitivity(self) -> None:
        from hep_rjr import diagnostics

        fig = diagnostics.candidate_sensitivity(
            self.traces,
            rank=1,
            lumi="Simulated Toy MC",
            title="Candidate Flip Sensitivity",
        )
        spec = fig.to_dict()
        self.assertEqual(len(spec["panels"]), 2)
        self.assertEqual(spec.get("header_right"), "Simulated Toy MC")
        self._assert_renderable_figure(fig)

    def test_7_overview_with_and_without_traces(self) -> None:
        from hep_rjr import diagnostics

        # With traces
        fig_with = diagnostics.overview(
            self.res,
            traces=self.traces,
            reference_ratio=0.80,
            lumi="Simulated Toy MC",
            title="RJR Diagnostics Overview",
        )
        spec_with = fig_with.to_dict()
        self.assertEqual(len(spec_with["panels"]), 4)
        self.assertEqual(spec_with.get("header_right"), "Simulated Toy MC")
        self.assertAlmostEqual(spec_with["panels"][2]["x_axis"]["label_size"], 0.028)
        self._assert_renderable_figure(fig_with)

        # Without traces (fallback panels)
        fig_without = diagnostics.overview(
            self.res,
            traces=None,
            reference_ratio=0.80,
        )
        spec_without = fig_without.to_dict()
        self.assertEqual(len(spec_without["panels"]), 4)
        self.assertAlmostEqual(spec_without["panels"][3]["x_axis"]["label_size"], 0.028)
        self._assert_renderable_figure(fig_without, check_save=False)

    def test_edge_cases_empty_and_small_samples(self) -> None:
        from hep_rjr import diagnostics

        # Empty columnar result (0 events)
        empty_res = hep_rjr.jets_leps_isr(
            (
                np.array([0], dtype=np.int64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
            ),
            (
                np.array([0], dtype=np.int64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
                np.array([], dtype=np.float64),
            ),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
        self._assert_renderable_figure(diagnostics.isr_plateau(empty_res), check_save=False)
        self._assert_renderable_figure(diagnostics.combinatoric_margin([]), check_save=False)
        self._assert_renderable_figure(diagnostics.boost_ladder([]), check_save=False)
        self._assert_renderable_figure(diagnostics.candidate_sensitivity([]), check_save=False)
        self._assert_renderable_figure(diagnostics.overview(empty_res), check_save=False)
        self._assert_renderable_figure(
            diagnostics.correlation_matrix(empty_res),
            expect_builder_json=False,
            check_save=False,
        )

        # Single-jet trace (n_outer_candidates == 1, skipped gracefully by margin/sensitivity)
        one_jet_trace = hep_rjr.trace_jets_leps_isr(
            [(220.0, 0.3, 0.5, 12.0)],
            [(30.0, -0.2, -2.5, 0.10566)],
            (180.0, -2.6),
        )
        self._assert_renderable_figure(
            diagnostics.combinatoric_margin([one_jet_trace]),
            check_save=False,
        )
        self._assert_renderable_figure(
            diagnostics.candidate_sensitivity([one_jet_trace]),
            check_save=False,
        )
        self._assert_renderable_figure(
            diagnostics.boost_ladder([one_jet_trace]),
            check_save=False,
        )

    @unittest.skipIf(ak is None, "awkward is not installed in this environment")
    def test_awkward_inputs(self) -> None:
        from hep_rjr import diagnostics

        jets = ak.zip(
            {
                "pt": ak.Array([[320.0, 75.0, 40.0], [280.0, 60.0], []]),
                "eta": ak.Array([[0.5, -0.4, 0.9], [-0.3, 0.7], []]),
                "phi": ak.Array([[0.8, -2.1, -2.5], [1.2, -1.9], []]),
                "mass": ak.Array([[18.0, 9.0, 7.0], [15.0, 8.0], []]),
            }
        )
        leps = ak.zip(
            {
                "pt": ak.Array([[32.0, 18.0], [25.0], [20.0]]),
                "eta": ak.Array([[0.1, -0.3], [0.2], [0.0]]),
                "phi": ak.Array([[-2.2, -2.0], [-1.8], [0.5]]),
                "mass": ak.Array([[0.1057, 0.1057], [0.0005], [0.1057]]),
            }
        )
        met = ak.zip({"pt": ak.Array([260.0, 220.0, 100.0]), "phi": ak.Array([-2.3, -1.9, -2.5])})

        res_ak = hep_rjr.jets_leps_isr(jets, leps, met)
        self._assert_renderable_figure(diagnostics.isr_plateau(res_ak), check_save=False)
        self._assert_renderable_figure(
            diagnostics.correlation_matrix(res_ak),
            expect_builder_json=False,
            check_save=False,
        )
        self._assert_renderable_figure(diagnostics.overview(res_ak), check_save=False)

    def test_8_tree_diagram(self) -> None:
        from hep_rjr import diagnostics

        # Prebuilt JetsLeps_ISR & Leps_ISR LabTrees
        fig_jl = diagnostics.tree_diagram(
            hep_rjr.LabTree.jets_leps_isr(),
            title="JetsLeps_ISR Schematic",
        )
        self.assertIn("sidebar", fig_jl.to_dict())
        self._assert_renderable_figure(fig_jl)

        fig_l = diagnostics.tree_diagram(hep_rjr.LabTree.leps_isr())
        self._assert_renderable_figure(fig_l, check_save=False)

        # Accepts unbuilt TreeBuilder and raw topology dict + toggle options
        b = hep_rjr.TreeBuilder("LAB")
        cm = b.add_decay_frame("CM", b.lab_frame)
        b.add_visible_frame("Va", cm)
        b.add_visible_frame("Vb", cm)
        fig_builder = diagnostics.tree_diagram(
            b,
            show_groups=False,
            show_jigsaws=False,
            experiment="cms",
            status="Simulation",
            lumi="138 fb^{-1} (13 TeV)",
        )
        self.assertIn("CMS", fig_builder.to_dict().get("header_left", ""))
        self._assert_renderable_figure(fig_builder, check_save=False)

        # Synthetic wide 12-leaf topology dict
        frames = [
            {"id": 0, "name": "LAB", "kind": "Lab", "parent": None, "children": [1], "group": None, "min_mass": 0.0},
            {"id": 1, "name": "CM", "kind": "Decay", "parent": 0, "children": list(range(2, 14)), "group": None, "min_mass": 0.0},
        ]
        for idx in range(2, 14):
            frames.append({
                "id": idx,
                "name": f"Leaf_{idx}",
                "kind": "Invisible" if idx % 3 == 0 else "Visible",
                "parent": 1,
                "children": [],
                "group": None,
                "min_mass": 0.0,
            })
        fig_wide = diagnostics.tree_diagram({"lab_frame": 0, "frames": frames, "groups": [], "jigsaws": []})
        self._assert_renderable_figure(fig_wide, check_save=False)

    def test_limit_cases_sidebars_dense_matrices_and_validation(self) -> None:
        from hep_rjr import diagnostics

        rng = np.random.default_rng(321)

        # 1. Many groups -> auto right sidebar on combinatoric_margin
        many_groups = {
            f"MultiplicityGroup_{i}_LongName": self.traces[i * 6 : (i + 1) * 6]
            for i in range(8)
        }
        fig_mg = diagnostics.combinatoric_margin(groups=many_groups)
        self.assertIn("sidebar", fig_mg.to_dict())
        self._assert_renderable_figure(fig_mg, check_save=False)

        # 2. Many rules + close reference lines -> auto sidebar + staggered callouts
        many_rules = {f"Rule_{i}_LongVariant": rng.normal(120 + 15 * i, 25, size=200) for i in range(7)}
        fig_jr = diagnostics.jigsaw_comparison(
            many_rules,
            reference_lines={f"Ref_{k}": 110.0 + 12.0 * k for k in range(6)},
        )
        self.assertIn("sidebar", fig_jr.to_dict())
        self._assert_renderable_figure(fig_jr, check_save=False)

        # 3. Dense 18x18 correlation matrix (auto disables text above 16x16) + all-NaN partial dict
        obs_18 = {f"Var_{i:02d}": rng.normal(0, 1, size=80) for i in range(18)}
        fig_18 = diagnostics.correlation_matrix(None, observables=obs_18, dividers=[6, 12])
        self._assert_renderable_figure(fig_18, expect_builder_json=False, check_save=False)
        fig_nan = diagnostics.correlation_matrix({"pt_isr": [math.nan], "r_isr": [math.nan]})
        self._assert_renderable_figure(fig_nan, expect_builder_json=False, check_save=False)

        # 4. High-combinatorics 10-jet event (1023 candidates) + LAB single-bin spike
        jets_10 = [(320.0 if j == 0 else 45.0 + j, 0.2 * (j - 4), 0.5 * j - 2.0, 8.0) for j in range(10)]
        tr_10 = hep_rjr.trace_jets_leps_isr(jets_10, [(25.0, 0.1, -2.1, 0.10566)], (250.0, -2.5))
        self.assertEqual(tr_10.n_outer_candidates, 1023)
        self._assert_renderable_figure(diagnostics.combinatoric_margin([tr_10]), check_save=False)
        self._assert_renderable_figure(diagnostics.candidate_sensitivity([tr_10], rank=1), check_save=False)
        self._assert_renderable_figure(diagnostics.boost_ladder([tr_10], frames=("LAB",)), check_save=False)

        # 5. Low R_ISR auto-range + LepsIsrResult overview with CMS header
        fig_low = diagnostics.isr_plateau(
            {"pt_isr": rng.uniform(100, 600, size=100), "r_isr": rng.normal(0.20, 0.05, size=100)},
            reference_ratio=0.20,
        )
        self._assert_renderable_figure(fig_low, check_save=False)

        j_off = np.arange(0, 21, dtype=np.int64)
        l_off = np.arange(0, 42, 2, dtype=np.int64)
        leps_res = hep_rjr.leps_isr_batch(
            j_off, rng.uniform(150, 450, 20), rng.uniform(-2, 2, 20), rng.uniform(-3, 3, 20), np.full(20, 10.0),
            l_off, rng.uniform(15, 50, 40), rng.uniform(-2, 2, 40), rng.uniform(-3, 3, 40), np.full(40, 0.1057),
            rng.uniform(150, 400, 20), rng.uniform(-3, 3, 20),
        )
        fig_leps = diagnostics.overview(
            leps_res,
            traces=None,
            experiment="cms",
            status="Simulation",
            lumi="138 fb^{-1} (13 TeV)",
        )
        self.assertIn("CMS", fig_leps.to_dict().get("header_left", ""))
        self._assert_renderable_figure(fig_leps, check_save=False)

        # 6. Validation errors for inverted/invalid arguments
        with self.assertRaises(ValueError):
            diagnostics.isr_plateau(self.res, pt_range=(500.0, 100.0))
        with self.assertRaises(ValueError):
            diagnostics.combinatoric_margin(self.traces, x_range=(2.0, -4.0))
        with self.assertRaises(ValueError):
            diagnostics.jigsaw_comparison({"A": [1.0, 2.0]}, bins=[0.0, 2.0, 1.0])
        with self.assertRaises(ValueError):
            diagnostics.boost_ladder(self.traces, x_range=(-1.0, 10.0), log_x=True)
        with self.assertRaises(ValueError):
            diagnostics.candidate_sensitivity(self.traces, rank=0)
        with self.assertRaises(ValueError):
            diagnostics.tree_diagram({"lab_frame": 0, "frames": []})

    def test_custom_binning_options_across_builders(self) -> None:
        from hep_rjr import diagnostics

        # isr_plateau: explicit (x_edges, y_count) + independent profile_bins
        fig_p = diagnostics.isr_plateau(
            self.res,
            bins=([100.0, 200.0, 350.0, 500.0, 750.0], 20),
            profile_bins=[100.0, 250.0, 450.0, 750.0],
        )
        self._assert_renderable_figure(fig_p, check_save=False)

        # combinatoric_margin: explicit variable edges without needing x_range
        fig_m = diagnostics.combinatoric_margin(
            self.traces,
            bins=[-4.0, -2.5, -1.5, -0.5, 0.5, 2.0],
        )
        self._assert_renderable_figure(fig_m, check_save=False)

        # boost_ladder: explicit log-spaced edges
        fig_b = diagnostics.boost_ladder(
            self.traces,
            bins=[1.0, 1.5, 2.5, 5.0, 10.0, 25.0, 60.0],
        )
        self._assert_renderable_figure(fig_b, check_save=False)

        # candidate_sensitivity: per-panel (risr_bins, mperp_bins) counts and explicit edges
        fig_s1 = diagnostics.candidate_sensitivity(self.traces, bins=(20, 40))
        self._assert_renderable_figure(fig_s1, check_save=False)
        fig_s2 = diagnostics.candidate_sensitivity(
            self.traces,
            bins=([-0.4, -0.1, 0.0, 0.1, 0.4], [-1.0, -0.4, 0.0, 0.4, 1.0]),
        )
        self._assert_renderable_figure(fig_s2, check_save=False)

        # overview: global int bins AND per-panel dict + profile_bins
        fig_o1 = diagnostics.overview(self.res, traces=self.traces, bins=20, profile_bins=10)
        self._assert_renderable_figure(fig_o1, check_save=False)
        fig_o2 = diagnostics.overview(
            self.res,
            traces=None,
            bins={
                "plateau": (20, 16),
                "m_perp": 18,
                "angular": 16,
                "asymmetry": [-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0],
            },
            profile_bins=8,
        )
        self._assert_renderable_figure(fig_o2, check_save=False)

        # Invalid overview bins keys / negative counts
        with self.assertRaises(ValueError):
            diagnostics.overview(self.res, bins={"nonexistent_panel": 10})
        with self.assertRaises(ValueError):
            diagnostics.overview(self.res, bins=0)
        with self.assertRaises(ValueError):
            diagnostics.boost_ladder(self.traces, bins=[-1.0, 2.0, 5.0], log_x=True)


# ---------------------------------------------------------------------------
# Lightweight mock helpers for standalone value-asserting tests
# ---------------------------------------------------------------------------


@dataclass
class _MockVec3:
    mag: float


@dataclass
class _MockObs:
    pt_isr: float
    r_isr: float
    m_perp: float = 120.0
    gamma_t: float = 0.8
    cos_cm: float = 0.1
    cos_s: float = -0.2
    dphi_cm_i: float = 1.5
    m_x2a: float = 80.0
    m_x2b: float = 75.0
    n_jet_isr: int = 1
    n_jet_s: int = 2


class _MockTrace:
    """Lightweight EventTrace stand-in supporting boost, margin, sensitivity, and observables."""

    def __init__(
        self,
        *,
        boosts: dict[str, tuple[float, float]] | None = None,
        margin: float | None = 0.1,
        m_i: float = 50.0,
        obs: _MockObs | None = None,
        alt_obs: _MockObs | None = None,
        n_outer_candidates: int = 3,
    ) -> None:
        self._boosts = boosts or {"CM": (0.6, 1.25), "S": (0.8, 1.6667)}
        self.runner_up_margin = margin
        self.m_i = m_i
        self._obs = obs or _MockObs(pt_isr=300.0, r_isr=0.8)
        self._alt_obs = alt_obs or _MockObs(pt_isr=300.0, r_isr=0.85, m_perp=132.0)
        self.n_outer_candidates = n_outer_candidates
        self.n_recorded_candidates = n_outer_candidates
        self.obs_call_count = 0

    def observables(self) -> _MockObs:
        self.obs_call_count += 1
        return self._obs

    def select_candidate(self, rank: int) -> _MockTrace:
        return _MockTrace(
            boosts=self._boosts,
            margin=self.runner_up_margin,
            m_i=self.m_i,
            obs=self._alt_obs,
            n_outer_candidates=self.n_outer_candidates,
        )

    def edge_boost(self, frame: str) -> tuple[_MockVec3, float]:
        if frame not in self._boosts:
            raise ValueError(f"Unknown frame {frame!r}")
        beta, gamma = self._boosts[frame]
        return (_MockVec3(beta), gamma)

    def node_names(self) -> list[str]:
        return ["LAB", *self._boosts.keys()]


def _has_balanced_braces(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _reference_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Independent reference Spearman rank correlation using explicit tie-averaged ranks."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]

    def _slow_rank(a: np.ndarray) -> np.ndarray:
        n = len(a)
        order = sorted(range(n), key=lambda idx: float(a[idx]))
        out = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and a[order[j]] == a[order[i]]:
                j += 1
            r = 0.5 * (i + j - 1) + 1.0
            for k in range(i, j):
                out[order[k]] = r
            i = j
        return out

    rx = _slow_rank(xv)
    ry = _slow_rank(yv)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    return float(np.dot(dx, dy) / (np.linalg.norm(dx) * np.linalg.norm(dy)))


class TestDiagnosticsStandaloneImportAndStubs(unittest.TestCase):
    """Tests that do NOT require native hep_rjr or hep_fig to be installed."""

    def test_lazy_import_in_fresh_subprocess_without_hep_fig(self) -> None:
        """Loading diagnostics.py in an isolated subprocess must not eagerly import hep_fig."""
        script = (
            "import importlib.util, sys\n"
            "sys.modules['hep_fig'] = None\n"
            f"spec = importlib.util.spec_from_file_location('diag_sub', {str(_DIAGNOSTICS_PATH)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules['diag_sub'] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "assert sys.modules.get('hep_fig') is None\n"
            "try:\n"
            "    mod.isr_plateau({'pt_isr': [100.0], 'r_isr': [0.8]})\n"
            "except ImportError as exc:\n"
            "    msg = str(exc)\n"
            "    assert 'hep-fig>=1.0' in msg, msg\n"
            "    assert 'hep-rjr[plots]' in msg, msg\n"
            "else:\n"
            "    raise AssertionError('Expected ImportError when hep_fig is blocked')\n"
            "print('LAZY_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
        self.assertIn("LAZY_OK", proc.stdout)

    def test_hep_fig_version_check_rejects_pre_1_0(self) -> None:
        """_import_hep_fig must reject hep_fig < 1.0 with an actionable ImportError."""
        old_hf = types.ModuleType("hep_fig")
        old_hf.__version__ = "0.9.4"  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"hep_fig": old_hf}):
            with self.assertRaises(ImportError) as ctx:
                diag_mod._import_hep_fig()
        msg = str(ctx.exception)
        self.assertIn("hep-fig>=1.0", msg)
        self.assertIn("0.9.4", msg)

    def test_diagnostics_pyi_matches_runtime_exports_and_signatures(self) -> None:
        """Every public symbol in diagnostics.pyi must exist at runtime and match signatures."""
        src = _DIAGNOSTICS_PYI_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(_DIAGNOSTICS_PYI_PATH))

        stub_all: list[str] | None = None
        public_names: set[str] = set()
        stub_funcs: dict[str, ast.FunctionDef] = {}

        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                if not node.name.startswith("_"):
                    public_names.add(node.name)
                    stub_funcs[node.name] = node
            elif isinstance(node, ast.ClassDef):
                if not node.name.startswith("_"):
                    public_names.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        if tgt.id == "__all__":
                            stub_all = ast.literal_eval(node.value)
                        elif not tgt.id.startswith("_"):
                            public_names.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if not node.target.id.startswith("_"):
                    public_names.add(node.target.id)

        self.assertIsNotNone(stub_all)
        self.assertEqual(stub_all, list(diag_mod.__all__))
        self.assertEqual(set(diag_mod.__all__), EXPECTED_EXPORTS)

        # Every non-underscore symbol defined in the stub must exist at runtime.
        runtime_names = set(vars(diag_mod).keys())
        missing = public_names - runtime_names
        self.assertEqual(missing, set(), f"Stub exports non-existent runtime symbols: {sorted(missing)}")

        # Every exported function in __all__ must be present in the stub with matching parameters.
        self.assertEqual(set(stub_funcs.keys()), EXPECTED_EXPORTS)
        for fn_name, fn_node in stub_funcs.items():
            rt_sig = inspect.signature(getattr(diag_mod, fn_name))
            stub_pos = [a.arg for a in fn_node.args.args]
            stub_kwonly = [a.arg for a in fn_node.args.kwonlyargs]
            rt_pos = [
                p.name
                for p in rt_sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            rt_kwonly = [
                p.name
                for p in rt_sig.parameters.values()
                if p.kind == inspect.Parameter.KEYWORD_ONLY
            ]
            self.assertEqual(stub_pos, rt_pos, f"Positional args mismatch for {fn_name}")
            self.assertEqual(stub_kwonly, rt_kwonly, f"Keyword-only args mismatch for {fn_name}")

    def test_fraction_hist_total_finite_denominator_and_under_over(self) -> None:
        """_fraction_hist uses total finite count as denominator and counts under/overflow."""
        vals = np.array([math.nan, math.inf, -math.inf, -5.0, 0.5, 1.5, 10.0, 20.0])
        edges = np.array([0.0, 1.0, 2.0])

        # clip=True folds underflow (-5.0) into bin 0 and overflow (10.0, 20.0) into bin 1.
        frac_c, n_u_c, n_o_c = diag_mod._fraction_hist(vals, edges, clip=True)
        self.assertEqual((n_u_c, n_o_c), (1, 2))
        np.testing.assert_allclose(frac_c, [2.0 / 5.0, 3.0 / 5.0])
        self.assertAlmostEqual(float(frac_c.sum()), 1.0)

        # clip=False keeps denominator = 5 (ALL finite values), leaving under/over out of bins.
        frac_nc, n_u_nc, n_o_nc = diag_mod._fraction_hist(vals, edges, clip=False)
        self.assertEqual((n_u_nc, n_o_nc), (1, 2))
        np.testing.assert_allclose(frac_nc, [1.0 / 5.0, 1.0 / 5.0])
        self.assertAlmostEqual(float(frac_nc.sum()), 2.0 / 5.0)

        # Empty / all-NaN returns zeros cleanly.
        frac_e, nu_e, no_e = diag_mod._fraction_hist([math.nan, math.inf], edges)
        self.assertEqual((nu_e, no_e), (0, 0))
        np.testing.assert_allclose(frac_e, [0.0, 0.0])

    def test_format_frame_tlatex_does_not_subscript_particle_names(self) -> None:
        """Two-letter particle/frame names like Mu/El/CM must not be subscripted."""
        for untouched in ("Mu", "El", "CM", "Nu", "Ta", "Ba", "ISR", "LAB", "Leaf_12", "X_{2a}"):
            self.assertEqual(diag_mod._format_frame_tlatex(untouched), untouched)
        expected_sub = {
            "X2a": "X_{2a}",
            "X1b": "X_{1b}",
            "D0": "D_{0}",
            "Va": "V_{a}",
            "Vb": "V_{b}",
            "Ja": "J_{a}",
            "Jb": "J_{b}",
            "La": "L_{a}",
            "Lb": "L_{b}",
            "sJa": "sJ_{a}",
            "sLb": "sL_{b}",
            "Ia": "I_{a}",
            "Ib": "I_{b}",
            "Pa": "P_{a}",
            "Pb": "P_{b}",
        }
        for raw, expected in expected_sub.items():
            self.assertEqual(diag_mod._format_frame_tlatex(raw), expected)

    def test_truncate_label_never_produces_unbalanced_braces(self) -> None:
        """_truncate_label must keep braces balanced across arbitrary cut lengths."""
        tricky_inputs = [
            "X_{very_long_subscript_name}",
            "#bf{VeryLongBoldFrameLabel}",
            "#bf{X_{very_long_nested_subscript}}",
            "#bf{#it{DeeplyNestedFormattingLabel}}",
            "M_{#perp} + #Delta#phi_{CM,I} extra suffix",
            "a_{b_{c_{d_long_inner}}}",
            "Prefix #rightarrow VeryLongChild_{sub_label}",
        ]
        for text in tricky_inputs:
            for max_chars in range(6, 32):
                out = diag_mod._truncate_label(text, max_chars=max_chars)
                self.assertTrue(
                    _has_balanced_braces(out),
                    f"Unbalanced braces for text={text!r}, max_chars={max_chars}: {out!r}",
                )
                # Ensure no dangling bare '#' or '_'/'^' directly preceding '...'
                before_dots = out.split("...", 1)[0]
                self.assertFalse(before_dots.endswith(("#", "_", "^")), f"Dangling token in {out!r}")


@unittest.skipIf(hep_fig is None, "hep-fig>=1.0 is not installed in this environment")
class TestDiagnosticsValueAssertions(unittest.TestCase):
    """Concrete numeric assertions via fig.to_dict() against real hep-fig (no native ext required)."""

    def _assert_png_renders(self, fig) -> None:
        png = fig.to_png(dpi=96.0)
        self.assertIsInstance(png, bytes)
        self.assertTrue(png.startswith(PNG_SIG))
        self.assertGreater(len(png), 1000)

    def test_isr_plateau_unbiased_median_and_iqr_reproducing_025_vs_080_bug(self) -> None:
        """Finding #1: plateau median/IQR must NOT truncate r_isr to risr_range."""
        # 55% of events at r_isr = 0.25 (below default [0.45, 1.15]), 45% at r_isr = 0.80.
        # Old truncated code dropped all 0.25 events and plotted median = 0.80 instead of 0.25!
        n_low = 55
        n_hi = 45
        pt_bin1 = np.full(n_low + n_hi, 250.0)
        pt_bin2 = np.full(n_low + n_hi, 350.0)
        r_dist = np.concatenate([np.full(n_low, 0.25), np.full(n_hi, 0.80)])
        res = {
            "pt_isr": np.concatenate([pt_bin1, pt_bin2]),
            "r_isr": np.concatenate([r_dist, r_dist]),
        }

        # Verify both explicit risr_range=(0.45, 1.15) AND auto-selected (0.45, 1.15) (in_default == 0.45)
        for risr_rng in ((0.45, 1.15), None):
            fig = diag_mod.isr_plateau(
                res,
                pt_range=(200.0, 400.0),
                risr_range=risr_rng,
                bins=(10, 10),
                profile_bins=[200.0, 300.0, 400.0],
            )
            layers = fig.to_dict()["panels"][0]["layers"]
            med_curves = [ly for ly in layers if ly["kind"] == "curve" and ly.get("label") == "Bin median"]
            iqr_bands = [ly for ly in layers if ly["kind"] == "band" and "IQR" in str(ly.get("label", ""))]
            self.assertEqual(len(med_curves), 1)
            self.assertEqual(len(iqr_bands), 1)
            np.testing.assert_allclose(med_curves[0]["y"], [0.25, 0.25], atol=1e-12)
            np.testing.assert_allclose(iqr_bands[0]["y_lo"], [0.25, 0.25], atol=1e-12)
            np.testing.assert_allclose(iqr_bands[0]["y_hi"], [0.80, 0.80], atol=1e-12)
            self._assert_png_renders(fig)

    def test_boost_ladder_rare_tail_dropped_edges_logx_range_and_bare_str_frames(self) -> None:
        """Finding #2 & #7: <1e-4 tail visible, beta>=1 dropped note, log-x lower bound, bare str frames."""
        # 19,999 bulk events at gamma=1.5 + 1 rare tail event at gamma=25.0 (frac = 5e-5 < 1e-4)
        # plus 3 degenerate edges with beta=1.0, gamma=inf and 1 with beta=1.05, gamma=nan.
        traces = [_MockTrace(boosts={"CM": (0.745, 1.5)}) for _ in range(19_999)]
        traces.append(_MockTrace(boosts={"CM": (0.9992, 25.0)}))
        for _ in range(3):
            traces.append(_MockTrace(boosts={"CM": (1.0, math.inf)}))
        traces.append(_MockTrace(boosts={"CM": (1.05, math.nan)}))

        # Pass bare string frames="CM" and explicit positive log-x lower bound < 1.0 (0.8)
        fig = diag_mod.boost_ladder(
            traces,
            frames="CM",
            quantity="gamma",
            bins=20,
            x_range=(0.8, 40.0),
            log_x=True,
            log_y=True,
        )
        p0 = fig.to_dict()["panels"][0]
        # 1. Explicit positive lower x_range bound in log-x mode is respected (NOT clamped to 1.0)
        self.assertAlmostEqual(p0["x_axis"]["range"][0], 0.8)
        self.assertAlmostEqual(p0["x_axis"]["range"][1], 40.0)
        # 2. Log-y floor drops below 1e-4 so the 5e-5 bin is visible!
        self.assertTrue(p0["y_axis"]["log"])
        self.assertLess(p0["y_axis"]["range"][0], 5e-5)
        # 3. Exactly one frame histogram (bare string "CM" not iterated as 'C', 'M')
        step_hists = [ly for ly in p0["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"]
        self.assertEqual(len(step_hists), 1)
        self.assertIn("LAB #rightarrow CM", step_hists[0]["label"])
        vals = np.asarray(step_hists[0]["values"], dtype=np.float64)
        self.assertAlmostEqual(float(vals.sum()), 1.0, places=12)
        self.assertTrue(np.any(np.isclose(vals, 1.0 / 20_000.0, rtol=1e-9)))
        # 4. Dropped beta>=1 edge count (4) annotated on the figure
        ann_texts = [ly["text"] for ly in p0["layers"] if ly["kind"] == "annotation"]
        self.assertTrue(any("Dropped" in t and "4" in t for t in ann_texts), ann_texts)
        self._assert_png_renders(fig)

        # Also verify explicit small positive x_range in beta log-x mode (< 1e-3) is respected
        beta_traces = [_MockTrace(boosts={"CM": (5e-5, 1.0001)}) for _ in range(10)]
        fig_b = diag_mod.boost_ladder(
            beta_traces,
            frames="CM",
            quantity="beta",
            x_range=(1e-5, 1.0),
            log_x=True,
            log_y=False,
        )
        self.assertAlmostEqual(fig_b.to_dict()["panels"][0]["x_axis"]["range"][0], 1e-5)
        self._assert_png_renders(fig_b)

        with self.assertRaises(TypeError):
            diag_mod.boost_ladder(beta_traces, frames=b"CM")  # type: ignore[arg-type]

    def test_fraction_hist_consistency_and_under_over_annotations_across_plots(self) -> None:
        """Finding #3: fraction histograms use total finite denominator and annotate under/overflow."""
        # combinatoric_margin with underflow (exact tie margin=0.0) and overflow (margin=1e4 -> log10=4 > 2)
        m_traces = [
            _MockTrace(margin=0.0),       # underflow (< -4)
            _MockTrace(margin=0.01),      # in-range (-2)
            _MockTrace(margin=1.0),       # in-range (0)
            _MockTrace(margin=1.0e4),     # overflow (> 2)
        ]
        fig_cm = diag_mod.combinatoric_margin(m_traces, bins=6, x_range=(-4.0, 2.0))
        p_cm = fig_cm.to_dict()["panels"][0]
        step_cm = [ly for ly in p_cm["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"]
        self.assertEqual(len(step_cm), 1)
        vals_cm = np.asarray(step_cm[0]["values"])
        self.assertAlmostEqual(float(vals_cm.sum()), 1.0, places=12)
        # First bin holds the 1 underflow event (0.25); last bin holds the 1 overflow event (0.25).
        self.assertAlmostEqual(float(vals_cm[0]), 0.25, places=12)
        self.assertAlmostEqual(float(vals_cm[-1]), 0.25, places=12)
        anns_cm = [ly["text"] for ly in p_cm["layers"] if ly["kind"] == "annotation"]
        self.assertTrue(any("Underflow: 1" in t and "Overflow: 1" in t for t in anns_cm), anns_cm)
        self._assert_png_renders(fig_cm)

        # candidate_sensitivity with under/overflow shifts
        s_traces = [
            _MockTrace(obs=_MockObs(300.0, 0.8, m_perp=100.0), alt_obs=_MockObs(300.0, 0.1, m_perp=300.0)),   # d_risr=-0.7 (under), rel_m=+2.0 (over)
            _MockTrace(obs=_MockObs(300.0, 0.8, m_perp=100.0), alt_obs=_MockObs(300.0, 0.85, m_perp=110.0)),  # in-range
            _MockTrace(obs=_MockObs(300.0, 0.8, m_perp=100.0), alt_obs=_MockObs(300.0, 0.75, m_perp=90.0)),   # in-range
            _MockTrace(obs=_MockObs(300.0, 0.8, m_perp=100.0), alt_obs=_MockObs(300.0, 1.5, m_perp=105.0)),   # d_risr=+0.7 (over)
        ]
        fig_cs = diag_mod.candidate_sensitivity(
            s_traces,
            bins=4,
            risr_range=(-0.4, 0.4),
            mperp_rel_range=(-1.0, 1.0),
        )
        p_risr, p_mperp = fig_cs.to_dict()["panels"]
        h_risr = [ly for ly in p_risr["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"][0]
        self.assertAlmostEqual(float(np.sum(h_risr["values"])), 1.0, places=12)
        anns_risr = [ly["text"] for ly in p_risr["layers"] if ly["kind"] == "annotation"]
        self.assertTrue(any("Underflow: 1" in t and "Overflow: 1" in t for t in anns_risr), anns_risr)
        anns_mp = [ly["text"] for ly in p_mperp["layers"] if ly["kind"] == "annotation"]
        self.assertTrue(any("Overflow: 1" in t for t in anns_mp), anns_mp)
        self._assert_png_renders(fig_cs)

    def test_overview_abs_dphi_met_v_and_missing_mperp_gammat(self) -> None:
        """Finding #4 & #7: overview takes abs(dphi_met_v) and degrades gracefully without m_perp/gamma_t."""
        n = 40
        base = {
            "pt_isr": np.linspace(200.0, 500.0, n),
            "r_isr": np.full(n, 0.8),
        }
        # All-negative dphi_met_v (-0.75*pi) vs all-positive (+0.75*pi), with NO m_perp and NO gamma_t!
        res_neg = {**base, "dphi_met_v": np.full(n, -0.75 * math.pi)}
        res_pos = {**base, "dphi_met_v": np.full(n, +0.75 * math.pi)}

        fig_neg = diag_mod.overview(res_neg, bins={"angular": 4})
        fig_pos = diag_mod.overview(res_pos, bins={"angular": 4})

        # Panel (0, 1) degraded gracefully without crashing
        p01_neg = fig_neg.to_dict()["panels"][1]
        p01_anns = [ly["text"] for ly in p01_neg["layers"] if ly["kind"] == "annotation"]
        self.assertTrue(any("not in result" in t for t in p01_anns), p01_anns)

        # Panel (1, 0) angular density must be IDENTICAL for -0.75*pi and +0.75*pi (spike in bin [0.75, 1.0] or [0.5, 0.75])
        p10_neg = fig_neg.to_dict()["panels"][2]
        p10_pos = fig_pos.to_dict()["panels"][2]
        h_neg = [ly for ly in p10_neg["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"][0]
        h_pos = [ly for ly in p10_pos["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"][0]
        np.testing.assert_allclose(h_neg["values"], h_pos["values"], rtol=0, atol=1e-12)
        self.assertGreater(float(np.max(h_neg["values"])), 0.0)
        self._assert_png_renders(fig_neg)

        # Also test overview with cos_cm/cos_s + signed dphi_met_v + fallback m_s (still no m_perp/gamma_t)
        res_with_cos = {
            **base,
            "m_s": np.linspace(100.0, 400.0, n),
            "cos_cm": np.linspace(-0.9, 0.9, n),
            "cos_s": np.linspace(-0.8, 0.8, n),
            "dphi_met_v": np.full(n, -0.6 * math.pi),
        }
        fig_cos = diag_mod.overview(res_with_cos)
        p10_cos = fig_cos.to_dict()["panels"][2]
        dphi_hists = [
            ly for ly in p10_cos["layers"]
            if ly["kind"] == "hist" and ly.get("draw") == "step" and "#Delta#phi_{MET,V}" in str(ly.get("label", ""))
        ]
        self.assertEqual(len(dphi_hists), 1)
        self.assertAlmostEqual(float(dphi_hists[0]["edges"][0]), 0.0)
        self.assertAlmostEqual(float(dphi_hists[0]["edges"][-1]), 1.0)
        self.assertGreater(float(np.max(dphi_hists[0]["values"])), 0.0)
        self._assert_png_renders(fig_cos)

    def test_jigsaw_comparison_numpy_edges_and_bins_validation(self) -> None:
        """Finding #5: jigsaw_comparison accepts np.ndarray edges and rejects bins <= 0."""
        edges = np.array([0.0, 25.0, 50.0, 100.0])
        a = np.array([10.0, 10.0, 30.0, 75.0, 200.0])  # 5 finite, 1 overflow
        b = np.array([10.0, 30.0, 30.0, 75.0])         # 4 finite, 0 overflow

        fig = diag_mod.jigsaw_comparison({"A": a, "B": b}, bins=edges, normalize=True, ratio=True)
        main_panel = fig.to_dict()["panels"][0]
        step_hists = [ly for ly in main_panel["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"]
        self.assertEqual(len(step_hists), 2)
        np.testing.assert_allclose(step_hists[0]["edges"], [0.0, 25.0, 50.0, 100.0])
        # A: bin0=2/5, bin1=1/5, bin2=(1+1 overflow)/5 = 2/5
        np.testing.assert_allclose(step_hists[0]["values"], [0.4, 0.2, 0.4])
        # B: bin0=1/4, bin1=2/4, bin2=1/4
        np.testing.assert_allclose(step_hists[1]["values"], [0.25, 0.5, 0.25])
        anns = [ly["text"] for ly in main_panel["layers"] if ly["kind"] == "annotation"]
        self.assertTrue(any("Overflow: 1" in t for t in anns), anns)
        self._assert_png_renders(fig)

        for bad_bins in (0, -3, True, 2.5, np.array([10.0, 5.0])):
            with self.assertRaises(ValueError):
                diag_mod.jigsaw_comparison({"A": a}, bins=bad_bins)  # type: ignore[arg-type]

    def test_unified_tuple_vs_list_bin_spec_rule(self) -> None:
        """Finding #6: tuple(20, 40) is per-axis counts; list[20, 40] / ndarray is explicit edges."""
        res = {
            "pt_isr": np.linspace(25.0, 35.0, 30),
            "r_isr": np.linspace(25.0, 35.0, 30),
        }
        # 1. isr_plateau with tuple (20, 40) -> 20 x-bins, 40 y-bins
        fig_p_tup = diag_mod.isr_plateau(res, bins=(20, 40), show_profile=False, show_iqr=False)
        hm_tup = [ly for ly in fig_p_tup.to_dict()["panels"][0]["layers"] if ly["kind"] == "heatmap"][0]
        self.assertEqual(len(hm_tup["x_edges"]) - 1, 20)
        self.assertEqual(len(hm_tup["y_edges"]) - 1, 40)

        # 2. isr_plateau with list [20, 40] -> 1-bin explicit edges [20.0, 40.0] on both axes
        fig_p_list = diag_mod.isr_plateau(res, bins=[20, 40], show_profile=False, show_iqr=False)
        hm_list = [ly for ly in fig_p_list.to_dict()["panels"][0]["layers"] if ly["kind"] == "heatmap"][0]
        np.testing.assert_allclose(hm_list["x_edges"], [20.0, 40.0])
        np.testing.assert_allclose(hm_list["y_edges"], [20.0, 40.0])

        # 3. isr_plateau with ndarray [20, 40] -> same as list
        fig_p_arr = diag_mod.isr_plateau(res, bins=np.array([20.0, 40.0]), show_profile=False, show_iqr=False)
        hm_arr = [ly for ly in fig_p_arr.to_dict()["panels"][0]["layers"] if ly["kind"] == "heatmap"][0]
        np.testing.assert_allclose(hm_arr["x_edges"], [20.0, 40.0])
        np.testing.assert_allclose(hm_arr["y_edges"], [20.0, 40.0])

        # 4. candidate_sensitivity obeys the EXACT same rule!
        s_traces = [
            _MockTrace(obs=_MockObs(300.0, 0.8, m_perp=100.0), alt_obs=_MockObs(300.0, 0.85, m_perp=110.0))
            for _ in range(10)
        ]
        fig_cs_tup = diag_mod.candidate_sensitivity(s_traces, bins=(20, 40))
        h0_t = [ly for ly in fig_cs_tup.to_dict()["panels"][0]["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"][0]
        h1_t = [ly for ly in fig_cs_tup.to_dict()["panels"][1]["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"][0]
        self.assertEqual(len(h0_t["edges"]) - 1, 20)
        self.assertEqual(len(h1_t["edges"]) - 1, 40)

        fig_cs_list = diag_mod.candidate_sensitivity(s_traces, bins=[20, 40])
        h0_l = [ly for ly in fig_cs_list.to_dict()["panels"][0]["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"][0]
        h1_l = [ly for ly in fig_cs_list.to_dict()["panels"][1]["layers"] if ly["kind"] == "hist" and ly.get("draw") == "step"][0]
        np.testing.assert_allclose(h0_l["edges"], [20.0, 40.0])
        np.testing.assert_allclose(h1_l["edges"], [20.0, 40.0])

        # 5. Decreasing list [40, 20] fails as invalid edges, whereas tuple (40, 20) succeeds as counts.
        with self.assertRaises(ValueError):
            diag_mod.isr_plateau(res, bins=[40, 20])
        with self.assertRaises(ValueError):
            diag_mod.candidate_sensitivity(s_traces, bins=[40, 20])
        diag_mod.isr_plateau(res, bins=(40, 20), show_profile=False, show_iqr=False)

    def test_correlation_matrix_fast_spearman_traces_with_observables_and_valid_mask(self) -> None:
        """Finding #7: Spearman matches exact rank correlation, traces= honored with observables=, valid aligned."""
        # Non-linear monotonic data + ties + a column with NaN
        x = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        y = np.exp(0.5 * x)  # strictly increasing -> Spearman == +1.0, Pearson < 1.0
        z = np.array([5.0, 3.0, 3.0, 4.0, 2.0, 2.0, 1.0, 6.0, 0.0, -1.0])
        w_nan = np.array([1.0, math.nan, 3.0, 4.0, 2.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        valid = np.array([True, True, True, True, True, True, True, True, True, False])

        # Last event is invalid with extreme outlier; valid masking must exclude it!
        x_bad = x.copy()
        x_bad[-1] = -1e9
        res = {"valid": valid, "pt_isr": x_bad}
        traces = [_MockTrace(m_i=float(10.0 + i * 2.0), margin=0.01 * (i + 1)) for i in range(len(x))]

        captured: list[dict] = []
        orig_table2d = hep_fig.table2d

        def _spy_table2d(spec, **kwargs):
            captured.append(spec)
            return orig_table2d(spec, **kwargs)

        with mock.patch.object(hep_fig, "table2d", side_effect=_spy_table2d):
            fig = diag_mod.correlation_matrix(
                res,
                traces=traces,
                observables={"X": x_bad, "Y": y, "Z": z, "W": w_nan},
                method="spearman",
            )
        self._assert_png_renders(fig)
        self.assertEqual(len(captured), 1)
        spec = captured[0]

        # traces= MUST be honored alongside explicit observables= (4 observables + M_I + log10 margin = 6)
        self.assertEqual(spec["x_labels"], ["X", "Y", "Z", "W", "M_{I}", "log_{10} margin"])
        self.assertEqual(spec.get("dividers_x"), [4])

        # Verify exact Spearman values against independent reference on the 9 valid rows!
        vals = spec["values"]
        cols_valid = [
            x_bad[valid],
            y[valid],
            z[valid],
            w_nan[valid],
            np.asarray([t.m_i for t, ok in zip(traces, valid) if ok]),
            np.asarray([math.log10(t.runner_up_margin) for t, ok in zip(traces, valid) if ok]),
        ]
        for i in range(6):
            self.assertAlmostEqual(vals[i][i], 1.0, places=12)
            for j in range(i + 1, 6):
                ref_rho = _reference_spearman(cols_valid[i], cols_valid[j])
                self.assertAlmostEqual(vals[i][j], ref_rho, places=12, msg=f"Mismatch at ({i}, {j})")
                self.assertAlmostEqual(vals[j][i], ref_rho, places=12)
        # X vs Y must be +1.0 (because the invalid outlier row -1e9 was properly masked out!)
        self.assertAlmostEqual(vals[0][1], 1.0, places=12)

        # Mismatched observable length vs result.valid must raise ValueError (not silently skip masking!)
        with self.assertRaises(ValueError):
            diag_mod.correlation_matrix(res, observables={"A": [1.0, 2.0, 3.0], "B": [2.0, 3.0, 4.0]})

    def test_tree_diagram_keeps_mu_el_cm_unsubscripted_in_annotations(self) -> None:
        """Finding #7: tree_diagram renders Mu/El/CM without subscripting them."""
        topo = {
            "lab_frame": 0,
            "frames": [
                {"id": 0, "name": "LAB", "kind": "Lab", "parent": None, "children": [1], "group": None, "min_mass": 0.0},
                {"id": 1, "name": "CM", "kind": "Decay", "parent": 0, "children": [2, 3, 4], "group": None, "min_mass": 0.0},
                {"id": 2, "name": "Mu", "kind": "Visible", "parent": 1, "children": [], "group": None, "min_mass": 0.0},
                {"id": 3, "name": "El", "kind": "Visible", "parent": 1, "children": [], "group": None, "min_mass": 0.0},
                {"id": 4, "name": "X2a", "kind": "Decay", "parent": 1, "children": [5], "group": None, "min_mass": 0.0},
                {"id": 5, "name": "Va", "kind": "Visible", "parent": 4, "children": [], "group": None, "min_mass": 0.0},
            ],
            "groups": [],
            "jigsaws": [],
        }
        fig = diag_mod.tree_diagram(topo)
        anns = [ly["text"] for ly in fig.to_dict()["panels"][0]["layers"] if ly["kind"] == "annotation"]
        self.assertIn("#bf{Mu}", anns)
        self.assertIn("#bf{El}", anns)
        self.assertIn("#bf{CM}", anns)
        self.assertIn("#bf{X_{2a}}", anns)
        self.assertIn("#bf{V_{a}}", anns)
        self.assertNotIn("#bf{M_{u}}", anns)
        self.assertNotIn("#bf{E_{l}}", anns)
        self._assert_png_renders(fig)

    def test_trace_observables_cached_once_per_event(self) -> None:
        """Finding #7: passing a trace sequence calls trace.observables() at most once per event."""
        traces = [
            _MockTrace(obs=_MockObs(pt_isr=200.0 + 10.0 * i, r_isr=0.75 + 0.01 * i, m_perp=100.0 + 5.0 * i))
            for i in range(12)
        ]

        diag_mod.isr_plateau(traces)
        self.assertEqual(sum(t.obs_call_count for t in traces), 12)

        for t in traces:
            t.obs_call_count = 0
        diag_mod.correlation_matrix(traces)
        self.assertEqual(sum(t.obs_call_count for t in traces), 12)

        for t in traces:
            t.obs_call_count = 0
        diag_mod.overview(traces)
        self.assertEqual(sum(t.obs_call_count for t in traces), 12)


@unittest.skipIf(hep_fig is None, "hep-fig>=1.0 is not installed in this environment")
class TestResolutionAndEfficiency(unittest.TestCase):
    """Numeric value assertions and rendering tests for resolution_profile & combinatoric_efficiency."""

    def _assert_renderable(self, fig) -> None:
        self.assertIsInstance(fig, hep_fig.Figure)
        spec = fig.to_dict()
        self.assertIn("panels", spec)
        png = fig.to_png(dpi=96.0)
        self.assertTrue(png.startswith(PNG_SIG))
        self.assertGreater(len(png), 1000)

    def test_resolution_profile_profiled_relative_and_residual_modes(self) -> None:
        """Profiled resolution_profile computes unbiased per-bin medians, IQR, and 68% bands."""
        # Bin 0 (x in [0, 100]): truth=100, relative errors = [-0.10, -0.05, 0.00, 0.05, 0.10]
        # Bin 1 (x in [100, 200]): truth=200, relative errors = [0.10, 0.15, 0.20, 0.25, 0.30]
        # Plus one truth==0 event (excluded in relative mode) and one out-of-range x event.
        x = np.array([20, 40, 50, 60, 80, 120, 140, 150, 160, 180, 50, 250], dtype=np.float64)
        truth = np.array([100, 100, 100, 100, 100, 200, 200, 200, 200, 200, 0.0, 200], dtype=np.float64)
        reco = np.array([90, 95, 100, 105, 110, 220, 230, 240, 250, 260, 10.0, 240], dtype=np.float64)

        # Pass restrictive y_range=(-0.05, 0.05) to confirm percentiles are NEVER truncated!
        fig = diag_mod.resolution_profile(
            reco,
            truth,
            x=x,
            x_label="p_{T,truth}^{ISR} [GeV]",
            var_label="M_{#perp}",
            mode="relative",
            bins=np.array([0.0, 100.0, 200.0]),
            y_range=(-0.05, 0.05),
            title="Mass Resolution Profile",
        )
        layers = fig.to_dict()["panels"][0]["layers"]
        med = [ly for ly in layers if ly["kind"] == "curve" and "median" in str(ly.get("label", "")).lower()][0]
        iqr = [ly for ly in layers if ly["kind"] == "band" and "IQR" in str(ly.get("label", ""))][0]
        b68 = [ly for ly in layers if ly["kind"] == "band" and "68%" in str(ly.get("label", ""))][0]

        np.testing.assert_allclose(med["x"], [50.0, 150.0])
        np.testing.assert_allclose(med["y"], [0.0, 0.20], atol=1e-12)
        np.testing.assert_allclose(iqr["y_lo"], [-0.05, 0.15], atol=1e-12)
        np.testing.assert_allclose(iqr["y_hi"], [0.05, 0.25], atol=1e-12)
        self.assertLess(b68["y_lo"][0], iqr["y_lo"][0])
        self.assertGreater(b68["y_hi"][0], iqr["y_hi"][0])
        anns = [ly["text"] for ly in layers if ly["kind"] == "annotation"]
        self.assertTrue(any("Dropped truth=0: 1" in t for t in anns), anns)
        self._assert_renderable(fig)

        # Residual mode: reco - truth (truth==0 is allowed here!)
        fig_res = diag_mod.resolution_profile(
            reco[:10],
            truth[:10],
            x=x[:10],
            mode="residual",
            bins=[0.0, 100.0, 200.0],
        )
        med_r = [
            ly for ly in fig_res.to_dict()["panels"][0]["layers"]
            if ly["kind"] == "curve" and "median" in str(ly.get("label", "")).lower()
        ][0]
        np.testing.assert_allclose(med_r["y"], [0.0, 40.0], atol=1e-12)
        self._assert_renderable(fig_res)

    def test_resolution_profile_1d_histogram_and_edge_cases(self) -> None:
        """1D resolution_profile (x=None) uses _fraction_hist and handles edge cases cleanly."""
        truth = np.full(10, 100.0)
        reco = np.array([50.0, 90.0, 95.0, 98.0, 100.0, 100.0, 102.0, 105.0, 110.0, 180.0])
        fig = diag_mod.resolution_profile(
            reco,
            truth,
            x=None,
            mode="relative",
            bins=4,
            x_range=(-0.2, 0.2),
            var_label="R_{ISR}",
        )
        layers = fig.to_dict()["panels"][0]["layers"]
        step = [ly for ly in layers if ly["kind"] == "hist" and ly.get("draw") == "step"][0]
        self.assertAlmostEqual(float(np.sum(step["values"])), 1.0, places=12)
        anns = [ly["text"] for ly in layers if ly["kind"] == "annotation"]
        self.assertTrue(any("Underflow: 1" in t and "Overflow: 1" in t for t in anns), anns)
        self._assert_renderable(fig)

        # Empty and single-bin profiled edge cases
        self._assert_renderable(diag_mod.resolution_profile([], [], x=None))
        self._assert_renderable(diag_mod.resolution_profile([], [], x=[]))
        self._assert_renderable(
            diag_mod.resolution_profile([101.0, 99.0, 100.0], [100.0, 100.0, 100.0], x=[50.0, 50.0, 50.0], bins=[0.0, 100.0])
        )

        # Validation errors
        with self.assertRaises(ValueError):
            diag_mod.resolution_profile([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            diag_mod.resolution_profile([1.0], [1.0], x=[1.0, 2.0])
        with self.assertRaises(ValueError):
            diag_mod.resolution_profile([1.0], [1.0], mode="ratio")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            diag_mod.resolution_profile([1.0], [1.0], bins=0)

    def test_combinatoric_efficiency_clopper_pearson_and_wilson_values(self) -> None:
        """combinatoric_efficiency computes exact Clopper-Pearson and Wilson intervals."""
        # 3 exact bins: [0,1) -> 0/10, [1,2) -> 5/10, [2,3] -> 10/10
        x = np.concatenate([np.full(10, 0.5), np.full(10, 1.5), np.full(10, 2.5)])
        correct = np.concatenate([
            np.zeros(10, dtype=bool),
            np.array([True] * 5 + [False] * 5),
            np.ones(10, dtype=bool),
        ])
        edges = np.array([0.0, 1.0, 2.0, 3.0])
        conf = 0.95
        alpha = 1.0 - conf

        # 1. Clopper-Pearson exact checks
        fig_cp = diag_mod.combinatoric_efficiency(
            correct,
            x,
            bins=edges,
            x_label="N_{jet}",
            interval="clopper-pearson",
            confidence=conf,
            reference_efficiency=0.5,
            reference_label="Random guess",
            title="Combinatoric Efficiency (Clopper-Pearson)",
        )
        layers_cp = fig_cp.to_dict()["panels"][0]["layers"]
        data_cp = [ly for ly in layers_cp if ly["kind"] == "data"][0]
        band_cp = [ly for ly in layers_cp if ly["kind"] == "band"][0]

        np.testing.assert_allclose(data_cp["x"], [0.5, 1.5, 2.5])
        np.testing.assert_allclose(data_cp["values"], [0.0, 0.5, 1.0])
        # Exact analytical Clopper-Pearson edge cases:
        # k=0, n=10 -> lo=0, hi = 1 - (alpha/2)^(1/10)
        # k=10, n=10 -> lo = (alpha/2)^(1/10), hi=1
        expected_edge = (0.5 * alpha) ** (1.0 / 10.0)
        self.assertAlmostEqual(band_cp["y_lo"][0], 0.0, places=12)
        self.assertAlmostEqual(band_cp["y_hi"][0], 1.0 - expected_edge, places=12)
        self.assertAlmostEqual(band_cp["y_lo"][2], expected_edge, places=12)
        self.assertAlmostEqual(band_cp["y_hi"][2], 1.0, places=12)
        # k=5, n=10 is strictly symmetric around 0.5: lo + hi == 1.0
        self.assertAlmostEqual(band_cp["y_lo"][1] + band_cp["y_hi"][1], 1.0, places=12)
        # Error bars match efficiency - y_lo and y_hi - efficiency
        np.testing.assert_allclose(
            data_cp["errors_lo"],
            np.asarray(data_cp["values"]) - np.asarray(band_cp["y_lo"]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            data_cp["errors_hi"],
            np.asarray(band_cp["y_hi"]) - np.asarray(data_cp["values"]),
            atol=1e-12,
        )
        self._assert_renderable(fig_cp)

        # 2. Wilson exact closed-form check at 1-sigma (z == 1.0)
        conf_1s = 0.6826894921370859
        fig_w = diag_mod.combinatoric_efficiency(
            correct.astype(int),
            x,
            bins=edges,
            interval="wilson",
            confidence=conf_1s,
        )
        band_w = [ly for ly in fig_w.to_dict()["panels"][0]["layers"] if ly["kind"] == "band"][0]
        # With z=1.0, n=10:
        # k=0: p_lo=0, p_hi = (1/10)/(1 + 1/10) = 1/11
        # k=5: p=0.5, center=0.5, half = sqrt(0.025 + 0.0025)/1.1 = sqrt(0.0275)/1.1
        # k=10: p_lo = 1/(1 + 1/10) = 10/11, p_hi = 1.0
        self.assertAlmostEqual(band_w["y_lo"][0], 0.0, places=10)
        self.assertAlmostEqual(band_w["y_hi"][0], 1.0 / 11.0, places=10)
        half_mid = math.sqrt(0.0275) / 1.1
        self.assertAlmostEqual(band_w["y_lo"][1], 0.5 - half_mid, places=10)
        self.assertAlmostEqual(band_w["y_hi"][1], 0.5 + half_mid, places=10)
        self.assertAlmostEqual(band_w["y_lo"][2], 10.0 / 11.0, places=10)
        self.assertAlmostEqual(band_w["y_hi"][2], 1.0, places=10)
        self._assert_renderable(fig_w)

        # 3. Empty data & validation errors
        self._assert_renderable(diag_mod.combinatoric_efficiency([], []))
        with self.assertRaises(ValueError):
            diag_mod.combinatoric_efficiency([True, False], [1.0])
        with self.assertRaises(ValueError):
            diag_mod.combinatoric_efficiency([0, 2], [1.0, 2.0])
        with self.assertRaises(ValueError):
            diag_mod.combinatoric_efficiency([True], [1.0], interval="wald")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            diag_mod.combinatoric_efficiency([True], [1.0], confidence=1.0)
        with self.assertRaises(ValueError):
            diag_mod.combinatoric_efficiency([True], [1.0], bins=0)


if __name__ == "__main__":
    unittest.main()
