"""Unit tests for :mod:`hep_rjr.diagnostics` (``hep-fig`` v1.0+ integration).

Runs cleanly under both NumPy-only environments (verifying lazy import and helpful
``ImportError``) and full environments with ``hep-fig>=1.0`` (exercising all 7
diagnostic builders, serialization, PNG/PDF rendering, alternative modes, and edge cases).
"""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import hep_rjr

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

    traces = [
        hep_rjr.trace_jets_leps_isr(ev_j, ev_l, ev_m)
        for ev_j, ev_l, ev_m in event_tuples
        if len(ev_j) > 0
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


class TestDiagnosticsLazyImport(unittest.TestCase):
    def test_import_diagnostics_without_hep_fig(self) -> None:
        """Importing ``hep_rjr.diagnostics`` must succeed even when ``hep_fig`` is absent."""
        from hep_rjr import diagnostics

        self.assertIs(hep_rjr.diagnostics, diagnostics)
        self.assertEqual(
            set(diagnostics.__all__),
            {
                "isr_plateau",
                "combinatoric_margin",
                "jigsaw_comparison",
                "correlation_matrix",
                "boost_ladder",
                "candidate_sensitivity",
                "overview",
                "tree_diagram",
            },
        )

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

        one_jet = hep_rjr.trace_jets_leps_isr([(220.0, 0.3, 0.5, 12.0)], [], (180.0, -2.6))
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


if __name__ == "__main__":
    unittest.main()
