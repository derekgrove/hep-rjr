"""Adversarial tests for :mod:`hep_rjr.diagnostics`: degenerate, hostile and randomised input.

Everything that does not draw runs with NumPy alone.  The remaining tests are skipped without
``hep-fig``, Awkward, PyArrow or the native extension.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest
import warnings

import numpy as np

try:
    import hep_rjr  # type: ignore[import-not-found]
    from hep_rjr import diagnostics as diag
except ImportError:
    hep_rjr = None
    _PATH = Path(__file__).resolve().parents[1] / "python" / "hep_rjr" / "diagnostics.py"
    _spec = importlib.util.spec_from_file_location("hep_rjr_diagnostics_adversarial", _PATH)
    assert _spec is not None and _spec.loader is not None
    diag = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = diag
    _spec.loader.exec_module(diag)

try:
    import hep_fig  # type: ignore[import-not-found]
except ImportError:
    hep_fig = None

try:
    import awkward as ak  # type: ignore[import-not-found]
except ImportError:
    ak = None

try:
    import pyarrow as pa  # type: ignore[import-not-found]
except ImportError:
    pa = None

NAN, INF = math.nan, math.inf


@dataclass
class _Vector:
    mag: float


@dataclass
class _Observables:
    pt_isr: float = 300.0
    r_isr: float = 0.8
    m_perp: float = 50.0
    gamma_t: float = 0.6
    n_jet_isr: int = 1
    n_jet_s: int = 1


@dataclass
class _Trace:
    """Stand-in for ``EventTrace`` with freely chosen values."""

    runner_up_margin: float | None = 0.1
    m_i: float = 50.0
    n_recorded_candidates: int = 2
    beta: float = 0.6
    gamma: float = 1.25
    winner: _Observables | None = None
    runner_up: _Observables | None = None

    def observables(self) -> _Observables:
        return self.winner or _Observables()

    def select_candidate(self, rank: int) -> _Trace:
        if self.runner_up is None:
            raise ValueError(f"candidate {rank} leaves S empty")
        return _Trace(winner=self.runner_up)

    def edge_boost(self, frame: str) -> tuple[_Vector, float]:
        if frame == "MISSING":
            raise ValueError(f"unknown frame {frame!r}")
        return _Vector(self.beta), self.gamma


def _layers(figure, kind, panel=0, label=None):
    """All layers of one *kind* in a panel, optionally only those whose label contains *label*."""
    layers = figure.to_dict()["panels"][panel]["layers"]
    return [
        layer for layer in layers if layer["kind"] == kind and (label is None or label in layer.get("label", ""))
    ]


def _texts(figure, panel=0):
    return "\n".join(layer["text"] for layer in _layers(figure, "annotation", panel))


def _numbers(value):
    """Yield all numbers of a nested figure specification."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, float):
        yield value


class _FigureTestCase(unittest.TestCase):
    def assert_draws(self, build, *args, **kwargs):
        """Build and render a figure; no warning may leak and no NaN or infinity may reach the specification."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            figure = build(*args, **kwargs)
            svg = figure.to_svg()
        self.assertIn("<svg", svg)
        if build is not diag.correlation_matrix:
            self.assertTrue(all(math.isfinite(number) for number in _numbers(figure.to_dict())))
        return figure

    def assert_same_figure(self, first, second):
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.to_svg(), second.to_svg())


@unittest.skipIf(hep_fig is None, "hep-fig is not installed")
class RegressionTests(_FigureTestCase):
    """Defects found while reviewing the module."""

    def test_automatic_range_that_overflows_is_an_error(self) -> None:
        """Values near the largest float used to return a figure with an infinite axis that could not be rendered."""
        with self.assertRaisesRegex(ValueError, "finite"):
            diag.jigsaw_comparison({"a": [-1.7e308, 1.7e308]})
        self.assert_draws(diag.jigsaw_comparison, {"a": [-1.7e308, 1.7e308]}, x_range=(-1.0, 1.0))

    def test_margin_axis_far_above_the_data(self) -> None:
        """10 ** (lower edge) used to overflow with ``OverflowError: Result too large``."""
        traces = [_Trace(margin) for margin in (0.0, 1e-3, 0.5, 1e300, None, NAN)]
        for lo in (310.0, 1e5, 1e17):
            figure = self.assert_draws(diag.combinatoric_margin, traces, x_range=(lo, 2.0 * lo))
            self.assertIn("Underflow: 4", _texts(figure))

    def test_exact_ties_are_underflow_on_any_axis(self) -> None:
        traces = [_Trace(margin) for margin in (0.0, 0.0, 0.1)]
        for lo in (-1e5, -400.0, -4.0):
            figure = self.assert_draws(diag.combinatoric_margin, traces, x_range=(lo, 2.0))
            self.assertIn("Underflow: 2", _texts(figure))
            self.assertAlmostEqual(sum(_layers(figure, "hist")[0]["values"]), 1.0)

    def test_angular_edges_without_entries_do_not_warn(self) -> None:
        """Normalising an empty histogram used to leak ``RuntimeWarning: invalid value encountered in divide``."""
        result = {"pt_isr": [200.0, 300.0], "r_isr": [0.7, 0.8], "cos_cm": [0.1, 0.2], "cos_s": [0.3, -0.4]}
        figure = self.assert_draws(diag.overview, result, bins={"angular": [0.5, 0.75, 1.0]})
        self.assertIn("No valid angular samples", _texts(figure, 2))

    def test_unknown_overview_bins_keys_of_mixed_types(self) -> None:
        """Sorting the unknown keys for the message used to raise ``TypeError``."""
        with self.assertRaisesRegex(ValueError, "Unknown overview bins keys"):
            diag.overview({"pt_isr": [200.0], "r_isr": [0.7]}, bins={1: 2, "zz": 3})

    def test_missing_valid_flags_are_invalid(self) -> None:
        """Masked and NaN flags used to count as valid, and Awkward ones raised an obscure ``ValueError``."""
        flags = [True, None, False, True, None, True]
        is_missing = np.array([flag is None for flag in flags])
        filled = np.array([flag is not False for flag in flags])
        columns = {"pt_isr": np.linspace(100.0, 600.0, 6), "r_isr": np.array([0.7, 0.1, 5.0, 0.8, 9.0, 0.9])}
        variants = {
            "object": np.array(flags, dtype=object),
            "masked": np.ma.array(filled, mask=is_missing),
            "masked float": np.ma.array(filled.astype(np.float64), mask=is_missing),
            "nan": np.where(is_missing, np.nan, filled),
        }
        if ak is not None:
            variants["awkward"] = ak.Array(flags)
        if pa is not None:
            variants["arrow bool"] = pa.array(flags)
            variants["arrow int"] = pa.array([None if flag is None else int(flag) for flag in flags])
        expected = filled & ~is_missing
        for builder in (diag.isr_plateau, diag.overview, diag.correlation_matrix):
            reference = self.assert_draws(builder, {**columns, "valid": expected}).to_svg()
            for name, valid in variants.items():
                with self.subTest(builder=builder.__name__, valid=name):
                    self.assertEqual(self.assert_draws(builder, {**columns, "valid": valid}).to_svg(), reference)

    def test_valid_flags_of_per_event_results(self) -> None:
        """``valid`` was ignored in a list of events, and explicit observables raised ``AttributeError``."""
        rng = np.random.default_rng(4)
        columns = {"pt_isr": rng.uniform(100, 600, 30), "r_isr": rng.normal(0.8, 0.1, 30), "valid": rng.random(30) < 0.6}
        rows = [{name: column[i].item() for name, column in columns.items()} for i in range(30)]
        objects = [types.SimpleNamespace(**row) for row in rows]
        observables = {"a": columns["pt_isr"], "b": columns["r_isr"] ** 2}
        for events in (rows, objects, tuple(objects)):
            for builder in (diag.isr_plateau, diag.overview, diag.correlation_matrix):
                self.assertEqual(self.assert_draws(builder, events).to_svg(), builder(columns).to_svg())
            self.assertEqual(
                diag.correlation_matrix(events, observables=observables).to_svg(),
                diag.correlation_matrix(columns, observables=observables).to_svg(),
            )

    def test_tree_boxes_stay_apart_and_inside_the_panel(self) -> None:
        """Boxes of more than 20 leaves overlapped, and a lone box far below many leaves was cut off."""
        wide = {0: list(range(1, 41)), **{i: [] for i in range(1, 41)}}
        lopsided = {0: list(range(1, 18)), 1: [18], 18: [19], 19: [], **{i: [] for i in range(2, 18)}}
        for children in (wide, lopsided):
            frames = [{"id": i, "name": f"F{i}", "kind": "Decay", "children": below} for i, below in children.items()]
            figure = self.assert_draws(diag.tree_diagram, {"lab_frame": 0, "frames": frames})
            rows: dict[float, list[tuple[float, float]]] = {}
            for layer in _layers(figure, "band"):
                xs, ys = zip(*layer["polygons"][0])
                rows.setdefault(round(sum(ys), 6), []).append((min(xs), max(xs)))
            for boxes in rows.values():
                boxes.sort()
                self.assertTrue(all(left[1] < right[0] for left, right in zip(boxes, boxes[1:])))
                self.assertTrue(boxes[0][0] > 0.0 and boxes[-1][1] < 1.0)


if __name__ == "__main__":
    unittest.main()
