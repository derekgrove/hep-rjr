"""Adversarial tests for :mod:`hep_rjr.diagnostics`: degenerate, hostile and randomised input.

Everything that does not draw runs with NumPy alone.  The remaining tests are skipped without
``hep-fig``, Awkward, PyArrow or the native extension.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
import random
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
        pt, r = rng.uniform(100, 600, 30), rng.normal(0.8, 0.1, 30)
        columns = {"pt_isr": pt, "r_isr": r, "valid": rng.random(30) < 0.6}
        rows = [{name: column[i].item() for name, column in columns.items()} for i in range(30)]
        objects = [types.SimpleNamespace(**row) for row in rows]
        observables = {"a": pt, "b": r**2}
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


def _random_tlatex(rng: random.Random, depth: int = 0) -> str:
    """Balanced TLatex with commands, scripts, nested groups and plain text."""
    words = ["M", "jet", "X2a", " ", "#Delta", "#perp", "#minus", "12.5", "(", ")", "Long_name", "#it", "é", "..."]
    text = ""
    for _ in range(rng.randint(1, 6)):
        if depth < 4 and rng.random() < 0.45:
            opener = rng.choice(["_{", "^{", "#bf{", "#it{", "{"])
            text += opener + _random_tlatex(rng, depth + 1) + "}"
        else:
            text += rng.choice(words)
    return text


def _is_balanced(text: str) -> bool:
    depth = 0
    for char in text:
        depth += (char == "{") - (char == "}")
        if depth < 0:
            return False
    return depth == 0


class LabelTests(unittest.TestCase):
    def assert_clean(self, shortened: str, original: str) -> None:
        self.assertTrue(_is_balanced(shortened), (original, shortened))
        # Nothing may dangle in front of the ellipsis: no "#", "_", "^" and no command cut in the middle.
        body = shortened.rstrip("}")
        self.assertTrue(body.endswith("..."), (original, shortened))
        stem = body.removesuffix("...")
        self.assertTrue(original.startswith(stem), (original, shortened))
        self.assertNotRegex(stem, r"[#_^]$")
        rest = original[len(stem) :]
        if stem and stem[-1].isalpha() and rest[:1].isalpha():
            self.assertNotRegex(stem, r"#[A-Za-z]+$", (original, shortened))

    def test_truncation_keeps_tlatex_intact(self) -> None:
        rng = random.Random(1)
        n_truncated = 0
        for _ in range(20000):
            text = _random_tlatex(rng)
            limit = rng.randint(5, 44)
            shortened = diag._truncate_label(text, limit)
            if len(text) <= limit:
                self.assertEqual(shortened, text)
            else:
                n_truncated += 1
                self.assert_clean(shortened, text)
        self.assertGreater(n_truncated, 5000)

    def test_frame_and_edge_labels_keep_tlatex_intact(self) -> None:
        rng = random.Random(2)
        for _ in range(5000):
            parent, child = _random_tlatex(rng), _random_tlatex(rng)
            limit = rng.randint(1, 39)
            self.assertTrue(_is_balanced(diag._format_frame_tlatex(parent, max_chars=limit)))
            label = diag._truncate_edge_label(f"{parent} #rightarrow {child}", limit)
            self.assertTrue(_is_balanced(label), label)
            self.assertEqual(label.count(" #rightarrow "), 1)

    def test_truncation_of_hopeless_labels(self) -> None:
        for text in ("{" * 50 + "}" * 50, "#" * 50, "_" * 50, " " * 50, "}" * 5 + "{" * 60, "#bf{" * 12 + "x" * 9):
            for limit in range(4, 40):
                self.assertIn("...", diag._truncate_label(text, limit))
        self.assertEqual(diag._truncate_label("#bf{VeryLongRuleName}", 14), "#bf{VeryLo...}")


def _binomial_tail(k: int, n: int, p: float) -> float:
    """``P(X >= k)`` for ``X ~ Binomial(n, p)`` by direct summation."""
    return math.fsum(math.comb(n, i) * p**i * (1.0 - p) ** (n - i) for i in range(k, n + 1))


class BinomialIntervalTests(unittest.TestCase):
    METHODS = ("clopper-pearson", "wilson")

    def test_bounds_order_and_exchange_symmetry(self) -> None:
        for method in self.METHODS:
            for confidence in (1e-9, 0.5, 0.6826894921370859, 0.95, 0.999999):
                for n in (1, 2, 3, 10, 47):
                    previous = (0.0, 0.0)
                    for k in range(n + 1):
                        lo, hi = diag._binomial_interval(k, n, confidence=confidence, method=method)
                        with self.subTest(method=method, confidence=confidence, k=k, n=n):
                            self.assertTrue(0.0 <= lo <= k / n + 1e-15 and k / n - 1e-15 <= hi <= 1.0, (lo, hi))
                            self.assertTrue(lo >= previous[0] and hi >= previous[1])
                            # Exchanging pass and fail mirrors the interval.
                            mirrored = diag._binomial_interval(n - k, n, confidence=confidence, method=method)
                            self.assertAlmostEqual(lo, 1.0 - mirrored[1], delta=1e-10)
                            self.assertAlmostEqual(hi, 1.0 - mirrored[0], delta=1e-10)
                        previous = (lo, hi)

    def test_clopper_pearson_inverts_the_binomial_tails(self) -> None:
        for confidence in (0.5, 0.6826894921370859, 0.95, 0.999):
            tail = 0.5 * (1.0 - confidence)
            for n in (1, 2, 5, 20, 60):
                for k in range(n + 1):
                    lo, hi = diag._binomial_interval(k, n, confidence=confidence)
                    if k > 0:
                        self.assertAlmostEqual(_binomial_tail(k, n, lo) / tail, 1.0, delta=1e-9)
                    if k < n:
                        self.assertAlmostEqual((1.0 - _binomial_tail(k + 1, n, hi)) / tail, 1.0, delta=1e-9)
            self.assertEqual(diag._binomial_interval(0, 20, confidence=confidence)[0], 0.0)
            self.assertEqual(diag._binomial_interval(20, 20, confidence=confidence)[1], 1.0)

    def test_clopper_pearson_never_undercovers(self) -> None:
        for confidence in (0.6826894921370859, 0.95):
            for n in (1, 4, 17):
                intervals = [diag._binomial_interval(k, n, confidence=confidence) for k in range(n + 1)]
                for p in np.linspace(0.0, 1.0, 201):
                    coverage = sum(
                        math.comb(n, k) * p**k * (1.0 - p) ** (n - k)
                        for k, (lo, hi) in enumerate(intervals)
                        if lo <= p <= hi
                    )
                    self.assertGreaterEqual(coverage, confidence - 1e-12)

    def test_wilson_solves_the_score_equation(self) -> None:
        for confidence, z in ((0.6826894921370859, 1.0), (0.9544997361036416, 2.0), (0.9973002039367398, 3.0)):
            for n in (1, 6, 1000):
                for k in {0, 1, n // 2, n}:
                    for bound in diag._binomial_interval(k, n, confidence=confidence, method="wilson"):
                        if 1e-9 < bound < 1.0 - 1e-9:
                            score = (k / n - bound) ** 2 * n / (bound * (1.0 - bound))
                            self.assertAlmostEqual(score, z * z, delta=1e-9 * z * z)

    def test_empty_huge_and_nested_intervals(self) -> None:
        for method in self.METHODS:
            for confidence in (1e-300, 1.0 - 1e-15, math.nextafter(1.0, 0.0)):
                for k in range(8):
                    lo, hi = diag._binomial_interval(k, 7, confidence=confidence, method=method)
                    self.assertTrue(0.0 <= lo <= k / 7 + 1e-12 and k / 7 - 1e-12 <= hi <= 1.0)
            self.assertEqual(diag._binomial_interval(0, 0, method=method), (0.0, 1.0))
            lo, hi = diag._binomial_interval(400_000, 1_000_000, method=method)
            sigma = math.sqrt(0.4 * 0.6 / 1e6)
            self.assertAlmostEqual((hi - lo) / (2.0 * sigma), 1.0, delta=2e-3)
            outer = (0.0, 1.0)
            for confidence in (0.999999, 0.99, 0.9, 0.5, 0.1):
                inner = diag._binomial_interval(7, 19, confidence=confidence, method=method)
                self.assertTrue(outer[0] < inner[0] < inner[1] < outer[1])
                outer = inner
        with self.assertRaises(ValueError):
            diag._binomial_interval(5, 10, method="unknown")


class BinSpecTests(unittest.TestCase):
    def test_hostile_bins_and_ranges_are_rejected(self) -> None:
        bad_counts = [0, -3, True, 2.5, "12", b"12", None, np.array(3), np.float64(4.0), {"a": 1}]
        bad_edges = [[], [1.0], [1.0, 1.0], [0.0, 2.0, 1.0], [3.0, 2.0, 1.0], [0.0, NAN], [0.0, INF], ["a", "b"]]
        for bins in [*bad_counts, *bad_edges, np.zeros((2, 2))]:
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                diag._resolve_1d_edges(bins, None)
        for axis_range in [(1.0, 0.0), (1.0, 1.0), (NAN, 1.0), (0.0, INF), (1.0,), (1.0, 2.0, 3.0)]:
            with self.subTest(axis_range=axis_range), self.assertRaises(ValueError):
                diag._resolve_1d_edges(5, axis_range)
        for bins, axis_range in ((4, (0.0, 1.0)), (4, (-2.0, 1.0)), ([0.0, 1.0], None), ([-1.0, 1.0], (0.5, 1.0))):
            with self.subTest(bins=bins, axis_range=axis_range), self.assertRaises(ValueError):
                diag._resolve_1d_edges(bins, axis_range, log=True)

    def test_edges_and_visible_range_are_independent(self) -> None:
        edges, axis_range = diag._resolve_1d_edges((1, 2, 5), None)
        self.assertEqual((edges.tolist(), axis_range), ([1.0, 2.0, 5.0], (1.0, 5.0)))
        edges, axis_range = diag._resolve_1d_edges(range(3), [0.5, 9.0])
        self.assertEqual((edges.tolist(), axis_range), ([0.0, 1.0, 2.0], (0.5, 9.0)))
        edges, axis_range = diag._resolve_1d_edges(np.int32(3), (1.0, 1000.0), log=True)
        np.testing.assert_allclose(edges, [1.0, 10.0, 100.0, 1000.0])

    def test_automatic_ranges_contain_the_bulk_and_are_never_empty(self) -> None:
        rng = np.random.default_rng(5)
        for _ in range(500):
            n = int(rng.choice([1, 2, 8, 9, 300]))
            scale = 10.0 ** rng.uniform(-200, 200)
            values = np.full(n, scale) if rng.random() < 0.3 else rng.normal(size=n) * scale
            lo, hi = diag._auto_range(values, pad_frac=0.05)
            self.assertTrue(lo < hi and math.isfinite(lo) and math.isfinite(hi))
            self.assertTrue(lo <= np.median(values) <= hi)
            lo, hi = diag._auto_range(values, pad_frac=0.05, clamp_min=0.0)
            self.assertTrue(0.0 <= lo < hi)
        self.assertEqual(diag._auto_range(np.empty(0), pad_frac=0.1, fallback=(2.0, 3.0)), (2.0, 3.0))


class BinnedStatisticsTests(unittest.TestCase):
    def _sample(self, rng, n):
        """Values on a coarse grid, so that many of them sit exactly on bin edges."""
        return rng.integers(-4, 25, n) / 4.0

    def test_bins_partition_the_axis_like_numpy(self) -> None:
        rng = np.random.default_rng(6)
        for _ in range(300):
            x = self._sample(rng, int(rng.choice([0, 1, 7, 200])))
            edges = np.unique(rng.integers(0, 21, int(rng.integers(2, 9))) / 4.0)
            if len(edges) < 2:
                continue
            masks = [in_bin for _, _, in_bin in diag._iter_bins(x, edges)]
            self.assertEqual([int(np.sum(mask)) for mask in masks], np.histogram(x, edges)[0].tolist())
            in_range = (x >= edges[0]) & (x <= edges[-1])
            np.testing.assert_array_equal(np.sum(masks, axis=0), in_range.astype(int))
            self.assertEqual(sum(diag._count_outside(x, edges)), len(x) - int(np.sum(in_range)))

    def test_fractions_refer_to_all_finite_values(self) -> None:
        rng = np.random.default_rng(7)
        edges = np.array([0.0, 0.25, 1.0, 3.5])
        for n in (0, 1, 5, 400):
            values = np.concatenate([self._sample(rng, n), [NAN, INF, -INF]])
            finite = values[:n]
            folded, n_under, n_over = diag._fraction_hist(values, edges)
            inside, *_ = diag._fraction_hist(values, edges, clip=False)
            self.assertEqual((n_under, n_over), (int(np.sum(finite < 0.0)), int(np.sum(finite > 3.5))))
            self.assertAlmostEqual(float(np.sum(folded)), 1.0 if n else 0.0)
            np.testing.assert_allclose(inside * max(n, 1), np.histogram(finite, edges)[0])

    def test_percentile_profile_matches_direct_computation(self) -> None:
        rng = np.random.default_rng(8)
        for min_count in (1, 3, 10):
            x, y = self._sample(rng, 150), rng.standard_cauchy(150)
            edges = np.array([0.0, 0.5, 0.75, 3.0, 5.0, 100.0])
            centers, rows = diag._binned_percentiles(x, y, edges, [16.0, 50.0, 90.0], min_count)
            expected = []
            for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
                values = y[(x >= lo) & ((x < hi) | ((i == 4) & (x == hi)))]
                if len(values) >= min_count:
                    expected.append((0.5 * (lo + hi), *(np.percentile(values, q) for q in (16.0, 50.0, 90.0))))
            np.testing.assert_allclose(np.column_stack([centers, *rows]), expected)
        centers, rows = diag._binned_percentiles(np.empty(0), np.empty(0), np.array([0.0, 1.0]), [25.0, 75.0], 1)
        self.assertEqual((centers, rows), ([], [[], []]))


class CorrelationTests(unittest.TestCase):
    def test_matches_numpy_and_the_rank_definition(self) -> None:
        rng = np.random.default_rng(9)
        self.assertEqual(len(diag._rankdata_avg(np.empty(0, dtype=np.float64))), 0)
        for n in (2, 3, 40):
            columns = [rng.normal(size=n), rng.integers(0, 4, n).astype(float), rng.normal(size=n) * 1e-150]
            columns.append(columns[0] * 1e120 + 1e119)
            ranks = [np.array([np.sum(c < v) + 0.5 * (np.sum(c == v) + 1) for v in c]) for c in columns]
            for column, rank in zip(columns, ranks):
                np.testing.assert_array_equal(diag._rankdata_avg(column), rank)
            for method, reference in (("pearson", columns), ("spearman", ranks)):
                matrix = diag._compute_correlation_matrix(columns, method)
                for i, j in np.ndindex(4, 4):
                    if np.ptp(reference[i]) > 0.0 and np.ptp(reference[j]) > 0.0:
                        a, b = reference[i] / np.ptp(reference[i]), reference[j] / np.ptp(reference[j])
                        self.assertAlmostEqual(matrix[i][j], np.corrcoef(a, b)[0, 1], delta=1e-12)

    def test_incomplete_and_constant_columns(self) -> None:
        rng = np.random.default_rng(10)
        x, y = rng.normal(size=50), rng.normal(size=50)
        holes = np.where(np.arange(50) % 3 == 0, NAN, y)
        only_one = np.where(np.arange(50) == 7, 1.0, INF)
        columns = [x, holes, np.full(50, 3.0), np.full(50, NAN), only_one]
        for method in ("pearson", "spearman"):
            matrix = diag._compute_correlation_matrix(columns, method)
            self.assertEqual([matrix[i][i] for i in range(5)], [1.0, 1.0, 1.0, None, 1.0])
            self.assertEqual([matrix[0][j] for j in (2, 3, 4)], [None, None, None])
            keep = np.isfinite(holes)
            self.assertAlmostEqual(
                matrix[0][1], diag._compute_correlation_matrix([x[keep], y[keep]], method)[0][1], delta=1e-12
            )
            self.assertEqual(matrix, [list(row) for row in zip(*matrix)])


class ColumnTests(unittest.TestCase):
    FLAGS = [True, False, None, True, False]

    def _flag_variants(self):
        filled = np.array([bool(flag) for flag in self.FLAGS])
        missing = np.array([flag is None for flag in self.FLAGS])
        yield "list", self.FLAGS
        yield "object", np.array(self.FLAGS, dtype=object)
        yield "nan", np.where(missing, NAN, filled)
        yield "column vector", np.where(missing, NAN, filled).reshape(-1, 1)
        for dtype in (np.bool_, np.int8, np.uint64, np.float32, np.float64):
            yield f"masked {dtype.__name__}", np.ma.array(filled.astype(dtype), mask=missing)
        yield "masked garbage", np.ma.array(np.where(missing, 77.0, filled), mask=missing)
        integers = [None if flag is None else int(flag) for flag in self.FLAGS]
        if ak is not None:
            yield "awkward bool", ak.Array(self.FLAGS)
            yield "awkward int", ak.Array(integers)
        if pa is not None:
            yield "arrow bool", pa.array(self.FLAGS)
            yield "arrow int", pa.array(integers, type=pa.int8())
            yield "arrow chunks", pa.chunked_array([self.FLAGS[:2], self.FLAGS[2:]])

    def test_flags_of_odd_types(self) -> None:
        for name, column in self._flag_variants():
            for binary in (False, True):
                with self.subTest(column=name, binary=binary):
                    flags, present = diag._to_1d_flags(column, binary=binary)
                    self.assertEqual(present.tolist(), [True, True, False, True, True])
                    self.assertEqual((flags & present).tolist(), [True, False, False, True, False])

    def test_non_binary_masks_are_rejected(self) -> None:
        bad = [[0, 2], [0.5, 1.0], [-1, 0], np.ma.array([0, 3], mask=[False, False]), np.array([1, 255], np.uint8)]
        if ak is not None:
            bad += [ak.Array([0, 3]), ak.Array([0, 3, None])]
        if pa is not None:
            bad += [pa.array([0, 3]), pa.array([None, 3])]
        for column in bad:
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "binary"):
                diag._to_1d_flags(column, binary=True)
        flags, _ = diag._to_1d_flags([0, 2, -1])
        self.assertEqual(flags.tolist(), [False, True, True])

    def test_missing_numbers_become_nan(self) -> None:
        values = [1.5, None, -2.0]
        columns = [values, np.array(values, dtype=object), np.ma.array([1.5, 9.0, -2.0], mask=[0, 1, 0])]
        if ak is not None:
            columns.append(ak.Array(values))
        if pa is not None:
            columns += [pa.array(values), pa.chunked_array([[1.5], [None, -2.0]])]
        for column in columns:
            np.testing.assert_array_equal(diag._to_1d_float(column), [1.5, NAN, -2.0])
        self.assertEqual(diag._to_1d_float(np.ma.array([1, 2], mask=[0, 1], dtype=np.int8)).dtype, np.float64)


@unittest.skipIf(hep_fig is None, "hep-fig is not installed")
class DegenerateInputTests(_FigureTestCase):
    FIELDS = ("pt_isr", "r_isr", "m_perp", "gamma_t", "cos_cm", "cos_s", "dphi_cm_i", "m_x2a", "m_x2b")

    def _hostile_columns(self):
        rng = np.random.default_rng(11)
        yield "empty", np.empty(0)
        yield "one event", np.array([0.5])
        yield "two events", np.array([0.5, 0.75])
        yield "nan", np.full(20, NAN)
        yield "inf", np.full(20, INF)
        yield "one finite", np.array([NAN, INF, 0.5, -INF])
        for constant in (0.0, -0.0, 1.0, -3.0, 1e150, 1e-300):
            yield f"constant {constant}", np.full(20, constant)
        yield "wide", rng.normal(size=60) * 10.0 ** rng.uniform(-30, 30, 60)
        yield "outlier", np.append(rng.random(40), 1e100)

    def test_result_builders(self) -> None:
        for name, values in self._hostile_columns():
            result = {field: values for field in self.FIELDS}
            for valid in (np.ones(len(values), bool), np.zeros(len(values), bool)):
                with self.subTest(values=name, valid=bool(np.any(valid))):
                    for builder in (diag.isr_plateau, diag.overview, diag.correlation_matrix):
                        self.assert_draws(builder, {**result, "valid": valid})
                    self.assert_draws(diag.correlation_matrix, {**result, "valid": valid}, method="spearman")

    def test_plain_array_builders(self) -> None:
        for name, values in self._hostile_columns():
            with self.subTest(values=name):
                self.assert_draws(diag.jigsaw_comparison, {"a": values, "b": values[::-1], "c": []})
                self.assert_draws(diag.jigsaw_comparison, {"a": []}, reference_lines={"r": 5.0, "none": NAN})
                self.assert_draws(diag.combinatoric_efficiency, np.zeros(len(values)), values)
                for mode in ("relative", "residual"):
                    self.assert_draws(diag.resolution_profile, values, values, mode=mode)
                    self.assert_draws(diag.resolution_profile, values, np.ones(len(values)), x=values, mode=mode)
                    self.assert_draws(diag.resolution_profile, values, np.zeros(len(values)), x=values, mode=mode)

    def test_trace_builders(self) -> None:
        observables = [
            _Observables(r_isr=NAN),
            _Observables(m_perp=0.0),
            _Observables(m_perp=-1.0),
            _Observables(1e9, 5.0),
        ]
        traces = [
            _Trace(margin, m_i, rank, beta, gamma, winner, runner_up)
            for margin, m_i, rank, beta, gamma, winner, runner_up in zip(
                (None, NAN, INF, 0.0, 1e-320, 1e300),
                (NAN, INF, 0.0, -1.0, 5.0, 6.0),
                (0, 1, 2, 3, 4, 5),
                (0.0, 1.0, 1.2, NAN, 0.5, 0.999999999),
                (1.0, INF, NAN, NAN, 1.1547, 22360.68),
                (observables * 2)[:6],
                [None, *observables, None],
            )
        ]
        for sample in ([], *([trace] for trace in traces), traces):
            self.assert_draws(diag.combinatoric_margin, sample)
            self.assert_draws(diag.combinatoric_margin, groups={"a": sample, "b": []})
            for quantity in ("gamma", "beta"):
                for log_x in (True, False):
                    self.assert_draws(diag.boost_ladder, sample, frames=("CM", "S"), quantity=quantity, log_x=log_x)
            for rank in (1, 2, 9):
                self.assert_draws(diag.candidate_sensitivity, sample, rank=rank)
        self.assert_draws(diag.correlation_matrix, None, observables={"x": np.arange(6.0)}, traces=traces)
        with self.assertRaisesRegex(ValueError, "'MISSING'"):
            diag.boost_ladder(traces, frames=("CM", "MISSING"))

    def test_hostile_text_never_breaks_a_figure(self) -> None:
        rng, labels_rng = np.random.default_rng(12), random.Random(12)
        x = np.linspace(0.0, 1.0, 12)
        for _ in range(25):
            labels = [_random_tlatex(labels_rng) + str(i) for i in range(int(rng.integers(1, 9)))]
            self.assert_draws(diag.jigsaw_comparison, dict.fromkeys(labels, x), reference_lines={labels[0]: 0.5})
            self.assert_draws(diag.correlation_matrix, None, observables={label: rng.random(12) for label in labels})
            self.assert_draws(diag.combinatoric_margin, groups=dict.fromkeys(labels, [_Trace()]))
            self.assert_draws(diag.resolution_profile, x, x + 1.0, var_label=labels[0], title=labels[-1])


@unittest.skipIf(hep_fig is None, "hep-fig is not installed")
class DrawnValueTests(_FigureTestCase):
    """The numbers in the figures against direct computations."""

    def test_isr_plateau_profile_and_heatmap(self) -> None:
        rng = np.random.default_rng(13)
        pt, r = rng.exponential(300.0, 500), rng.normal(0.8, 0.4, 500)
        pt_edges, r_edges = np.array([0.0, 100.0, 250.0, 700.0]), np.array([0.7, 0.8, 0.9])
        figure = self.assert_draws(
            diag.isr_plateau, {"pt_isr": pt, "r_isr": r}, bins=(pt_edges, r_edges), profile_bins=pt_edges
        )
        heatmap = _layers(figure, "heatmap")[0]["values"]
        counts, *_ = np.histogram2d(pt, r, (pt_edges, r_edges))
        np.testing.assert_array_equal(np.nan_to_num(np.array(heatmap, float)), counts.T)
        # The profile uses all events of a column, also those outside the visible R_ISR range.
        columns = [r[(pt >= lo) & (pt < hi)] for lo, hi in zip(pt_edges, pt_edges[1:])]
        band = _layers(figure, "band", label="IQR")[0]
        np.testing.assert_allclose(band["y_lo"], [np.percentile(column, 25.0) for column in columns])
        np.testing.assert_allclose(band["y_hi"], [np.percentile(column, 75.0) for column in columns])
        np.testing.assert_allclose(
            _layers(figure, "curve", label="Bin median")[0]["y"], [np.median(column) for column in columns]
        )

    def test_resolution_profile_bands(self) -> None:
        rng = np.random.default_rng(14)
        truth = np.append(rng.uniform(50.0, 500.0, 400), [0.0, 0.0])
        reco = truth * rng.normal(1.1, 0.3, 402) + 1.0
        x = np.append(rng.uniform(0.0, 4.0, 400), [1.0, 2.0])
        edges = [0.5, 1.0, 2.5, 3.0]
        figure = self.assert_draws(diag.resolution_profile, reco, truth, x=x, bins=edges)
        residual = (reco[:400] - truth[:400]) / truth[:400]
        columns = [residual[(x[:400] >= lo) & (x[:400] < hi)] for lo, hi in zip(edges, edges[1:])]
        band = _layers(figure, "band", label="68%")[0]
        for key, percentile in (("y_lo", 15.865525393145708), ("y_hi", 84.1344746068543)):
            np.testing.assert_allclose(band[key], [np.percentile(column, percentile) for column in columns])
        np.testing.assert_allclose(_layers(figure, "curve")[0]["y"], [np.median(column) for column in columns])
        y_lo, y_hi = figure.to_dict()["panels"][0]["y_axis"]["range"]
        self.assertTrue(y_lo < min(band["y_lo"]) and max(band["y_hi"]) < y_hi)
        self.assertIn("Dropped truth=0: 2", _texts(figure))
        self.assertIn(f"x Underflow: {np.sum(x < 0.5)}, Overflow: {np.sum(x > 3.0)}", _texts(figure))

    def test_efficiency_points_and_pass_fail_exchange(self) -> None:
        rng = np.random.default_rng(15)
        x = rng.uniform(0.0, 10.0, 120)
        passed = rng.random(120) < 0.8
        passed[x < 2.0], passed[x > 8.0] = False, True  # The outer bins have k = 0 and k = n.
        edges = np.array([0.0, 2.0, 5.0, 8.0, 10.0, 11.0])  # The last bin is empty and must be skipped.
        for interval in ("clopper-pearson", "wilson"):
            figure = self.assert_draws(diag.combinatoric_efficiency, passed, x, bins=edges, interval=interval)
            mirrored = self.assert_draws(diag.combinatoric_efficiency, ~passed, x, bins=edges, interval=interval)
            points, opposite = _layers(figure, "data")[0], _layers(mirrored, "data")[0]
            counts = [(passed[(x >= lo) & (x < hi)]) for lo, hi in zip(edges, edges[1:-1])]
            np.testing.assert_allclose(points["values"], [np.mean(column) for column in counts])
            self.assertEqual(points["x"], [1.0, 3.5, 6.5, 9.0])
            np.testing.assert_allclose(np.add(points["values"], opposite["values"]), 1.0)
            np.testing.assert_allclose(points["errors_lo"], opposite["errors_hi"], atol=1e-12)
            np.testing.assert_allclose(points["errors_hi"], opposite["errors_lo"], atol=1e-12)

    def test_histograms_of_several_series(self) -> None:
        rng = np.random.default_rng(16)
        edges = np.linspace(0.0, 1.0, 6)
        series = {f"s{i}": rng.random(50 + i) for i in range(3)}
        series["s0"][series["s0"] < 0.2] = 0.9  # An empty baseline bin has no ratio.
        figure = self.assert_draws(diag.jigsaw_comparison, series, bins=edges, normalize=False)
        counts = [np.histogram(values, edges)[0] for values in series.values()]
        drawn = [layer["values"] for layer in _layers(figure, "hist") if layer["draw"] == "step"]
        np.testing.assert_allclose(drawn, counts)
        ratio = _layers(figure, "curve", panel=1)[0]
        segments = ratio["segments"] if "segments" in ratio else [zip(ratio["x"], ratio["y"])]
        points = [point for segment in segments for point in segment]
        self.assertAlmostEqual(min(x for x, _ in points), 0.2)
        np.testing.assert_allclose([y for _, y in points][::2], counts[1][1:] / counts[0][1:])

    def test_event_order_and_invalid_events_do_not_matter(self) -> None:
        rng = np.random.default_rng(17)
        n = 200
        result = {name: rng.random(n) + 0.1 for name in DegenerateInputTests.FIELDS}
        order = rng.permutation(n + 50)
        garbage = rng.choice([NAN, INF, -1e300, 0.0], 50)
        dirty = {name: np.append(column, garbage)[order] for name, column in result.items()}
        dirty["valid"] = (np.arange(n + 50) < n)[order]
        for builder in (diag.isr_plateau, diag.overview):
            self.assert_same_figure(self.assert_draws(builder, result), self.assert_draws(builder, dirty))
        x, passed = result["pt_isr"], result["r_isr"] > 0.5
        reco, order = passed + x, rng.permutation(n)
        self.assert_same_figure(
            diag.combinatoric_efficiency(passed, x), diag.combinatoric_efficiency(passed[order], x[order])
        )
        self.assert_same_figure(
            diag.resolution_profile(reco, x, x=x), diag.resolution_profile(reco[order], x[order], x=x[order])
        )


@unittest.skipIf(hep_fig is None, "hep-fig is not installed")
class TreeTopologyTests(_FigureTestCase):
    @staticmethod
    def _topology(children, *, kinds=None, groups=(), jigsaws=(), **extra):
        """Topology mapping from ``{frame: [children]}``; names are ``F<id>``."""
        kinds = kinds or {}
        frames = [
            {"id": i, "name": f"F{i}", "kind": kinds.get(i, "Decay"), "children": below, "group": None, "min_mass": 0.0}
            for i, below in children.items()
        ]
        for group in groups:
            for frame_id in group["frames"]:
                frames[frame_id]["group"] = group["id"]
        return {"lab_frame": 0, "frames": frames, "groups": list(groups), "jigsaws": list(jigsaws), **extra}

    def _boxes(self, figure):
        """Bounding boxes of the frame nodes, keyed by their centre height."""
        rows: dict[float, list[tuple[float, float]]] = {}
        for layer in _layers(figure, "band"):
            for polygon in layer["polygons"]:
                xs, ys = zip(*polygon)
                rows.setdefault(round(0.5 * (min(ys) + max(ys)), 6), []).append((min(xs), max(xs)))
        return rows

    def _random_tree(self, rng, n):
        children = {i: [] for i in range(n)}
        for i in range(1, n):
            children[int(rng.integers(max(0, i - int(rng.choice([1, 3, 100]))), i))].append(i)
        return children

    def test_boxes_never_overlap_and_every_frame_is_drawn(self) -> None:
        rng = np.random.default_rng(18)
        trees = [{0: []}, {0: [1], 1: []}, {i: [i + 1] if i < 29 else [] for i in range(30)}]
        trees.append({0: list(range(1, 41)), **{i: [] for i in range(1, 41)}})
        trees += [self._random_tree(rng, int(rng.integers(2, 45))) for _ in range(40)]
        for children in trees:
            leaves = [i for i, below in children.items() if not below]
            constraints = [{"min_elements": 1}] * len(leaves)
            group = {"id": 0, "name": "G", "kind": "Combinatoric", "frames": leaves, "constraints": constraints}
            figure = self.assert_draws(diag.tree_diagram, self._topology(children, groups=[group]))
            for boxes in self._boxes(figure).values():
                boxes.sort()
                self.assertTrue(all(left[1] <= right[0] + 1e-9 for left, right in zip(boxes, boxes[1:])))
                self.assertTrue(boxes[0][0] >= 0.0 and boxes[-1][1] <= 1.0)
            texts = [layer["text"] for layer in _layers(figure, "annotation")]
            for frame_id in children:
                self.assertEqual(texts.count(f"#bf{{F_{{{frame_id}}}}}"), 1)
            self.assertEqual(len(_layers(figure, "arrow")), len(children) - 1)

    def test_parents_are_centred_above_their_children(self) -> None:
        children = {0: [1, 2], 1: [3, 4, 5], 2: [], 3: [], 4: [], 5: []}
        figure = self.assert_draws(diag.tree_diagram, self._topology(children))
        x = {layer["text"]: layer["x"] for layer in _layers(figure, "annotation")}
        self.assertAlmostEqual(x["#bf{F_{1}}"], x["#bf{F_{4}}"])
        self.assertAlmostEqual(x["#bf{F_{0}}"], 0.5 * (x["#bf{F_{1}}"] + x["#bf{F_{2}}"]))

    def test_cyclic_jigsaws_unknown_references_and_options(self) -> None:
        slots = [[1, 2, 3, 4, 99]] * 3
        jigsaws = [
            {"id": 0, "name": "A", "kind": "Mass", "group": 0, "child_frames": [[1], [2]], "execute_jigsaws": [1, 3]},
            {"id": 1, "name": "B", "kind": "Comb", "group": 7, "child_frames": slots, "execute_jigsaws": [0, 1, 3, 9]},
            {"id": 2, "name": "C" * 60, "kind": "", "transverse": True, "group": None, "child_frames": [[]]},
            {"id": 3, "name": "Shared", "kind": "SetMassInv", "group": 0},
        ]
        exactly_two = [{"min_elements": 2, "exclusive": True}]
        groups = [
            {"id": 0, "name": "INV", "kind": "Invisible", "frames": [1, 2], "constraints": []},
            {"id": 1, "name": "x" * 50, "kind": "Combinatoric", "frames": [3, 4], "constraints": exactly_two},
            {"id": 2, "name": "EMPTY", "kind": "Combinatoric", "frames": [], "constraints": []},
        ]
        topology = self._topology(
            {0: [1, 2, 3, 4], 1: [], 2: [], 3: [], 4: []},
            kinds={0: "Lab", 1: "Invisible", 2: "Invisible", 3: "Visible", 4: "NoSuchKind"},
            groups=groups,
            jigsaws=jigsaws,
            execution_order=[0, 42],
        )
        topology["frames"][1]["min_mass"], topology["frames"][2]["min_mass"] = 12.5, -1.0
        for options in np.ndindex(2, 2, 2):
            show = dict(zip(("show_groups", "show_jigsaws", "show_constraints"), map(bool, options)))
            figure = self.assert_draws(diag.tree_diagram, topology, **show)
            notes = "\n".join(block.get("text", "") for block in figure.to_dict()["sidebar"]["blocks"])
            self.assertTrue(_is_balanced(notes))
            self.assertEqual("Other registered: 1" in notes, show["show_jigsaws"])
            self.assertEqual(notes.count("#rightarrow Shared"), 2 if show["show_jigsaws"] else 0)  # Once per caller.
            self.assertEqual("(empty)" in notes, show["show_groups"])
            conditions_shown = show["show_groups"] and show["show_constraints"]
            for condition in ("(= 2)", "(m#geq12.5)", "(m<0)"):
                self.assertEqual(condition in notes, conditions_shown)
            self.assertEqual("Topology Summary" in notes, not (show["show_groups"] or show["show_jigsaws"]))

    def test_malformed_topologies(self) -> None:
        for bad, error in (
            ({}, ValueError),
            ({"frames": []}, ValueError),
            ({"lab_frame": 0, "frames": []}, ValueError),
            ({"lab_frame": 9, "frames": [{"id": 0}]}, ValueError),
            (None, TypeError),
            (types.SimpleNamespace(build=lambda: 3), TypeError),
        ):
            with self.subTest(topology=bad), self.assertRaises(error):
                diag.tree_diagram(bad)
        self.assert_draws(diag.tree_diagram, {"lab_frame": 0, "frames": [{"id": 0}]})
        # Frames that the lab frame does not lead to, and references to unknown frames, are left out.
        figure = self.assert_draws(diag.tree_diagram, self._topology({0: [1, 77], 1: [0], 2: [1]}))
        self.assertNotIn("F_{2}", _texts(figure))

    @unittest.skipIf(hep_rjr is None, "the native extension is not built")
    def test_built_tree_builder_and_mapping_agree(self) -> None:
        builder = hep_rjr.TreeBuilder("LAB")
        parent = builder.add_decay_frame("CM", builder.lab_frame)
        for depth in range(12):  # A long chain that sheds one visible frame per level.
            parent_of_next = builder.add_decay_frame(f"D{depth}", parent)
            builder.add_visible_frame(f"V_{depth}", parent)
            parent = parent_of_next
        builder.add_visible_frame("Va", parent)
        builder.add_visible_frame("Vb", parent)
        tree = builder.build()
        figure = self.assert_draws(diag.tree_diagram, tree)
        self.assert_same_figure(figure, diag.tree_diagram(tree.topology()))
        self.assertIn("(28 frames, 0 jigsaws)", figure.to_dict()["suptitle"])


if __name__ == "__main__":
    unittest.main()
