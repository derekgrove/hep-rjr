"""Hostile inputs for the Python bindings: odd array layouts, odd events, masks and bad arguments.

Every container form of the same events must give bit-identical results, and one bad event must
neither change its neighbours nor go unreported. The suite also passes with NumPy alone.
"""

from __future__ import annotations

import pickle
import unittest

import numpy as np

import hep_rjr
from hep_rjr import FourVector, LabTree, RjrValueError, Vec3
from hep_rjr.gen import GenTree, GenTreeBuilder

try:
    import awkward as ak
except ImportError:
    ak = None
try:
    import pyarrow as pa
except ImportError:
    pa = None

needs_awkward = unittest.skipIf(ak is None, "awkward is not installed")
needs_arrow = unittest.skipIf(pa is None, "pyarrow is not installed")

POLAR = ("pt", "eta", "phi", "mass")
CARTESIAN = ("px", "py", "pz", "e")

# Event 1 has no jets, event 2 one lepton, event 3 no leptons.
N_JETS = [3, 0, 2, 4, 1, 2, 5]
N_LEPTONS = [2, 2, 1, 0, 3, 2, 4]
N_EVENTS = len(N_JETS)


def offsets_of(counts) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])


def make_objects(rng, counts, max_mass) -> list[np.ndarray]:
    """Returns ``[offsets, pt, eta, phi, m]``."""
    n = int(np.sum(counts))
    return [
        offsets_of(counts),
        rng.uniform(25.0, 200.0, n),
        rng.uniform(-2.4, 2.4, n),
        rng.uniform(-3.1, 3.1, n),
        rng.uniform(0.0, max_mass, n),
    ]


def make_batch(seed=5, n_jets=N_JETS, n_leptons=N_LEPTONS):
    """Returns the jet columns, the lepton columns and ``[met_pt, met_phi]``."""
    rng = np.random.default_rng(seed)
    n_events = len(n_jets)
    met = [rng.uniform(80.0, 300.0, n_events), rng.uniform(-3.1, 3.1, n_events)]
    return make_objects(rng, n_jets, 20.0), make_objects(rng, n_leptons, 0.2), met


def to_cartesian(columns) -> list[np.ndarray]:
    offsets, *polar = columns
    vectors = [FourVector.from_pt_eta_phi_m(*row).to_tuple() for row in zip(*polar)]
    return [offsets, *np.array(vectors, dtype=np.float64).reshape(-1, 4).T.copy()]


def met_to_cartesian(met) -> list[np.ndarray]:
    vectors = [Vec3.from_pt_phi(*row) for row in zip(*met)]
    return [np.array([v.x for v in vectors]), np.array([v.y for v in vectors])]


def rows(result) -> list[dict]:
    """Splits a batch result into one dict per event, floats as raw bytes."""
    table = []
    for event in range(len(result.valid)):
        row = {}
        for name, column in result._asdict().items():
            if isinstance(column, tuple):
                offsets, values = column
                row[name] = values[offsets[event] : offsets[event + 1]].tolist()
            else:
                row[name] = column[event].tobytes()
        table.append(row)
    return table


SOLVERS = {
    "t0": (hep_rjr.jets_leps_isr, hep_rjr.jets_leps_isr_batch, hep_rjr.jets_leps_isr_event),
    "t1": (hep_rjr.leps_isr, hep_rjr.leps_isr_batch, hep_rjr.leps_isr_event),
}


class AdversarialTestCase(unittest.TestCase):
    maxDiff = 2000

    def setUp(self):
        self.jets, self.leptons, self.met = make_batch()

    def assert_same_results(self, actual, expected):
        self.assertIs(type(actual), type(expected))
        for name, a, b in zip(expected._fields, actual, expected):
            if isinstance(b, tuple):
                self.assertEqual([x.dtype for x in a], [x.dtype for x in b], name)
            else:
                self.assertEqual(a.dtype, b.dtype, name)
        self.assertEqual(rows(actual), rows(expected))

    def assert_invalid_row(self, result, event):
        for name, column in result._asdict().items():
            if isinstance(column, tuple):
                offsets, _ = column
                self.assertEqual(offsets[event], offsets[event + 1], name)
            elif column.dtype == np.float64:
                self.assertTrue(np.isnan(column[event]), name)
            else:
                self.assertEqual(column[event], 0, name)

    def assert_all_forms_match(self, jet_forms, lepton_forms, met_forms=None, **options):
        """Solves every form of the jets, leptons and MET and compares with plain NumPy columns."""
        polar = self.jets, self.leptons, self.met
        for solver, (solve, solve_batch, _) in SOLVERS.items():
            expected = solve_batch(*polar[0], *polar[1], *polar[2])
            self.assertTrue(expected.valid.any())
            jets, leptons = tuple(self.jets), tuple(self.leptons)
            met = tuple(self.met)
            if options.get("cartesian"):
                jets, leptons = tuple(to_cartesian(jets)), tuple(to_cartesian(leptons))
            if options.get("cartesian_met"):
                met = tuple(met_to_cartesian(met))
            cases = [(f"jets {name}", (form, leptons, met)) for name, form in jet_forms.items()]
            cases += [(f"leptons {name}", (jets, form, met)) for name, form in lepton_forms.items()]
            cases += [(f"met {name}", (jets, leptons, form)) for name, form in (met_forms or {}).items()]
            for name, arguments in cases:
                with self.subTest(solver=solver, form=name, **options):
                    actual = solve(*arguments, output_format="numpy", **options)
                    self.assert_same_results(actual, expected)


class TestEventContent(AdversarialTestCase):
    def test_batches_match_single_events_and_skip_unsolvable_ones(self):
        requirements = {"t0": lambda j, l: j >= 1, "t1": lambda j, l: j >= 1 and l >= 2}
        for solver, (_, solve_batch, solve_event) in SOLVERS.items():
            result = solve_batch(*self.jets, *self.leptons, *self.met)
            solvable = [requirements[solver](j, l) for j, l in zip(N_JETS, N_LEPTONS)]
            self.assertEqual(result.valid.tolist(), solvable)
            for event in range(N_EVENTS):
                jets, leptons = (
                    np.column_stack(columns)[offsets[event] : offsets[event + 1]]
                    for offsets, *columns in (self.jets, self.leptons)
                )
                met = (self.met[0][event], self.met[1][event])
                with self.subTest(solver=solver, event=event):
                    if not solvable[event]:
                        self.assert_invalid_row(result, event)
                        with self.assertRaisesRegex(RjrValueError, "requires at least"):
                            solve_event(jets, leptons, met)
                        continue
                    single = solve_event(jets, leptons, met).to_dict()
                    row = rows(result)[event]
                    for name, value in single.items():
                        if isinstance(value, list):
                            self.assertEqual(row[name], value, name)
                        else:
                            dtype = getattr(result, name).dtype
                            self.assertEqual(row[name], np.array(value, dtype).tobytes(), name)

    def test_leptons_none_means_no_leptons(self):
        no_leptons = [np.zeros(N_EVENTS + 1, np.int64), *[np.empty(0)] * 4]
        expected = hep_rjr.jets_leps_isr_batch(*self.jets, *no_leptons, *self.met)
        actual = hep_rjr.jets_leps_isr(tuple(self.jets), None, *self.met)
        self.assert_same_results(actual, expected)
        self.assertFalse(hep_rjr.leps_isr(tuple(self.jets), None, *self.met).valid.any())

    def test_empty_batches(self):
        empty = [np.zeros(1, np.int64), *[np.empty(0)] * 4]
        for solver, (solve, solve_batch, _) in SOLVERS.items():
            for parallel in (True, False):
                with self.subTest(solver=solver, parallel=parallel):
                    result = solve_batch(*empty, *empty, [], [], parallel=parallel)
                    for column in result:
                        if isinstance(column, tuple):
                            self.assertEqual([c.tolist() for c in column], [[0], []])
                        else:
                            self.assertEqual(column.shape, (0,))
                    self.assert_same_results(solve(tuple(empty), None, [], []), result)
                    masked = solve_batch(*empty, *empty, [], [], mask=[], parallel=parallel)
                    self.assert_same_results(masked, result)
        result = hep_rjr.jets_leps_isr_batch(*empty, *empty, [], [])
        self.assert_same_results(
            hep_rjr.jets_leps_isr_batch(*empty, *empty, [], [], jet_is_btag=[]), result
        )
        if ak is not None:
            nothing = ak.Array([])
            for jets in (nothing, (nothing,) * 4):
                for btags in (None, nothing):
                    actual = hep_rjr.jets_leps_isr(
                        jets, nothing, nothing, nothing, jet_is_btag=btags, output_format="numpy"
                    )
                    self.assert_same_results(actual, result)
            self.assertEqual(hep_rjr.leps_isr(nothing, nothing, [], []).valid.to_list(), [])
            with self.assertRaisesRegex(ValueError, r"jet_offsets length \(0\) does not match"):
                hep_rjr.jets_leps_isr(nothing, None, [100.0], [0.0])

    def test_object_limits_name_the_event_and_spare_the_others(self):
        limit = hep_rjr.MAX_JETS
        n_jets = [2, limit + 1, 3, limit + 5]
        jets, leptons, met = make_batch(8, n_jets, [2, 2, 2, 2])
        few = np.array([0, 2])
        for solver, (_, solve_batch, _) in SOLVERS.items():
            if solver == "t0":
                arguments, message = (*jets, *leptons, *met), "event 1: .*exceeds MAX_JETS"
            else:
                # Leps_ISR limits the leptons instead.
                arguments, message = (*leptons, *jets, *met), "event 1: .*exceeds MAX_LEPTONS"
            for parallel in (True, False):
                with self.subTest(solver=solver, parallel=parallel):
                    with self.assertRaisesRegex(RjrValueError, message):
                        solve_batch(*arguments, parallel=parallel)
                    lenient = solve_batch(*arguments, parallel=parallel, on_error="invalid")
                    self.assertEqual(lenient.valid.tolist(), [True, False, True, False])
                    self.assert_invalid_row(lenient, 1)
                    masked = solve_batch(*arguments, mask=np.isin(np.arange(4), few))
                    self.assert_same_results(masked, lenient)

    def test_max_trials_is_an_exact_bound(self):
        # 3 jets and 2 leptons need 76 combinatoric trials.
        jets, leptons, met = make_batch(9, [1, 3, 1], [2, 2, 2])
        expected = hep_rjr.jets_leps_isr_batch(*jets, *leptons, *met)
        enough = hep_rjr.jets_leps_isr_batch(*jets, *leptons, *met, max_trials=76)
        self.assert_same_results(enough, expected)
        for parallel in (True, False):
            with self.assertRaisesRegex(RjrValueError, r"event 1: .*76 .*exceeds max_trials \(75\)"):
                hep_rjr.jets_leps_isr_batch(
                    *jets, *leptons, *met, max_trials=75, parallel=parallel
                )
            capped = hep_rjr.jets_leps_isr_batch(
                *jets, *leptons, *met, max_trials=75, parallel=parallel, on_error="invalid"
            )
            self.assertEqual(capped.valid.tolist(), [True, False, True])
            self.assertEqual(rows(capped)[0], rows(expected)[0])

    def test_degenerate_kinematics(self):
        # No decomposition assigns a jet to S: an invalid row, or an error for a single event.
        unsolvable = {
            "zero momentum": [(0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)],
            "zero momentum and one jet": [(0.0, 0.0, 0.0, 0.0), (50.0, 1.0, 1.0, 5.0)],
            "collinear massless": [(pt, 1.0, 1.0, 0.0) for pt in (50.0, 100.0, 25.0)],
        }
        for name, jets in unsolvable.items():
            with self.subTest(name):
                with self.assertRaisesRegex(RjrValueError, "no visible object to S"):
                    hep_rjr.jets_leps_isr_event(jets, [], (150.0, 1.0))
                result = hep_rjr.jets_leps_isr_batch(
                    [0, len(jets)], *np.array(jets).T, [0, 0], *[np.empty(0)] * 4, [150.0], [1.0]
                )
                self.assert_invalid_row(result, 0)

        solvable = {
            "spacelike": [(50.0, 0.0, 0.0, 10.0), (0.0, 60.0, 0.0, 70.0)],
            "negative energy": [(50.0, 0.0, 0.0, -60.0), (0.0, 60.0, 0.0, 70.0)],
            "huge": [(5e7, 0.0, 0.0, 6e7), (0.0, 6e7, 0.0, 7e7)],
        }
        for name, jets in solvable.items():
            with self.subTest(name):
                single = hep_rjr.jets_leps_isr_event(jets, [], (30.0, 40.0), cartesian=True)
                result = hep_rjr.jets_leps_isr_batch(
                    [0, 2], *np.array(jets).T, [0, 0], *[np.empty(0)] * 4, [30.0], [40.0],
                    cartesian=True, cartesian_met=True,
                )  # fmt: skip
                self.assertEqual(result.valid.tolist(), [True])
                self.assertEqual(result.m_perp[0], single.m_perp)
                self.assertEqual(result.pt_isr[0], single.pt_isr)

    def test_zero_met_is_a_valid_event(self):
        met = [np.zeros(N_EVENTS), np.zeros(N_EVENTS)]
        for _, solve_batch, _ in SOLVERS.values():
            result = solve_batch(*self.jets, *self.leptons, *met)
            self.assertTrue(np.isfinite(result.m_perp[result.valid]).all())


class TestNonFiniteInputs(AdversarialTestCase):
    def test_lowest_bad_event_is_reported_and_neighbours_are_untouched(self):
        # Events 5 and 6 are bad; event 1 has no jets, so its MET is never used.
        bad_events = [6, 5]
        for solver, (_, solve_batch, _) in SOLVERS.items():
            clean = solve_batch(*self.jets, *self.leptons, *self.met)
            arguments = [*self.jets, *self.leptons, *self.met]
            for position in (*range(1, 5), *range(6, 12)):
                for value in (np.nan, np.inf, -np.inf):
                    corrupted = [column.copy() for column in arguments]
                    for event in bad_events:
                        is_met = position >= 10
                        first = event if is_met else arguments[0 if position < 5 else 5][event]
                        corrupted[position][first] = value
                    if position < 10:
                        reason = "non-finite (jet|lepton) four-vector at index 0"
                    else:
                        reason = "non-finite MET"
                    for parallel in (True, False):
                        with self.subTest(
                            solver=solver, position=position, value=value, parallel=parallel
                        ):
                            with self.assertRaisesRegex(RjrValueError, f"event 5: .*{reason}"):
                                solve_batch(*corrupted, parallel=parallel)
                            lenient = solve_batch(*corrupted, parallel=parallel, on_error="invalid")
                            self.assertEqual(rows(lenient)[:5], rows(clean)[:5])
                            self.assert_invalid_row(lenient, 5)
                            self.assert_invalid_row(lenient, 6)

    def test_lowest_bad_event_across_many_tasks(self):
        n_events = 1000
        jets, leptons, met = make_batch(3, [2] * n_events, [2] * n_events)
        met[0][[999, 640, 417, 418]] = np.nan
        for _, solve_batch, _ in SOLVERS.values():
            for _ in range(5):
                with self.assertRaisesRegex(RjrValueError, "event 417: "):
                    solve_batch(*jets, *leptons, *met)
            lenient = solve_batch(*jets, *leptons, *met, on_error="invalid")
            self.assertEqual(np.flatnonzero(~lenient.valid).tolist(), [417, 418, 640, 999])
            sequential = solve_batch(*jets, *leptons, *met, on_error="invalid", parallel=False)
            self.assert_same_results(lenient, sequential)

    def test_masking_out_the_bad_event(self):
        self.met[0][5] = np.nan
        mask = np.arange(N_EVENTS) != 5
        for _, solve_batch, _ in SOLVERS.values():
            masked = solve_batch(*self.jets, *self.leptons, *self.met, mask=mask)
            lenient = solve_batch(*self.jets, *self.leptons, *self.met, on_error="invalid")
            self.assert_same_results(masked, lenient)

    def test_on_error_is_checked(self):
        for _, solve_batch, _ in SOLVERS.values():
            with self.assertRaisesRegex(RjrValueError, "on_error must be 'raise' or 'invalid'"):
                solve_batch(*self.jets, *self.leptons, *self.met, on_error="ignore")


class TestMasks(AdversarialTestCase):
    MASK = np.array([True, True, False, True, False, True, False])

    def solve(self, mask, **options):
        return hep_rjr.jets_leps_isr(
            tuple(self.jets), tuple(self.leptons), *self.met, mask=mask, output_format="numpy", **options
        )

    def test_masks_select_events(self):
        full, masked = self.solve(None), self.solve(self.MASK)
        for event, selected in enumerate(self.MASK):
            if selected:
                self.assertEqual(rows(masked)[event], rows(full)[event])
            else:
                self.assert_invalid_row(masked, event)
        self.assert_same_results(self.solve(np.ones(N_EVENTS, bool)), full)
        nothing = self.solve(np.zeros(N_EVENTS, bool))
        for event in range(N_EVENTS):
            self.assert_invalid_row(nothing, event)

    def test_mask_layouts(self):
        padded = np.zeros(3 * N_EVENTS, bool)
        padded[::3] = self.MASK
        forms = {
            "strided": padded[::3],
            "reversed": self.MASK[::-1].copy()[::-1],
            "column": np.column_stack([~self.MASK, self.MASK])[:, 1],
            "list": self.MASK.tolist(),
            "uint8": self.MASK.astype(np.uint8),
            "int64 with other nonzero values": self.MASK.astype(np.int64) * -7,
            "unmasked masked array": np.ma.MaskedArray(self.MASK),
        }
        if ak is not None:
            forms["awkward"] = ak.Array(self.MASK)
            forms["awkward slice"] = ak.Array(np.concatenate([~self.MASK, self.MASK]))[N_EVENTS:]
            forms["awkward option without None"] = ak.Array([*self.MASK.tolist(), None])[:-1]
        if pa is not None:
            array = pa.array([False, *self.MASK.tolist(), None])[1:-1]
            forms["arrow slice"] = array
            forms["arrow chunks"] = pa.chunked_array([array[:3], array[3:3], array[3:]])
        expected = self.solve(self.MASK)
        for name, mask in forms.items():
            for parallel in (True, False):
                with self.subTest(name, parallel=parallel):
                    self.assert_same_results(self.solve(mask, parallel=parallel), expected)

    def test_bad_masks_are_rejected(self):
        cases = {
            "too short": (self.MASK[:-1], ValueError, r"length \(7\) does not match mask length \(6\)"),
            "too long": (np.ones(8, bool), ValueError, r"does not match mask length \(8\)"),
            "2D": (self.MASK[:, None], ValueError, "mask: expected 1D array, got 2D"),
            "float": (self.MASK.astype(float), TypeError, "mask: expected bool or integer"),
            "str": (["yes"] * N_EVENTS, TypeError, "mask: expected bool or integer"),
            "None entry": ([True] * 6 + [None], TypeError, "mask: expected bool or integer"),
            "masked entry": (np.ma.MaskedArray(self.MASK, ~self.MASK), RjrValueError, "mask: masked"),
        }
        if ak is not None:
            cases["awkward None"] = (ak.Array([True] * 6 + [None]), RjrValueError, r"mask: .*null \(None\)")
        if pa is not None:
            cases["arrow null"] = (pa.array([True] * 6 + [None]), RjrValueError, "mask: nulls in PyArrow")
        for name, (mask, error, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(error, message):
                self.solve(mask)


class TestNumpyLayouts(AdversarialTestCase):
    def numpy_forms(self, columns):
        offsets, *components = columns
        table = np.column_stack(components)
        fortran = np.asfortranarray(table)
        wide = np.full((len(table), 9), np.nan)
        wide[:, 1::2] = table
        read_only = [component.copy() for component in components]
        for component in read_only:
            component.flags.writeable = False
        jagged = [(offsets, component) for component in components]
        shifted = np.concatenate([[np.nan] * 3, components[1], [np.nan]])
        return {
            "C rows": (offsets, *table.T),
            "Fortran columns": (offsets, *(fortran[:, i] for i in range(4))),
            "every other column": (offsets, *(wide[:, i] for i in range(1, 9, 2))),
            "reversed": (offsets, *(component[::-1].copy()[::-1] for component in components)),
            "read-only": (offsets, *read_only),
            "int32 offsets": (offsets.astype(np.int32), *components),
            "uint32 offsets": (offsets.astype(np.uint32), *components),
            "uint64 offsets": (offsets.astype(np.uint64), *components),
            "strided offsets": (np.repeat(offsets, 2)[::2], *components),
            "jagged tuples": tuple(jagged),
            "one component with its own offsets": (jagged[0], (offsets + 3, shifted), *jagged[2:]),
            "mapping of jagged tuples": dict(zip(POLAR, jagged)),
            "mapping with offsets": {"offsets": offsets, **dict(zip(POLAR, components))},
        }

    def test_layouts(self):
        met = np.column_stack(self.met)
        met_forms = {
            "table": met,
            "Fortran table": np.asfortranarray(met),
            "strided tuple": (met[:, 0], met[:, 1]),
            "mapping": {"pt": self.met[0], "phi": self.met[1]},
        }
        self.assert_all_forms_match(
            self.numpy_forms(self.jets), self.numpy_forms(self.leptons), met_forms
        )

    def test_float32_is_widened_exactly(self):
        for solver, (_, solve_batch, _) in SOLVERS.items():
            columns = [*self.jets, *self.leptons, *self.met]
            narrow = [c.astype(np.float32) if c.dtype == np.float64 else c for c in columns]
            widened = [c.astype(np.float64) if c.dtype == np.float32 else c for c in narrow]
            strided = [np.repeat(c, 2)[::2] for c in narrow]
            expected = solve_batch(*widened)
            for name, form in {"float32": narrow, "strided float32": strided}.items():
                with self.subTest(name, solver=solver):
                    self.assert_same_results(solve_batch(*form), expected)

    def test_integer_components(self):
        columns = [np.rint(c) for c in (*self.jets, *self.leptons, *self.met)]
        for _, solve_batch, _ in SOLVERS.values():
            expected = solve_batch(*(c.astype(np.int64) if i in (0, 5) else c for i, c in enumerate(columns)))
            for dtype in (np.int32, np.int64):
                with self.subTest(dtype=dtype):
                    self.assert_same_results(solve_batch(*(c.astype(dtype) for c in columns)), expected)

    def test_unsupported_dtypes_raise_instead_of_being_misread(self):
        for dtype in (">f8", ">f4", np.float16, np.uint8, np.complex128, object):
            jets = list(self.jets)
            jets[1] = jets[1].astype(dtype)
            with self.subTest(dtype=dtype), self.assertRaisesRegex(TypeError, "jet_pt: expected float32"):
                hep_rjr.jets_leps_isr_batch(*jets, *self.leptons, *self.met)
        with self.assertRaisesRegex(TypeError, "jet_offsets: unsupported offsets dtype"):
            hep_rjr.jets_leps_isr_batch(
                self.jets[0].astype(">i8"), *self.jets[1:], *self.leptons, *self.met
            )

    def test_bad_offsets(self):
        n_jets = int(self.jets[0][-1])
        cases = {
            "decreasing": ([0, 3, 2, 5, 9, 10, 12, 17], "non-monotonic offsets at event 1"),
            "negative": ([-1, 3, 3, 5, 9, 10, 12, 17], r"position 0 \(-1\) is negative"),
            "beyond the values": ([0, 3, 3, 5, 9, 10, 12, n_jets + 1], "exceeds values length"),
            "empty": (np.empty(0, np.int64), "at least 1 entry"),
            "too few events": ([0, 3, 3, 5, 9, 10, 12], "does not match lep_offsets length"),
        }
        for name, (offsets, message) in cases.items():
            for dtype in (np.int64, np.int32):
                with self.subTest(name, dtype=dtype), self.assertRaisesRegex(ValueError, message):
                    hep_rjr.jets_leps_isr_batch(
                        np.asarray(offsets, dtype), *self.jets[1:], *self.leptons, *self.met
                    )

    def test_mismatched_lengths(self):
        columns = [*self.jets, *self.leptons, *self.met]
        names = ["", "", "jet_eta", "jet_phi", "jet_m", "", "", "lep_eta", "lep_phi", "lep_m"]
        names += ["met_pt", "met_phi"]
        for position, name in enumerate(names):
            if name:
                shorter = list(columns)
                shorter[position] = shorter[position][:-1]
                with self.subTest(name), self.assertRaisesRegex(ValueError, f"does not match {name} length"):
                    hep_rjr.jets_leps_isr_batch(*shorter)
        with self.assertRaisesRegex(ValueError, "does not match jet_is_btag length"):
            hep_rjr.jets_leps_isr_batch(*columns, jet_is_btag=np.ones(3, bool))
        jagged = [(self.jets[0], component) for component in self.jets[1:]]
        jagged[2] = (np.minimum(self.jets[0], 9), self.jets[3])
        with self.assertRaisesRegex(RjrValueError, r"jets\[2\]: jagged offsets do not match"):
            hep_rjr.jets_leps_isr(tuple(jagged), None, *self.met)

    def test_single_event_tables(self):
        offsets, *components = self.jets
        table = np.column_stack(components)[offsets[6] : offsets[7]]
        met = (120.0, 0.5)
        expected = hep_rjr.jets_leps_isr_event([tuple(row) for row in table.tolist()], [], met)
        wide = np.full((2 * len(table), 9), np.nan)
        wide[::2, 1::2] = table
        forms = {
            "C": table,
            "Fortran": np.asfortranarray(table),
            "strided": wide[::2, 1::2],
            "reversed": table[::-1, ::-1].copy()[::-1, ::-1],
            "transposed": table.T.copy().T,
            "mapping": dict(zip(POLAR, table.T)),
            "rows": list(table),
        }
        for name, form in forms.items():
            with self.subTest(name):
                self.assertEqual(hep_rjr.jets_leps_isr_event(form, [], met), expected)

    def test_misaligned_arrays(self):
        """Fields of packed records and views into byte buffers at odd addresses."""

        def packed(column):
            table = np.zeros(len(column), np.dtype([("flag", "u1"), ("value", column.dtype)]))
            table["value"] = column
            return table["value"]

        def shifted(array):
            buffer = np.zeros(array.nbytes + 1, np.uint8)
            view = buffer[1:].view(array.dtype).reshape(array.shape)
            view[...] = array
            return view

        columns = [*self.jets, *self.leptons, *self.met]
        singles = [c.astype(np.float32 if c.dtype == np.float64 else np.int32) for c in columns]
        for solver, (_, solve_batch, _) in SOLVERS.items():
            for form in (packed, shifted):
                for originals in (columns, singles):
                    misaligned = [form(column) for column in originals]
                    self.assertFalse(any(column.flags.aligned for column in misaligned))
                    with self.subTest(solver=solver, form=form.__name__, dtype=originals[1].dtype):
                        self.assert_same_results(solve_batch(*misaligned), solve_batch(*originals))

        jets = np.column_stack(self.jets[1:])[:3]
        met = (150.0, 0.5)
        expected = hep_rjr.jets_leps_isr_event(jets, [], met)
        fortran = shifted(jets.T).T
        for name, table in {"C": shifted(jets), "Fortran": fortran}.items():
            self.assertFalse(table.flags.aligned)
            with self.subTest("single event", order=name):
                self.assertEqual(hep_rjr.jets_leps_isr_event(table, [], met), expected)

    def test_btag_layouts(self):
        offsets, *components = self.jets
        btags = np.random.default_rng(2).random(len(components[0])) < 0.5
        expected = hep_rjr.jets_leps_isr_batch(
            *self.jets, *self.leptons, *self.met, jet_is_btag=btags
        )
        self.assertEqual(int((expected.n_bjet_isr + expected.n_bjet_s).sum()), int(btags.sum()))
        padded = np.concatenate([[True] * 2, btags, [True]])
        forms = {
            "flat": btags,
            "strided": np.repeat(btags, 2)[::2],
            "int8": btags.astype(np.int8),
            "jagged": (offsets, btags),
            "jagged with its own offsets": (offsets + 2, padded),
        }
        if ak is not None:
            jagged = ak.unflatten(ak.Array(btags), np.diff(offsets))
            forms["awkward"] = jagged
            forms["awkward reversed twice"] = jagged[::-1][::-1]
        if pa is not None:
            array = pa.LargeListArray.from_arrays(offsets + 2, pa.array(padded))
            forms["arrow"] = array
            forms["arrow chunks"] = pa.chunked_array([array[:4], array[4:]])
        for name, form in forms.items():
            with self.subTest(name):
                actual = hep_rjr.jets_leps_isr(
                    tuple(self.jets), tuple(self.leptons), *self.met,
                    jet_is_btag=form, output_format="numpy",
                )  # fmt: skip
                self.assert_same_results(actual, expected)


@needs_awkward
class TestAwkwardLayouts(AdversarialTestCase):
    def awkward_forms(self, columns, names=POLAR):
        offsets, *components = columns
        counts = np.diff(offsets)
        n_events = len(counts)
        records = ak.unflatten(ak.zip(dict(zip(names, components))), counts)
        junk = ak.unflatten(ak.zip({name: np.full(3, np.nan) for name in names}), [1, 0, 2])
        padded = ak.concatenate([junk, records, junk])
        interleaved = ak.concatenate([records, records])[np.repeat(np.arange(n_events), 2)]
        # Every real object is followed by one that the object-level filter removes.
        doubled = ak.unflatten(ak.zip({n: np.repeat(c, 2) for n, c in zip(names, components)}), 2 * counts)
        fields = [records[name] for name in names]
        return {
            "records": records,
            "slice": padded[3 : 3 + n_events],
            "event filter": interleaved[np.arange(2 * n_events) % 2 == 0],
            "event order twice reversed": records[::-1][::-1],
            "object filter": doubled[ak.local_index(doubled) % 2 == 0],
            "packed": ak.to_packed(padded[3 : 3 + n_events]),
            "option without None": ak.concatenate([records, ak.Array([None])])[:n_events],
            "jagged tuple": tuple(fields),
            "mixed slices": (fields[0], *(ak.concatenate([f, f])[n_events:] for f in fields[1:])),
            "mapping": dict(zip(names, fields)),
            "32 bit offsets": self.with_int32_offsets(records),
        }

    @staticmethod
    def with_int32_offsets(array):
        form, length, buffers = ak.to_buffers(ak.to_packed(array))
        offsets = [key for key in buffers if key.endswith("offsets")]
        buffers = {**buffers, **{key: buffers[key].astype(np.int32) for key in offsets}}
        form = ak.forms.from_json(form.to_json().replace('"i64"', '"i32"'))
        array = ak.from_buffers(form, length, buffers)
        assert array.layout.offsets.data.dtype == np.int32
        return array

    def met_forms(self, met, names=("pt", "phi")):
        records = ak.zip(dict(zip(names, met)))
        repeated = ak.concatenate([records, records])
        return {
            "records": records,
            "slice": repeated[N_EVENTS:],
            "filter": repeated[np.arange(2 * N_EVENTS) < N_EVENTS],
            "option without None": ak.concatenate([records, ak.Array([None])])[:N_EVENTS],
            "tuple": (repeated[names[0]][N_EVENTS:], records[names[1]]),
        }

    def test_layouts(self):
        self.assert_all_forms_match(
            self.awkward_forms(self.jets), self.awkward_forms(self.leptons), self.met_forms(self.met)
        )

    def test_cartesian_layouts(self):
        self.assert_all_forms_match(
            self.awkward_forms(to_cartesian(self.jets), CARTESIAN),
            self.awkward_forms(to_cartesian(self.leptons), CARTESIAN),
            cartesian=True,
        )
        self.assert_all_forms_match(
            {}, {}, self.met_forms(met_to_cartesian(self.met), ("px", "py")), cartesian_met=True
        )

    def test_regular_arrays_ignore_surplus_values(self):
        jets, _, met = make_batch(4, [2, 2, 2], [0, 0, 0])
        expected = hep_rjr.jets_leps_isr(tuple(jets), None, *met)
        components = []
        for component in jets[1:]:
            content = ak.contents.NumpyArray(np.append(component, np.nan))
            components.append(ak.Array(ak.contents.RegularArray(content, 2)))
        self.assertEqual(components[0].layout.length, 3)
        if pa is not None:
            self.assertEqual(hep_rjr.to_arrow(components[0]).values.to_pylist(), jets[1].tolist())
        actual = hep_rjr.jets_leps_isr(tuple(components), None, *met, output_format="numpy")
        self.assert_same_results(actual, expected)
        table = ak.to_regular(ak.unflatten(ak.Array(np.column_stack(jets[1:])), 2))
        actual = hep_rjr.jets_leps_isr(ak.from_regular(table, axis=1), None, *met, output_format="numpy")
        self.assert_same_results(actual, expected)

    def test_none_entries_are_rejected_at_every_level(self):
        records = self.awkward_forms(self.jets)["records"]
        lists = records.to_list()
        cases = {
            "event": ([*lists[:-1], None], "list-level null"),
            "object": ([*lists[:-1], [None]], "record-level null"),
            "field": ([*lists[:-1], [{**lists[-1][0], "eta": None}]], "jets.eta: .*null"),
        }
        for name, (events, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(RjrValueError, message):
                hep_rjr.jets_leps_isr(ak.Array(events), None, *self.met)

    def test_missing_and_ambiguous_fields(self):
        records = self.awkward_forms(self.jets)["records"]
        with self.assertRaisesRegex(KeyError, r"jets: missing field .*'eta'.*found \['mass', 'phi', 'pt'\]"):
            hep_rjr.jets_leps_isr(records[["pt", "phi", "mass"]], None, *self.met)
        # "mass" wins over "m".
        both = ak.with_field(records, ak.full_like(records.mass, np.nan), "m")
        expected = hep_rjr.jets_leps_isr(tuple(self.jets), None, *self.met)
        actual = hep_rjr.jets_leps_isr(both, None, *self.met, output_format="numpy")
        self.assert_same_results(actual, expected)

    def test_output_library_follows_the_input(self):
        records = self.awkward_forms(self.jets)["records"]
        result = hep_rjr.jets_leps_isr(records, tuple(self.leptons), *self.met)
        expected = hep_rjr.jets_leps_isr_batch(*self.jets, *self.leptons, *self.met)
        self.assertIsInstance(result.valid, ak.Array)
        self.assertEqual(result.valid.to_list(), expected.valid.tolist())
        offsets, values = expected.index_jet_isr
        self.assertEqual(result.index_jet_isr.to_list(), ak.unflatten(values, np.diff(offsets)).to_list())


@needs_arrow
class TestArrowLayouts(AdversarialTestCase):
    def arrow_forms(self, columns, names=POLAR):
        offsets, *components = columns
        structs = pa.StructArray.from_arrays([pa.array(c) for c in components], names)
        junk = pa.StructArray.from_arrays([pa.array(np.full(2, np.nan))] * 4, names)
        padded_structs = pa.concat_arrays([junk, structs, junk])
        forms = {}
        for name, list_type, dtype in (
            ("list", pa.ListArray, np.int32),
            ("large_list", pa.LargeListArray, np.int64),
        ):

            def lists(offsets, values):
                return list_type.from_arrays(pa.array(offsets.astype(dtype)), values)

            array = lists(offsets, structs)
            # Leading and trailing junk events, on values that start at a non-zero offset.
            padded_offsets = np.concatenate([[0, 1], offsets + 1, [offsets[-1] + 2]])
            padded = lists(padded_offsets, padded_structs[1:])
            inner = padded[2:-1]
            self.assertEqual(len(inner), len(offsets) - 1)
            fields = [lists(offsets, pa.array(component)) for component in components]
            forms[name] = array
            forms[f"{name} slice of sliced values"] = inner
            forms[f"{name} chunks"] = pa.chunked_array([array[:2], array[2:2], array[2:]])
            forms[f"{name} chunks of slices"] = pa.chunked_array([inner[:3], inner[3:]])
            forms[f"{name} jagged tuple"] = tuple(fields)
            forms[f"{name} mapping of chunks"] = {
                field_name: pa.chunked_array([field[:1], field[1:]])
                for field_name, field in zip(names, fields)
            }
        return forms

    def met_forms(self, met, names=("pt", "phi")):
        structs = pa.StructArray.from_arrays([pa.array(c) for c in met], names)
        padded = pa.concat_arrays([structs[3:5], structs, structs[:1]])[2:-1]
        return {
            "structs": structs,
            "slice": padded,
            "chunks": pa.chunked_array([padded[:4], structs[4:]]),
            "tuple": (pa.array(met[0]), pa.chunked_array([met[1][:2], met[1][2:]])),
        }

    def test_layouts(self):
        self.assert_all_forms_match(
            self.arrow_forms(self.jets), self.arrow_forms(self.leptons), self.met_forms(self.met)
        )

    def test_cartesian_layouts(self):
        self.assert_all_forms_match(
            self.arrow_forms(to_cartesian(self.jets), CARTESIAN),
            self.arrow_forms(to_cartesian(self.leptons), CARTESIAN),
            cartesian=True,
        )
        self.assert_all_forms_match(
            {}, {}, self.met_forms(met_to_cartesian(self.met), ("px", "py")), cartesian_met=True
        )

    def test_nulls_are_rejected_at_every_level_but_only_inside_the_slice(self):
        struct = pa.struct([(name, pa.float64()) for name in POLAR])
        jet = {"pt": 50.0, "eta": 0.1, "phi": 0.2, "mass": 5.0}
        cases = {
            "event": ([[jet], None], "list-level nulls"),
            "object": ([[jet], [None]], "struct-level nulls"),
            "field": ([[jet], [{**jet, "phi": None}]], "jets.phi: field-level nulls"),
        }
        for list_type in (pa.list_, pa.large_list):
            for name, (events, message) in cases.items():
                array = pa.array(events, list_type(struct))
                with self.subTest(name), self.assertRaisesRegex(RjrValueError, message):
                    hep_rjr.jets_leps_isr(array, None, [100.0, 100.0], [0.0, 0.0])
                result = hep_rjr.jets_leps_isr(array[:1], None, [100.0], [0.0])
                self.assertEqual(result.valid.to_pylist(), [False])

    def test_unsupported_list_types_raise(self):
        jets = pa.array([[1.0, 2.0]] * N_EVENTS, pa.list_(pa.float64(), 2))
        with self.assertRaisesRegex(TypeError, r"jets\[0\]: expected PyArrow ListArray or LargeListArray"):
            hep_rjr.jets_leps_isr((jets,) * 4, None, *self.met)

    def test_output_library_follows_the_input(self):
        array = self.arrow_forms(self.jets)["list chunks"]
        result = hep_rjr.jets_leps_isr(array, tuple(self.leptons), *self.met)
        expected = hep_rjr.jets_leps_isr_batch(*self.jets, *self.leptons, *self.met)
        self.assertEqual(result.valid.to_pylist(), expected.valid.tolist())
        self.assertTrue(pa.types.is_large_list(result.index_jet_isr.type))
        self.assertEqual(result.index_jet_isr.values.to_pylist(), expected.index_jet_isr[1].tolist())


class TestCartesian(AdversarialTestCase):
    def test_cartesian_columns_match_polar_ones(self):
        jets, leptons = tuple(to_cartesian(self.jets)), tuple(to_cartesian(self.leptons))
        jagged = [(jets[0], component) for component in jets[1:]]
        forms = {"columns": jets, "jagged tuples": tuple(jagged), "mapping": dict(zip(CARTESIAN, jagged))}
        met = met_to_cartesian(self.met)
        met_forms = {"table": np.column_stack(met), "mapping": {"px": met[0], "py": met[1]}}
        self.assert_all_forms_match(forms, {"columns": leptons}, cartesian=True)
        self.assert_all_forms_match({}, {}, met_forms, cartesian_met=True)
        self.assert_all_forms_match(forms, {}, met_forms, cartesian=True, cartesian_met=True)

    def test_the_two_flags_are_independent(self):
        jets, leptons = tuple(to_cartesian(self.jets)), tuple(to_cartesian(self.leptons))
        expected = hep_rjr.jets_leps_isr_batch(*self.jets, *self.leptons, *self.met)
        wrong = hep_rjr.jets_leps_isr_batch(*jets, *leptons, *met_to_cartesian(self.met), cartesian=True)
        self.assertNotEqual(rows(wrong), rows(expected))

    def test_single_events(self):
        offsets, *polar = self.jets
        event = slice(offsets[6], offsets[7])
        jets = np.column_stack(polar)[event]
        cartesian = np.column_stack(to_cartesian(self.jets)[1:])[event]
        met = Vec3.from_pt_phi(150.0, 0.7)
        expected = hep_rjr.jets_leps_isr_event(jets, [], (150.0, 0.7))
        for name, arguments in {
            "table": (cartesian, (met.x, met.y)),
            "vectors": ([FourVector(*row) for row in cartesian], met),
            "mappings": ([dict(zip(CARTESIAN, row)) for row in cartesian], {"px": met.x, "py": met.y}),
        }.items():
            with self.subTest(name):
                actual = hep_rjr.jets_leps_isr_event(arguments[0], [], arguments[1], cartesian=True)
                self.assertEqual(actual, expected)


class TestLabTreeBatch(AdversarialTestCase):
    OBSERVABLES = [("mass", "S"), ("mass", "CM"), ("momentum_in", "ISR", "CM")]

    def setUp(self):
        self.tree = LabTree.leps_isr()
        # Exactly one ISR four-vector and at least two leptons per event.
        self.isr, self.leptons, self.met = make_batch(6, [1] * 6, [2, 3, 2, 4, 2, 3])

    def columns(self):
        return {"ISR": tuple(self.isr[1:]), "COMB_L": tuple(self.leptons), "INV": tuple(self.met)}

    def events(self):
        offsets, *leptons = self.leptons
        isr, leptons, met = map(np.column_stack, (self.isr[1:], leptons, self.met))
        return [
            {
                "visible": {"ISR": tuple(isr[i])},
                "combinatoric": {"COMB_L": leptons[offsets[i] : offsets[i + 1]]},
                "invisible_met": {"INV": tuple(met[i])},
            }
            for i in range(len(isr))
        ]

    def assert_same_columns(self, actual, expected):
        self.assertEqual(list(actual), list(expected))
        for name, column in expected.items():
            self.assertEqual(actual[name].dtype, column.dtype, name)
            self.assertEqual(actual[name].tobytes(), column.tobytes(), name)

    def test_container_forms_match_single_events(self):
        expected = self.tree.analyze_batch(self.events(), self.OBSERVABLES, parallel=False)
        self.assertEqual(list(expected), ["valid", "mass_S", "mass_CM", "momentum_in_ISR_CM"])
        self.assertTrue(expected["valid"].all())
        for i, event in enumerate(self.events()):
            solved = self.tree.analyze(*event.values())
            self.assertEqual(solved.mass("S"), expected["mass_S"][i])

        flat = self.columns()
        forms = {
            "flat": flat,
            "structured": {
                "visible": {"ISR": np.asfortranarray(np.column_stack(self.isr[1:]))},
                "combinatoric": {"COMB_L": flat["COMB_L"]},
                "invisible_met": {"INV": np.column_stack(self.met)},
                "invisible_four_vector": None,
            },
        }
        if ak is not None:
            offsets, *leptons = self.leptons
            records = ak.unflatten(ak.zip(dict(zip(POLAR, leptons))), np.diff(offsets))
            forms["awkward"] = {
                "ISR": ak.zip(dict(zip(POLAR, self.isr[1:])))[::-1][::-1],
                "COMB_L": ak.concatenate([records[:2], records])[2:],
                "INV": ak.zip({"pt": self.met[0], "phi": self.met[1]}),
            }
        if pa is not None:
            isr = pa.StructArray.from_arrays([pa.array(c) for c in self.isr[1:]], POLAR)
            forms["arrow"] = {**flat, "ISR": pa.chunked_array([isr[:2], isr[2:]])}
        for name, events in forms.items():
            for parallel in (True, False):
                with self.subTest(name, parallel=parallel):
                    actual = self.tree.analyze_batch(events, self.OBSERVABLES, parallel=parallel)
                    self.assert_same_columns(actual, expected)

    def test_cartesian_columns(self):
        expected = self.tree.analyze_batch(self.columns(), self.OBSERVABLES)
        cartesian = {
            "ISR": tuple(to_cartesian(self.isr)[1:]),
            "COMB_L": tuple(to_cartesian(self.leptons)),
            "INV": tuple(met_to_cartesian(self.met)),
        }
        actual = self.tree.analyze_batch(cartesian, self.OBSERVABLES, cartesian=True)
        self.assert_same_columns(actual, expected)

    def test_bad_events(self):
        self.met[0][[4, 2]] = np.nan
        for name, events in {"columns": self.columns(), "events": self.events()}.items():
            for parallel in (True, False):
                with self.subTest(name, parallel=parallel):
                    with self.assertRaisesRegex(RjrValueError, "event 2: "):
                        self.tree.analyze_batch(events, self.OBSERVABLES, parallel=parallel)
                    result = self.tree.analyze_batch(
                        events, self.OBSERVABLES, parallel=parallel, on_error="invalid"
                    )
                    self.assertEqual(np.flatnonzero(~result["valid"]).tolist(), [2, 4])
                    self.assertEqual(np.flatnonzero(np.isnan(result["mass_S"])).tolist(), [2, 4])

    def test_bad_columns(self):
        columns = self.columns()
        cases = {
            "length": ({"ISR": tuple(c[:-1] for c in self.isr[1:])}, ValueError, "event count"),
            "unknown name": ({"nope": columns["ISR"]}, KeyError, "unknown frame or group name 'nope'"),
            "integer key": ({3: columns["ISR"]}, RjrValueError, "integer key 3 is ambiguous"),
            "3-tuple": ({"ISR": tuple(self.isr[1:4])}, TypeError, "ISR: expected 4-tuple"),
            "5-tuple for an invisible group": ({"INV": tuple(self.isr)}, TypeError, "met: pass"),
        }
        for name, (replacement, error, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(error, message):
                self.tree.analyze_batch({**columns, **replacement}, self.OBSERVABLES)

    def test_no_events(self):
        for events in ([], {}):
            result = self.tree.analyze_batch(events, self.OBSERVABLES)
            self.assertEqual([len(column) for column in result.values()], [0, 0, 0, 0])


class TestEngineWorkspace(unittest.TestCase):
    EVENT = {
        "visible": {"Va": (50.0, 0.3, 0.1, 5.0), "Vb": (40.0, -0.5, 2.5, 5.0)},
        "invisible_met": {"INV": (60.0, 1.0)},
    }

    def test_a_workspace_in_use_raises_a_catchable_error(self):
        errors = []

        def split_in_half(context):
            # The outer analyze_with call still holds the workspace here.
            try:
                tree.analyze_with(workspace, **self.EVENT)
            except Exception as error:
                errors.append(error)
            half = 0.5 * context.parent()
            return [half, half]

        builder = hep_rjr.TreeBuilder("LAB")
        parent = builder.add_decay_frame("X", builder.lab_frame)
        group = builder.add_invisible_group("INV")
        for side in "ab":
            decay = builder.add_decay_frame(f"X{side}", parent)
            builder.add_visible_frame(f"V{side}", decay)
            builder.add_frame_to_group(group, builder.add_invisible_frame(f"I{side}", decay))
        builder.add_set_mass_inv_jigsaw("MASS", group)
        rapidity = builder.add_set_rapidity_inv_jigsaw("RAPIDITY", group)
        builder.add_inv_visible_frame(rapidity, parent, 0)
        split = builder.add_invisible_jigsaw("HALF", group, 2, 2, split_in_half)
        for slot, side in enumerate("ab"):
            builder.add_inv_visible_frame(split, f"V{side}", slot)
            builder.add_inv_invisible_frame(split, f"I{side}", slot)
        tree = builder.build()
        workspace = tree.new_workspace()
        solved = tree.analyze_with(workspace, **self.EVENT)
        self.assertGreater(len(errors), 0)
        for error in errors:
            self.assertIsInstance(error, RuntimeError)
        # The workspace stays usable.
        again = tree.analyze_with(workspace, **self.EVENT)
        self.assertEqual(again.mass("X"), solved.mass("X"))

    def test_workspaces_come_from_a_tree(self):
        with self.assertRaisesRegex(TypeError, "cannot create"):
            hep_rjr.EngineWorkspace()


class TestPickling(AdversarialTestCase):
    def test_lab_tree(self):
        event = ({"ISR": (80.0, 0.1, 0.2, 5.0)}, {"COMB_L": [(30.0, 0.1, 1.2, 0.1), (25.0, 0.4, -2.0, 0.1)]})
        for tree in (LabTree.leps_isr(), hep_rjr.leps_isr_with_handles()[0]):
            for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
                copy = pickle.loads(pickle.dumps(tree, protocol))
                self.assertEqual(copy.topology(), tree.topology())
                a, b = (t.analyze(*event, {"INV": (150.0, 1.0)}) for t in (tree, copy))
                for frame in tree.frame_names():
                    self.assertEqual(a.four_vector(frame).to_tuple(), b.four_vector(frame).to_tuple())

    def test_gen_tree(self):
        builder = GenTreeBuilder("LAB", sqrt_s=13000.0)
        builder.add_resonance_frame("X", "LAB", 125.0, 2.0)
        builder.add_visible_frame("V", "X", 1.5)
        builder.add_invisible_frame("I", "X")
        tree = builder.build()
        copy = pickle.loads(pickle.dumps(tree))
        self.assertIsInstance(copy, GenTree)
        self.assertEqual(copy.to_json(), tree.to_json())
        for a, b in zip(tree.generate_batch(5, seed=3), copy.generate_batch(5, seed=3, parallel=True)):
            self.assertEqual(a.four_vector("V").to_tuple(), b.four_vector("V").to_tuple())
        # Damaged GenTree JSON (out-of-bounds lab_frame / cyclic children) is rejected cleanly.
        import json

        damaged = json.loads(tree.to_json())
        damaged["lab_frame"] = 99
        with self.assertRaises(RjrValueError):
            GenTree.from_json(json.dumps(damaged))
        cyclic = json.loads(tree.to_json())
        cyclic["frames"][1]["children"] = [1, 2]
        with self.assertRaises(RjrValueError):
            GenTree.from_json(json.dumps(cyclic))

    def test_results(self):
        for _, solve_batch, _ in SOLVERS.values():
            result = solve_batch(*self.jets, *self.leptons, *self.met)
            self.assert_same_results(pickle.loads(pickle.dumps(result)), result)


if __name__ == "__main__":
    unittest.main()
