"""Comprehensive unittest & pytest parity suite for the Python `hep-rjr` package.

Run from `python/`:
  python -m unittest discover -v tests
  # or
  pytest -v tests/test_hep_rjr.py
"""

from __future__ import annotations

import json
import math
import types
import unittest
from collections.abc import Mapping
from pathlib import Path

import numpy as np

import hep_rjr

GOLDEN_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "golden_events.json"


def _has(module: str) -> bool:
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def _load_golden() -> list[dict]:
    with GOLDEN_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["schema"] == "hep-rjr.golden.v1"
    assert len(data["events"]) == 31
    return data["events"]


def _sample_batch_arrays(dtype=np.float64):
    # 4 events:
    # ev 0: 3 jets, 2 leps (valid for t=0 and t=1)
    # ev 1: 0 jets, 2 leps (invalid for t=0, valid for t=1!)
    # ev 2: 2 jets, 1 lep  (valid for t=0, invalid for t=1!)
    # ev 3: 4 jets, 0 leps (valid for t=0, invalid for t=1!)
    jet_offsets = np.array([0, 3, 3, 5, 9], dtype=np.int64)
    jet_pt = np.array([220.0, 65.0, 45.0, 180.0, 50.0, 310.0, 95.0, 42.0, 28.0], dtype=dtype)
    jet_eta = np.array([0.3, -0.8, 0.9, -0.2, 1.1, 0.5, -1.2, 0.4, -0.7], dtype=dtype)
    jet_phi = np.array([0.1, 2.8, -2.5, 0.6, -2.1, 1.2, -1.9, -2.4, 0.9], dtype=dtype)
    jet_m = np.array([12.0, 8.0, 6.0, 14.0, 5.0, 20.0, 10.0, 6.0, 4.0], dtype=dtype)
    jet_btag = np.array(
        [True, False, True, False, True, False, True, False, False], dtype=np.bool_
    )

    lep_offsets = np.array([0, 2, 4, 5, 5], dtype=np.int64)
    lep_pt = np.array([32.0, 24.0, 40.0, 18.0, 27.0], dtype=dtype)
    lep_eta = np.array([-0.4, 0.7, 0.2, -0.5, 0.3], dtype=dtype)
    lep_phi = np.array([2.9, -2.3, -2.6, 2.5, -2.4], dtype=dtype)
    lep_m = np.array([0.10566, 0.10566, 0.000511, 0.10566, 0.10566], dtype=dtype)

    met_pt = np.array([165.0, 210.0, 195.0, 280.0], dtype=dtype)
    met_phi = np.array([-2.9, -2.8, -2.5, -1.9], dtype=dtype)
    return (
        jet_offsets,
        jet_pt,
        jet_eta,
        jet_phi,
        jet_m,
        jet_btag,
        lep_offsets,
        lep_pt,
        lep_eta,
        lep_phi,
        lep_m,
        met_pt,
        met_phi,
    )


class TestValueTypes(unittest.TestCase):
    def test_version_and_value_types(self):
        self.assertIsInstance(hep_rjr.__version__, str)
        self.assertGreater(len(hep_rjr.__version__), 0)

        v = hep_rjr.Vec3(3.0, -4.0, 12.0)
        self.assertEqual(len(v), 3)
        self.assertEqual(tuple(v), (3.0, -4.0, 12.0))
        self.assertEqual(v[0], 3.0)
        self.assertEqual(v[-1], 12.0)
        self.assertTrue(math.isclose(v.mag, 13.0, rel_tol=0.0, abs_tol=1e-15))
        self.assertTrue(math.isclose(v.perp, 5.0, rel_tol=0.0, abs_tol=1e-15))
        self.assertTrue(math.isclose(v.unit().mag, 1.0, rel_tol=0.0, abs_tol=1e-15))
        self.assertEqual(v + (-v), (0.0, 0.0, 0.0))
        self.assertEqual(2.0 * v, (6.0, -8.0, 24.0))

        p = hep_rjr.FourVector.from_pt_eta_phi_m(123.4, -0.75, 1.9, 12.5)
        self.assertEqual(len(p), 4)
        px, py, pz, e = p
        self.assertEqual((px, py, pz, e), p.to_tuple())
        self.assertTrue(math.isclose(p.m, 12.5, abs_tol=1e-12))
        self.assertTrue(math.isclose(p.pt, 123.4, abs_tol=1e-12))
        rest = p.boost(-p.boost_vector())
        self.assertLess(rest.p, 1e-11)
        self.assertTrue(math.isclose(rest.e, 12.5, abs_tol=1e-12))


class TestColumnarBatches(unittest.TestCase):
    def test_t0_batch_f64_f32_rayon_and_single_parity(self):
        (
            j_off,
            j_pt64,
            j_eta64,
            j_phi64,
            j_m64,
            j_btag,
            l_off,
            l_pt64,
            l_eta64,
            l_phi64,
            l_m64,
            m_pt64,
            m_phi64,
        ) = _sample_batch_arrays(np.float64)

        res_par = hep_rjr.jets_leps_isr_batch(
            j_off,
            j_pt64,
            j_eta64,
            j_phi64,
            j_m64,
            l_off,
            l_pt64,
            l_eta64,
            l_phi64,
            l_m64,
            m_pt64,
            m_phi64,
            jet_is_btag=j_btag,
            parallel=True,
        )
        res_seq = hep_rjr.jets_leps_isr_batch(
            j_off,
            j_pt64,
            j_eta64,
            j_phi64,
            j_m64,
            l_off,
            l_pt64,
            l_eta64,
            l_phi64,
            l_m64,
            m_pt64,
            m_phi64,
            jet_is_btag=j_btag,
            parallel=False,
        )
        res_high = hep_rjr.jets_leps_isr(
            (j_off, j_pt64, j_eta64, j_phi64, j_m64),
            (l_off, l_pt64, l_eta64, l_phi64, l_m64),
            m_pt64,
            m_phi64,
            jet_is_btag=j_btag,
            parallel=True,
        )

        self.assertEqual(list(res_par.valid), [True, False, True, True])
        self.assertTrue(np.isnan(res_par.pt_isr[1]))
        self.assertTrue(np.isnan(res_par.r_isr[1]))
        self.assertEqual(res_par.n_jet_isr[1], 0)
        self.assertEqual(res_par.n_jet_s[1], 0)
        self.assertEqual(res_par.n_bjet_isr[1], 0)

        # Bit-for-bit Rayon vs sequential vs high-level parity
        for field in res_par._fields:
            a = getattr(res_par, field)
            b = getattr(res_seq, field)
            c = getattr(res_high, field)
            if isinstance(a, tuple):
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])
                np.testing.assert_array_equal(a[0], c[0])
                np.testing.assert_array_equal(a[1], c[1])
            else:
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(a, c)

        # Single-event parity for every valid event
        for ev in range(4):
            if not res_par.valid[ev]:
                continue
            js, je = int(j_off[ev]), int(j_off[ev + 1])
            ls, le = int(l_off[ev]), int(l_off[ev + 1])
            jets = list(zip(j_pt64[js:je], j_eta64[js:je], j_phi64[js:je], j_m64[js:je]))
            leps = list(zip(l_pt64[ls:le], l_eta64[ls:le], l_phi64[ls:le], l_m64[ls:le]))
            single = hep_rjr.jets_leps_isr_event(
                jets,
                leps,
                (float(m_pt64[ev]), float(m_phi64[ev])),
                jet_is_btag=j_btag[js:je],
            )
            self.assertEqual(res_par.pt_isr[ev], single.pt_isr)
            self.assertEqual(res_par.r_isr[ev], single.r_isr)
            self.assertEqual(res_par.m_perp[ev], single.m_perp)
            self.assertEqual(res_par.gamma_t[ev], single.gamma_t)
            self.assertEqual(res_par.lephad_e_ratio[ev], single.lephad_e_ratio)
            self.assertEqual(bool(res_par.b_side_is_a[ev]), single.b_side_is_a)
            self.assertEqual(bool(res_par.lead_sjet_pt45[ev]), single.lead_sjet_pt45)
            self.assertEqual(int(res_par.n_bjet_isr[ev]), single.n_bjet_isr)
            self.assertEqual(int(res_par.n_bjet_s[ev]), single.n_bjet_s)
            self.assertEqual(int(res_par.n_bjet_a[ev]), single.n_bjet_a)
            self.assertEqual(int(res_par.n_bjet_b[ev]), single.n_bjet_b)
            self.assertEqual(
                int(res_par.n_bjet_isr[ev] + res_par.n_bjet_s[ev]),
                int(np.sum(j_btag[js:je])),
            )

            off_isr, val_isr = res_par.index_jet_isr
            self.assertEqual(list(val_isr[off_isr[ev] : off_isr[ev + 1]]), single.index_jet_isr)

        # Zero-copy float32 must be bit-identical to upfront astype(float64)!
        (
            j_off32,
            j_pt32,
            j_eta32,
            j_phi32,
            j_m32,
            j_btag32,
            l_off32,
            l_pt32,
            l_eta32,
            l_phi32,
            l_m32,
            m_pt32,
            m_phi32,
        ) = _sample_batch_arrays(np.float32)

        res_f32 = hep_rjr.jets_leps_isr_batch(
            j_off32.astype(np.int32),
            j_pt32,
            j_eta32,
            j_phi32,
            j_m32,
            l_off32.astype(np.uint64),
            l_pt32,
            l_eta32,
            l_phi32,
            l_m32,
            m_pt32,
            m_phi32,
            jet_is_btag=j_btag32,
            parallel=True,
        )
        res_f32_widened = hep_rjr.jets_leps_isr_batch(
            j_off32,
            j_pt32.astype(np.float64),
            j_eta32.astype(np.float64),
            j_phi32.astype(np.float64),
            j_m32.astype(np.float64),
            l_off32,
            l_pt32.astype(np.float64),
            l_eta32.astype(np.float64),
            l_phi32.astype(np.float64),
            l_m32.astype(np.float64),
            m_pt32.astype(np.float64),
            m_phi32.astype(np.float64),
            jet_is_btag=j_btag32,
            parallel=True,
        )
        for field in res_f32._fields:
            a = getattr(res_f32, field)
            b = getattr(res_f32_widened, field)
            if isinstance(a, tuple):
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])
            else:
                np.testing.assert_array_equal(a, b)

    def test_t1_leps_isr_batch_and_single_parity(self):
        (
            j_off,
            j_pt,
            j_eta,
            j_phi,
            j_m,
            _,
            l_off,
            l_pt,
            l_eta,
            l_phi,
            l_m,
            m_pt,
            m_phi,
        ) = _sample_batch_arrays(np.float64)

        res_par = hep_rjr.leps_isr_batch(
            j_off,
            j_pt,
            j_eta,
            j_phi,
            j_m,
            l_off,
            l_pt,
            l_eta,
            l_phi,
            l_m,
            m_pt,
            m_phi,
            parallel=True,
        )
        res_seq = hep_rjr.leps_isr_batch(
            j_off,
            j_pt,
            j_eta,
            j_phi,
            j_m,
            l_off,
            l_pt,
            l_eta,
            l_phi,
            l_m,
            m_pt,
            m_phi,
            parallel=False,
        )

        # Event 0 has 3 jets + 2 leptons (valid); event 1 has 0 jets + 2 leptons (invalid:
        # Leps_ISR requires at least 1 ISR jet); events 2 & 3 have <2 leptons (invalid).
        self.assertEqual(list(res_par.valid), [True, False, False, False])
        self.assertTrue(
            np.isnan(res_par.pt_isr[1])
            and np.isnan(res_par.pt_isr[2])
            and np.isnan(res_par.pt_isr[3])
        )

        for field in res_par._fields:
            a = getattr(res_par, field)
            b = getattr(res_seq, field)
            if isinstance(a, tuple):
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])
            else:
                np.testing.assert_array_equal(a, b)

        for ev in (0,):
            js, je = int(j_off[ev]), int(j_off[ev + 1])
            ls, le = int(l_off[ev]), int(l_off[ev + 1])
            jets = list(zip(j_pt[js:je], j_eta[js:je], j_phi[js:je], j_m[js:je]))
            leps = list(zip(l_pt[ls:le], l_eta[ls:le], l_phi[ls:le], l_m[ls:le]))
            single = hep_rjr.leps_isr_event(jets, leps, (float(m_pt[ev]), float(m_phi[ev])))
            self.assertEqual(res_par.pt_isr[ev], single.pt_isr)
            self.assertEqual(res_par.r_isr[ev], single.r_isr)
            self.assertEqual(res_par.m_perp[ev], single.m_perp)
            self.assertEqual(res_par.m_pa[ev], single.m_pa)
            self.assertEqual(res_par.m_va[ev], single.m_va)
            self.assertEqual(int(res_par.n_lep_a[ev]), single.n_lep_a)
            off_a, val_a = res_par.index_lep_a
            self.assertEqual(list(val_a[off_a[ev] : off_a[ev + 1]]), single.index_lep_a)

        # Single-event Leps_ISR rejects 0-jet events with RjrValueError
        ls1, le1 = int(l_off[1]), int(l_off[1 + 1])
        leps1 = list(zip(l_pt[ls1:le1], l_eta[ls1:le1], l_phi[ls1:le1], l_m[ls1:le1]))
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.leps_isr_event([], leps1, (float(m_pt[1]), float(m_phi[1])))

        # Empty jets=None in high-level leps_isr marks all rows invalid (0 jets)
        res_no_jets = hep_rjr.leps_isr(
            None,
            (l_off, l_pt, l_eta, l_phi, l_m),
            (m_pt, m_phi),
        )
        self.assertEqual(list(res_no_jets.valid), [False, False, False, False])
        self.assertTrue(np.all(np.isnan(res_no_jets.m_perp)))

    def test_empty_batch_and_zero_leptons_and_strided(self):
        empty_off = np.array([0], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        res0 = hep_rjr.jets_leps_isr_batch(
            empty_off,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_off,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
            empty_f,
        )
        self.assertEqual(len(res0.valid), 0)
        self.assertEqual(len(res0.index_jet_isr[0]), 1)
        self.assertEqual(res0.index_jet_isr[0][0], 0)

        # leptons=None & strided inputs
        j_off = np.array([0, 2], dtype=np.int64)
        pt_strided = np.array([200.0, 999.0, 80.0, 999.0], dtype=np.float64)[::2]
        eta_strided = np.array([0.2, 0.0, -0.5, 0.0], dtype=np.float64)[::2]
        phi_strided = np.array([0.1, 0.0, 2.7, 0.0], dtype=np.float64)[::2]
        m_strided = np.array([10.0, 0.0, 8.0, 0.0], dtype=np.float64)[::2]
        res = hep_rjr.jets_leps_isr(
            (j_off, pt_strided, eta_strided, phi_strided, m_strided),
            None,
            np.array([150.0]),
            np.array([-2.9]),
        )
        self.assertTrue(bool(res.valid[0]))
        self.assertEqual(int(res.n_lep_s[0]), 0)
        self.assertEqual(float(res.lephad_e_ratio[0]), 0.0)


class TestOptionalEcosystemInterop(unittest.TestCase):
    @unittest.skipUnless(_has("awkward"), "awkward is not installed")
    def test_awkward_interop(self):
        import awkward as ak

        (
            j_off,
            j_pt,
            j_eta,
            j_phi,
            j_m,
            j_btag,
            l_off,
            l_pt,
            l_eta,
            l_phi,
            l_m,
            m_pt,
            m_phi,
        ) = _sample_batch_arrays(np.float32)

        jets_ak = ak.zip(
            {
                "pt": hep_rjr.to_awkward(j_off, j_pt),
                "eta": hep_rjr.to_awkward(j_off, j_eta),
                "phi": hep_rjr.to_awkward(j_off, j_phi),
                "mass": hep_rjr.to_awkward(j_off, j_m),
            }
        )
        leps_ak = ak.zip(
            {
                "pt": hep_rjr.to_awkward(l_off, l_pt),
                "eta": hep_rjr.to_awkward(l_off, l_eta),
                "phi": hep_rjr.to_awkward(l_off, l_phi),
                "mass": hep_rjr.to_awkward(l_off, l_m),
            }
        )
        btag_ak = hep_rjr.to_awkward(j_off, j_btag)
        met_ak = ak.zip({"pt": ak.Array(m_pt), "phi": ak.Array(m_phi)})

        res_ak = hep_rjr.jets_leps_isr(jets_ak, leps_ak, met_ak, jet_is_btag=btag_ak)
        res_np = hep_rjr.jets_leps_isr_batch(
            j_off, j_pt, j_eta, j_phi, j_m, l_off, l_pt, l_eta, l_phi, l_m, m_pt, m_phi, j_btag
        )

        self.assertIsInstance(res_ak.pt_isr, ak.Array)
        self.assertIsInstance(res_ak.index_jet_isr, ak.Array)
        np.testing.assert_array_equal(ak.to_numpy(res_ak.pt_isr), res_np.pt_isr)
        np.testing.assert_array_equal(ak.to_numpy(res_ak.n_bjet_isr), res_np.n_bjet_isr)

        # Jagged index arrays directly index the Awkward jet collection!
        isr_jets = jets_ak[res_ak.index_jet_isr]
        self.assertEqual([len(row) for row in isr_jets], list(res_np.n_jet_isr))

        # Sliced Awkward arrays (offsets[0] > 0)
        res_slice = hep_rjr.jets_leps_isr(
            jets_ak[1:], leps_ak[1:], met_ak[1:], jet_is_btag=btag_ak[1:]
        )
        np.testing.assert_array_equal(ak.to_numpy(res_slice.valid), res_np.valid[1:])
        np.testing.assert_array_equal(ak.to_numpy(res_slice.pt_isr), res_np.pt_isr[1:])
        np.testing.assert_array_equal(ak.to_numpy(res_slice.n_bjet_s), res_np.n_bjet_s[1:])

        # Empty Awkward lepton array (EmptyArray content)
        empty_leps = ak.Array([[], [], [], []])
        res_empty_lep = hep_rjr.jets_leps_isr(jets_ak, empty_leps, m_pt, m_phi)
        self.assertTrue(bool(ak.all(res_empty_lep.n_lep_s == 0)))

        # t=1 Leps_ISR with Awkward (event 0 valid, event 1 has 0 jets -> invalid)
        res_t1 = hep_rjr.leps_isr(jets_ak, leps_ak, met_ak)
        self.assertIsInstance(res_t1.index_lep_a, ak.Array)
        self.assertEqual(list(ak.to_numpy(res_t1.valid)), [True, False, False, False])

    @unittest.skipUnless(_has("awkward"), "awkward is not installed")
    def test_single_event_awkward_records(self):
        import awkward as ak

        (
            j_off,
            j_pt,
            j_eta,
            j_phi,
            j_m,
            j_btag,
            l_off,
            l_pt,
            l_eta,
            l_phi,
            l_m,
            m_pt,
            m_phi,
        ) = _sample_batch_arrays(np.float32)

        events = ak.zip(
            {
                "Jet": ak.zip(
                    {
                        "pt": hep_rjr.to_awkward(j_off, j_pt),
                        "eta": hep_rjr.to_awkward(j_off, j_eta),
                        "phi": hep_rjr.to_awkward(j_off, j_phi),
                        "mass": hep_rjr.to_awkward(j_off, j_m),
                    }
                ),
                "Lepton": ak.zip(
                    {
                        "pt": hep_rjr.to_awkward(l_off, l_pt),
                        "eta": hep_rjr.to_awkward(l_off, l_eta),
                        "phi": hep_rjr.to_awkward(l_off, l_phi),
                        "mass": hep_rjr.to_awkward(l_off, l_m),
                    }
                ),
                "PuppiMET": ak.zip({"pt": ak.Array(m_pt), "phi": ak.Array(m_phi)}),
                "JetBtag": hep_rjr.to_awkward(j_off, j_btag),
            },
            depth_limit=1,
        )

        # Event 0: 3 jets, 2 leps (float32 Awkward single-event slices!)
        ev0 = events[0]
        ref_t0 = hep_rjr.jets_leps_isr_event(
            [(float(j.pt), float(j.eta), float(j.phi), float(j.mass)) for j in ev0.Jet],
            [(float(l.pt), float(l.eta), float(l.phi), float(l.mass)) for l in ev0.Lepton],
            (float(ev0.PuppiMET.pt), float(ev0.PuppiMET.phi)),
            jet_is_btag=[bool(b) for b in ev0.JetBtag],
        )
        got_t0 = hep_rjr.jets_leps_isr_event(
            ev0.Jet, ev0.Lepton, ev0.PuppiMET, jet_is_btag=ev0.JetBtag
        )
        self.assertEqual(got_t0, ref_t0)

        # List of individual Awkward Record elements also works via attribute extraction!
        got_records = hep_rjr.jets_leps_isr_event(
            [ev0.Jet[i] for i in range(len(ev0.Jet))],
            [ev0.Lepton[i] for i in range(len(ev0.Lepton))],
            ev0.PuppiMET,
            jet_is_btag=ev0.JetBtag,
        )
        self.assertEqual(got_records, ref_t0)

        # t=1, trace, override, and general LabTree all accept single-event Awkward slices!
        got_t1 = hep_rjr.leps_isr_event(ev0.Jet, ev0.Lepton, ev0.PuppiMET)
        ref_t1 = hep_rjr.leps_isr_event(
            [(float(j.pt), float(j.eta), float(j.phi), float(j.mass)) for j in ev0.Jet],
            [(float(l.pt), float(l.eta), float(l.phi), float(l.mass)) for l in ev0.Lepton],
            (float(ev0.PuppiMET.pt), float(ev0.PuppiMET.phi)),
        )
        self.assertEqual(got_t1, ref_t1)

        tr = hep_rjr.trace_jets_leps_isr(
            ev0.Jet, ev0.Lepton, ev0.PuppiMET, jet_is_btag=ev0.JetBtag
        )
        self.assertEqual(tr.observables(), ref_t0)
        ov = hep_rjr.override_jets_leps_isr(
            ev0.Jet, ev0.Lepton, ev0.PuppiMET, 1, 0, 0, jet_is_btag=ev0.JetBtag
        )
        self.assertEqual(ov.observables(), tr.override(1, 0, 0).observables())

        solved = hep_rjr.LabTree.jets_leps_isr().analyze(
            combinatoric={"COMB_J": ev0.Jet, "COMB_L": ev0.Lepton},
            invisible_met={"INV": ev0.PuppiMET},
        )
        self.assertEqual(solved.mass("S"), ref_t0.m_s)

        # Event 3: 4 jets, 0 leptons (empty Awkward slice + plain empty ak.Array([]))
        ev3 = events[3]
        got_ev3 = hep_rjr.jets_leps_isr_event(
            ev3.Jet, ev3.Lepton, ev3.PuppiMET, jet_is_btag=ev3.JetBtag
        )
        got_ev3_empty = hep_rjr.jets_leps_isr_event(
            ev3.Jet, ak.Array([]), ev3.PuppiMET, jet_is_btag=ev3.JetBtag
        )
        self.assertEqual(got_ev3, got_ev3_empty)
        self.assertEqual(got_ev3.n_lep_s, 0)
        self.assertEqual(got_ev3.lephad_e_ratio, 0.0)

    @unittest.skipUnless(_has("pyarrow"), "pyarrow is not installed")
    def test_pyarrow_interop(self):
        import pyarrow as pa

        (
            j_off,
            j_pt,
            j_eta,
            j_phi,
            j_m,
            j_btag,
            l_off,
            l_pt,
            l_eta,
            l_phi,
            l_m,
            m_pt,
            m_phi,
        ) = _sample_batch_arrays(np.float64)

        jets_pa = pa.LargeListArray.from_arrays(
            j_off,
            pa.StructArray.from_arrays(
                [pa.array(j_pt), pa.array(j_eta), pa.array(j_phi), pa.array(j_m)],
                names=["pt", "eta", "phi", "mass"],
            ),
        )
        leps_pa = (
            hep_rjr.to_arrow(l_off, l_pt),
            hep_rjr.to_arrow(l_off, l_eta),
            hep_rjr.to_arrow(l_off, l_phi),
            hep_rjr.to_arrow(l_off, l_m),
        )
        btag_pa = hep_rjr.to_arrow(j_off, j_btag)
        met_pa = pa.StructArray.from_arrays(
            [pa.array(m_pt), pa.array(m_phi)], names=["pt", "phi"]
        )

        res_pa = hep_rjr.jets_leps_isr(jets_pa, leps_pa, met_pa, jet_is_btag=btag_pa)
        res_np = hep_rjr.jets_leps_isr_batch(
            j_off, j_pt, j_eta, j_phi, j_m, l_off, l_pt, l_eta, l_phi, l_m, m_pt, m_phi, j_btag
        )

        self.assertIsInstance(res_pa.pt_isr, pa.Array)
        self.assertIsInstance(res_pa.index_jet_isr, pa.LargeListArray)
        np.testing.assert_array_equal(
            res_pa.pt_isr.to_numpy(zero_copy_only=False), res_np.pt_isr
        )
        np.testing.assert_array_equal(
            res_pa.n_bjet_isr.to_numpy(zero_copy_only=False), res_np.n_bjet_isr
        )


class TestTraceAndOverride(unittest.TestCase):
    def test_trace_and_override_jets_leps_isr(self):
        jets = [
            (220.0, 0.3, 0.1, 12.0),
            (75.0, -0.8, 2.8, 8.0),
            (55.0, 0.9, -2.5, 6.0),
            (35.0, -0.4, 2.2, 5.0),
        ]
        leps = [
            (32.0, -0.4, 2.9, 0.10566),
            (24.0, 0.7, -2.3, 0.10566),
        ]
        met = (165.0, -2.9)

        ev = hep_rjr.jets_leps_isr_event(jets, leps, met, jet_is_btag=[True, False, True, False])
        trace = hep_rjr.trace_jets_leps_isr(
            jets,
            leps,
            met,
            jet_is_btag=[True, False, True, False],
            include_inner_trials=True,
        )

        self.assertEqual(trace.schema, "hep-rjr.trace.v1")
        self.assertEqual(trace.n_outer_candidates, (1 << len(jets)) - 1)
        self.assertFalse(trace.is_overridden)
        self.assertIn(trace.split_branch, ("BranchA", "BranchB", "BranchC"))
        self.assertEqual(trace.observables(), ev)

        # JSON & dict round-trip
        raw_json = trace.to_json(pretty=False)
        pretty_json = trace.to_json(pretty=True)
        self.assertIn("\n", pretty_json)
        d = trace.to_dict()
        self.assertEqual(d, json.loads(raw_json))
        self.assertEqual(d["schema"], "hep-rjr.trace.v1")
        self.assertEqual(d["phase1_search"]["total_isr_candidates"], 15)

        # Winner candidate properties
        winner = trace.winner_candidate()
        self.assertTrue(winner["is_winner"])
        self.assertEqual(winner["rank"], 0)
        self.assertEqual(winner["delta_outer_from_winner"], 0.0)
        self.assertIsNotNone(winner["inner_trials"])

        # Truncated candidate list via max_outer_candidates
        tr_trunc = hep_rjr.trace_jets_leps_isr(jets, leps, met, max_outer_candidates=3)
        self.assertEqual(tr_trunc.n_outer_candidates, 15)
        self.assertEqual(len(tr_trunc.candidates()), 3)

        # Frame tree LCA queries by name and by int ID
        names = trace.node_names()
        self.assertEqual(names[:6], ["LAB", "CM", "S", "ISR", "X2a", "X2b"])
        s_in_s = trace.four_vector_in("S", "S")
        self.assertLess(s_in_s.p, 1e-11)
        self.assertEqual(trace.four_vector_in(2, 2), s_in_s)

        # Head-to-tail conservation: X2a + X2b == S in S rest frame
        x2a_s = trace.four_vector_in("X2a", "S")
        x2b_s = trace.four_vector_in("X2b", "S")
        sum_x2 = x2a_s + x2b_s
        self.assertLess((sum_x2.vect() - s_in_s.vect()).mag, 1e-10)
        self.assertLess(abs(sum_x2.e - s_in_s.e), 1e-10)

        # CM conservation: S + ISR has ~0 spatial momentum in CM
        s_cm = trace.four_vector_in("S", "CM")
        isr_cm = trace.four_vector_in("ISR", "CM")
        self.assertLess((s_cm.vect() + isr_cm.vect()).mag, 1e-9)

        # Candidate override to runner-up outer candidate
        cands = trace.candidates()
        runner_up = next(c for c in cands if not c["is_winner"])
        self.assertGreaterEqual(runner_up["outer_metric"], winner["outer_metric"])
        ov = hep_rjr.override_jets_leps_isr(
            jets,
            leps,
            met,
            isr_mask=runner_up["isr_mask"],
            lep_mask=runner_up["best_lep_mask"],
            sjet_mask=runner_up["best_sjet_mask"],
        )
        self.assertTrue(ov.is_overridden)
        self.assertEqual(ov.winner_masks, trace.winner_masks)
        self.assertEqual(
            ov.selected_masks,
            (
                runner_up["isr_mask"],
                runner_up["best_lep_mask"],
                runner_up["best_sjet_mask"],
            ),
        )
        self.assertNotEqual(ov.selected_masks, ov.winner_masks)
        self.assertNotEqual(ov.observables().pt_isr, ev.pt_isr)

        # Invalid override (0 jets in ISR: all bits = 1) raises ValueError
        with self.assertRaises(ValueError):
            hep_rjr.override_jets_leps_isr(jets, leps, met, isr_mask=15, lep_mask=0, sjet_mask=0)

    def test_trace_interactive_select_override_edge_boost_summary_and_to_dict(self):
        jets = [
            (220.0, 0.3, 0.1, 12.0),
            (75.0, -0.8, 2.8, 8.0),
            (55.0, 0.9, -2.5, 6.0),
            (35.0, -0.4, 2.2, 5.0),
        ]
        leps = [
            (32.0, -0.4, 2.9, 0.10566),
            (24.0, 0.7, -2.3, 0.10566),
        ]
        met = (165.0, -2.9)
        btags = [True, False, True, False]

        ev = hep_rjr.jets_leps_isr_event(jets, leps, met, jet_is_btag=btags)
        ev_dict = ev.to_dict()
        self.assertEqual(ev_dict, json.loads(ev.to_json()))
        self.assertEqual(ev_dict["pt_isr"], ev.pt_isr)
        self.assertEqual(ev_dict["lephad_e_ratio"], ev.lephad_e_ratio)
        self.assertEqual(ev_dict["n_bjet_isr"], ev.n_bjet_isr)

        ev1 = hep_rjr.leps_isr_event(jets, leps, met)
        ev1_dict = ev1.to_dict()
        self.assertEqual(ev1_dict, json.loads(ev1.to_json()))
        self.assertEqual(ev1_dict["pt_isr"], ev1.pt_isr)
        self.assertEqual(ev1_dict["m_perp"], ev1.m_perp)

        trace = hep_rjr.trace_jets_leps_isr(jets, leps, met, jet_is_btag=btags)
        cands = trace.candidates()

        # select_candidate(0) == winner
        sel0 = trace.select_candidate(0)
        self.assertEqual(sel0.observables(), trace.observables())
        self.assertEqual(sel0.selected_masks, trace.winner_masks)
        self.assertEqual(sel0.observables().n_bjet_isr, ev.n_bjet_isr)

        # select_candidate(1) == runner-up
        sel1 = trace.select_candidate(1, include_inner_trials=True)
        self.assertTrue(sel1.is_overridden)
        self.assertEqual(sel1.winner_masks, trace.winner_masks)
        self.assertEqual(
            sel1.selected_masks,
            (cands[1]["isr_mask"], cands[1]["best_lep_mask"], cands[1]["best_sjet_mask"]),
        )
        self.assertGreaterEqual(cands[1]["outer_metric"], cands[0]["outer_metric"])
        self.assertNotEqual(sel1.observables().pt_isr, trace.observables().pt_isr)
        self.assertEqual(
            sel1.observables().n_bjet_isr + sel1.observables().n_bjet_s,
            sum(btags),
        )

        # Out-of-range rank raises IndexError
        with self.assertRaises(IndexError):
            trace.select_candidate(-1)
        with self.assertRaises(IndexError):
            trace.select_candidate(trace.n_outer_candidates)

        # trace.override(...) matches standalone override_jets_leps_isr(...)
        ov_method = trace.override(
            cands[1]["isr_mask"], cands[1]["best_lep_mask"], cands[1]["best_sjet_mask"]
        )
        ov_fn = hep_rjr.override_jets_leps_isr(
            jets,
            leps,
            met,
            cands[1]["isr_mask"],
            cands[1]["best_lep_mask"],
            cands[1]["best_sjet_mask"],
            jet_is_btag=btags,
        )
        self.assertEqual(ov_method.observables(), ov_fn.observables())

        # edge_boost matches LabTree.jets_leps_isr() and satisfies gamma = 1/sqrt(1 - beta^2)
        beta_s, gamma_s = trace.edge_boost("S")
        self.assertEqual(trace.edge_boost(2), (beta_s, gamma_s))
        self.assertGreaterEqual(gamma_s, 1.0)
        self.assertLess(abs(gamma_s - 1.0 / math.sqrt(1.0 - beta_s.mag2)), 1e-12)
        solved = hep_rjr.LabTree.jets_leps_isr().analyze(
            combinatoric={"COMB_J": jets, "COMB_L": leps},
            invisible_met={"INV": met},
        )
        self.assertEqual(solved.edge_boost("S"), (beta_s, gamma_s))

        # Human-readable summary()
        summ = trace.summary()
        for token in (
            "hep-rjr.trace.v1",
            "Phase 0",
            "Phase 1",
            "Phase 2",
            "Phase 3",
            "Phase 4",
            "PTISR=",
            "RISR=",
            "Mperp=",
            "gammaT=",
            "lephad_E_ratio=",
        ):
            self.assertIn(token, summ)
        self.assertNotIn("OVERRIDDEN", summ)
        self.assertIn("OVERRIDDEN", sel1.summary())

    def test_attribute_objects_and_columnar_dicts_in_single_event_apis(self):
        jets_tup = [
            (220.0, 0.3, 0.1, 12.0),
            (65.0, -0.8, 2.8, 8.0),
            (45.0, 0.9, -2.5, 6.0),
        ]
        leps_tup = [(32.0, -0.4, 2.9, 0.10566), (24.0, 0.7, -2.3, 0.10566)]
        met_tup = (165.0, -2.9)

        ref_t0 = hep_rjr.jets_leps_isr_event(jets_tup, leps_tup, met_tup)
        ref_t1 = hep_rjr.leps_isr_event(jets_tup, leps_tup, met_tup)

        # Python attribute objects (SimpleNamespace)
        jets_ns = [
            types.SimpleNamespace(pt=pt, eta=eta, phi=phi, mass=m)
            for pt, eta, phi, m in jets_tup
        ]
        leps_ns = [
            types.SimpleNamespace(pt=pt, eta=eta, phi=phi, m=m)
            for pt, eta, phi, m in leps_tup
        ]
        met_ns = types.SimpleNamespace(pt=met_tup[0], phi=met_tup[1])

        self.assertEqual(hep_rjr.jets_leps_isr_event(jets_ns, leps_ns, met_ns), ref_t0)
        self.assertEqual(hep_rjr.leps_isr_event(jets_ns, leps_ns, met_ns), ref_t1)
        self.assertEqual(
            hep_rjr.trace_jets_leps_isr(jets_ns, leps_ns, met_ns).observables(), ref_t0
        )
        self.assertEqual(
            hep_rjr.override_jets_leps_isr(jets_ns, leps_ns, met_ns, 1, 0, 0).observables(),
            hep_rjr.override_jets_leps_isr(jets_tup, leps_tup, met_tup, 1, 0, 0).observables(),
        )

        # Dict of 1D arrays & columnar SimpleNamespace
        jets_dict = {
            "pt": np.array([j[0] for j in jets_tup], dtype=np.float64),
            "eta": np.array([j[1] for j in jets_tup], dtype=np.float64),
            "phi": np.array([j[2] for j in jets_tup], dtype=np.float64),
            "mass": np.array([j[3] for j in jets_tup], dtype=np.float64),
        }
        leps_col_ns = types.SimpleNamespace(
            pt=[l[0] for l in leps_tup],
            eta=[l[1] for l in leps_tup],
            phi=[l[2] for l in leps_tup],
            mass=[l[3] for l in leps_tup],
        )
        self.assertEqual(hep_rjr.jets_leps_isr_event(jets_dict, leps_col_ns, met_ns), ref_t0)

        # Cartesian attribute objects
        jets_fv = [hep_rjr.FourVector.from_pt_eta_phi_m(*j) for j in jets_tup]
        leps_fv = [hep_rjr.FourVector.from_pt_eta_phi_m(*l) for l in leps_tup]
        met_v3 = hep_rjr.Vec3.from_pt_phi(*met_tup)
        jets_cart_ns = [
            types.SimpleNamespace(px=v.px, py=v.py, pz=v.pz, e=v.e) for v in jets_fv
        ]
        leps_cart_ns = [
            types.SimpleNamespace(px=v.px, py=v.py, pz=v.pz, e=v.e) for v in leps_fv
        ]
        met_cart_ns = types.SimpleNamespace(px=met_v3.x, py=met_v3.y)
        self.assertEqual(
            hep_rjr.jets_leps_isr_event(
                jets_cart_ns, leps_cart_ns, met_cart_ns, cartesian=True
            ),
            ref_t0,
        )


class TestComposableEngine(unittest.TestCase):
    def test_engine_contraboost_inv_jigsaw(self):
        b = hep_rjr.TreeBuilder("LAB")
        x = b.add_decay_frame("X", b.lab_frame)
        xa = b.add_decay_frame("Xa", x)
        xb = b.add_decay_frame("Xb", x)
        va = b.add_visible_frame("Va", xa)
        vb = b.add_visible_frame("Vb", xb)
        ia = b.add_invisible_frame("Ia", xa)
        ib = b.add_invisible_frame("Ib", xb)
        b.set_invisible_min_mass(ia, 10.0)
        b.set_invisible_min_mass(ib, 10.0)

        inv = b.add_invisible_group("INV")
        b.add_frame_to_group(inv, ia)
        b.add_frame_to_group(inv, ib)
        b.add_set_mass_inv_jigsaw("InvM", inv)
        eta = b.add_set_rapidity_inv_jigsaw("InvEta", inv)
        b.add_inv_visible_frame(eta, x, 0)
        cb = b.add_contra_boost_inv_jigsaw("CB", inv)
        b.add_inv_visible_frame(cb, va, 0)
        b.add_inv_visible_frame(cb, vb, 1)
        b.add_inv_invisible_frame(cb, ia, 0)
        b.add_inv_invisible_frame(cb, ib, 1)

        tree = b.build()
        self.assertEqual(tree.execution_order_names(), ["InvM", "InvEta", "CB"])

        solved, trace = tree.analyze_traced(
            visible={
                va: hep_rjr.FourVector.from_pt_eta_phi_m(90.0, 0.4, 0.3, 25.0),
                vb: hep_rjr.FourVector.from_pt_eta_phi_m(85.0, -0.5, -2.4, 30.0),
            },
            invisible_met={inv: hep_rjr.Vec3(-50.0, 40.0, 0.0)},
        )

        m_xa = solved.mass("Xa")
        m_xb = solved.mass("Xb")
        self.assertLess(abs(m_xa - m_xb), 1e-7)

        pia = solved.four_vector("Ia")
        pib = solved.four_vector("Ib")
        self.assertLess(abs((pia + pib).px - (-50.0)), 1e-8)
        self.assertLess(abs((pia + pib).py - 40.0), 1e-8)
        self.assertGreaterEqual(pia.m, 10.0 - 1e-8)
        self.assertGreaterEqual(pib.m, 10.0 - 1e-8)

        beta_xa, gamma_xa = solved.edge_boost("Xa")
        self.assertGreaterEqual(gamma_xa, 1.0)
        self.assertLess(abs(gamma_xa - 1.0 / math.sqrt(1.0 - beta_xa.mag2)), 1e-12)

        cos_x = solved.cos_decay_angle("X")
        self.assertGreaterEqual(cos_x, -1.0 - 1e-12)
        self.assertLessEqual(cos_x, 1.0 + 1e-12)

        xa_in_xa = solved.four_vector_in("Xa", "Xa")
        self.assertLess(xa_in_xa.p, 1e-10)
        self.assertLess(abs(xa_in_xa.e - m_xa), 1e-10)

        tr_dict = trace.to_dict()
        self.assertEqual(tr_dict, json.loads(trace.to_json()))
        self.assertTrue(any(j["branch"] == "ContraBoost" for j in tr_dict["invisible_jigsaws"]))

    def test_engine_three_body_min_masses_sq_inv_and_min_masses_comb_self_assembling(self):
        # 1. 3-body MinMassesSqInvJigsaw
        b3 = hep_rjr.TreeBuilder("LAB")
        s = b3.add_decay_frame("S", "LAB")
        vis_ids = []
        inv_ids = []
        for k, min_m in enumerate((10.0, 15.0, 20.0)):
            d = b3.add_decay_frame(f"D{k}", s)
            v = b3.add_visible_frame(f"V{k}", d)
            i = b3.add_invisible_frame(f"I{k}", d)
            b3.set_invisible_min_mass(i, min_m)
            vis_ids.append(v)
            inv_ids.append(i)
        inv = b3.add_invisible_group("INV")
        for i in inv_ids:
            b3.add_frame_to_group(inv, i)
        b3.add_set_mass_inv_jigsaw("InvM", inv)
        eta = b3.add_set_rapidity_inv_jigsaw("InvEta", inv)
        b3.add_inv_visible_frame(eta, s, 0)
        sp = b3.add_min_masses_sq_inv_jigsaw("InvSplit3", inv, n_pairs=3)
        for k in range(3):
            b3.add_inv_visible_frame(sp, vis_ids[k], k)
            b3.add_inv_invisible_frame(sp, inv_ids[k], k)

        tree3 = b3.build()
        solved3, tr3 = tree3.analyze_traced(
            visible={
                "V0": (80.0, 0.8, 0.2, 5.0),
                "V1": (70.0, -0.6, 2.3, 4.0),
                "V2": (60.0, 0.3, -1.9, 6.0),
            },
            invisible_met={"INV": hep_rjr.Vec3(-45.0, 35.0, 0.0)},
        )
        self.assertLess(abs(solved3.mass("I0") - 10.0), 1e-8)
        self.assertLess(abs(solved3.mass("I1") - 15.0), 1e-8)
        self.assertLess(abs(solved3.mass("I2") - 20.0), 1e-8)
        sum_i = (
            solved3.four_vector("I0") + solved3.four_vector("I1") + solved3.four_vector("I2")
        )
        self.assertLess(abs(sum_i.px - (-45.0)), 1e-8)
        self.assertLess(abs(sum_i.py - 35.0), 1e-8)
        self.assertTrue(
            any(j["branch"] == "MinMassesSqMultiBody" for j in tr3.to_dict()["invisible_jigsaws"])
        )

        # 2. MinMassesCombJigsaw + SelfAssemblingFrame
        bh = hep_rjr.TreeBuilder("LAB")
        cm = bh.add_decay_frame("CM", "LAB")
        sa = bh.add_self_assembling_frame("Sa", cm)
        sb = bh.add_self_assembling_frame("Sb", cm)
        ja = bh.add_visible_frame("Ja", sa)
        jb = bh.add_visible_frame("Jb", sb)
        g = bh.add_combinatoric_group("JETS")
        bh.add_frame_to_group(g, ja)
        bh.set_min_elements(g, ja, 1, exclusive=False)
        bh.add_frame_to_group(g, jb)
        bh.set_min_elements(g, jb, 1, exclusive=False)
        mmc = bh.add_min_masses_comb_jigsaw("Hemi", g)
        bh.add_min_masses_comb_frame(mmc, sa, 0)
        bh.add_min_masses_comb_frame(mmc, sb, 1)

        tree_h = bh.build()
        jets4 = [
            (90.0, 0.2, 0.1, 10.0),
            (75.0, -0.3, 0.35, 8.0),
            (60.0, 0.5, -0.25, 7.0),
            (210.0, -0.1, math.pi, 12.0),
        ]
        solved_h, tr_h = tree_h.analyze_traced(combinatoric={"JETS": jets4})
        self.assertTrue(tr_h.to_dict()["combinatoric_jigsaws"][0]["used_n3_hemisphere"])
        el_a = solved_h.frame_elements("JETS", "Ja")
        el_b = solved_h.frame_elements("JETS", "Jb")
        self.assertEqual(sorted(el_a + el_b), [0, 1, 2, 3])
        self.assertTrue((el_a == [0, 1, 2] and el_b == [3]) or (el_b == [0, 1, 2] and el_a == [3]))
        self.assertGreater(solved_h.n_frames, len(tree_h.frame_names()))
        big_sa = "Sa" if len(el_a) == 3 else "Sb"
        self.assertIsNotNone(solved_h.assembled_element_frame(big_sa, "JETS", 0))
        self.assertEqual(solved_h.frame_info(big_sa)["kind"], "SelfAssembling")

    def test_engine_prebuilt_trees_and_override(self):
        tree0 = hep_rjr.LabTree.jets_leps_isr()
        self.assertEqual(tree0.execution_order_names(), ["CombSplitSq_ISR", "InvSplit"])

        jets = [(220.0, 0.3, 0.1, 12.0), (65.0, -0.8, 2.8, 8.0), (45.0, 0.9, -2.5, 6.0)]
        leps = [(32.0, -0.4, 2.9, 0.10566), (24.0, 0.7, -2.3, 0.10566)]
        met = (165.0, -2.9)

        fast = hep_rjr.jets_leps_isr_event(jets, leps, met)
        solved, tr = tree0.analyze_traced(
            combinatoric={"COMB_J": jets, "COMB_L": leps},
            invisible_met={"INV": met},
        )
        self.assertEqual(solved.mass("CM"), fast.m_cm)
        self.assertEqual(solved.mass("S"), fast.m_s)
        self.assertEqual(solved.mass("ISR"), fast.m_isr)
        self.assertEqual(solved.cos_decay_angle("S"), fast.cos_decay_angle_s)

        # Override CombSplitSq_ISR on general LabTree
        isr_tr = next(
            j for j in tr.to_dict()["combinatoric_jigsaws"] if j["name"] == "CombSplitSq_ISR"
        )
        alt = next(c["code"] for c in isr_tr["candidates"] if not c["is_winner"])
        ov_solved, ov_tr = tree0.analyze_with_override(
            {"CombSplitSq_ISR": alt},
            combinatoric={"COMB_J": jets, "COMB_L": leps},
            invisible_met={"INV": met},
        )
        ov_isr = next(
            j for j in ov_tr.to_dict()["combinatoric_jigsaws"] if j["name"] == "CombSplitSq_ISR"
        )
        self.assertTrue(ov_isr["overridden"])
        self.assertEqual(ov_isr["winner_code"], alt)
        self.assertNotEqual(ov_solved.four_vector("ISR"), solved.four_vector("ISR"))

        # Prebuilt LabTree.leps_isr()
        tree1 = hep_rjr.LabTree.leps_isr()
        self.assertEqual(
            tree1.execution_order_names(), ["CombSplit_L", "InvM", "InvEta", "InvSplit"]
        )
        isr_sum = sum(
            (hep_rjr.FourVector.from_pt_eta_phi_m(*j) for j in jets),
            hep_rjr.FourVector(),
        )
        s1 = tree1.analyze(
            visible={"ISR": isr_sum},
            combinatoric={"COMB_L": leps},
            invisible_met={"INV": met},
        )
        fast1 = hep_rjr.leps_isr_event(jets, leps, met)
        self.assertTrue(math.isclose(s1.mass("S"), fast1.m_s, rel_tol=1e-14, abs_tol=1e-12))


class TestGoldenEventsAndErrors(unittest.TestCase):
    def test_all_31_golden_events(self):
        events = _load_golden()
        tree0 = hep_rjr.LabTree.jets_leps_isr()

        n_cartesian = 0
        n_cyl_t0 = 0
        n_cyl_t1 = 0

        batch_j_off = [0]
        batch_j_pt, batch_j_eta, batch_j_phi, batch_j_m, batch_j_btag = [], [], [], [], []
        batch_l_off = [0]
        batch_l_pt, batch_l_eta, batch_l_phi, batch_l_m = [], [], [], []
        batch_met_pt, batch_met_phi = [], []
        cyl_events = []

        for ev in events:
            ev_id = ev["id"]
            ref_t0 = ev["ref_t0"]
            if ev["input_repr"] == "cartesian":
                n_cartesian += 1
                jets = [tuple(j) for j in ev["jets_xyze"]]
                leps = [tuple(l) for l in ev["leptons_xyze"]]
                met = tuple(ev["met_xyz"])
                btags = ev.get("jet_btag_med") or None

                out = hep_rjr.jets_leps_isr_event(
                    jets, leps, met, cartesian=True, jet_is_btag=btags
                )
                tr = hep_rjr.trace_jets_leps_isr(
                    jets, leps, met, cartesian=True, jet_is_btag=btags
                )
                self.assertEqual(tr.observables(), out)

                self.assertEqual(out.index_jet_isr, ref_t0["index_jet_ISR"], ev_id)
                self.assertEqual(out.index_jet_s, ref_t0["index_jet_S"], ev_id)
                self.assertEqual(out.index_jet_a, ref_t0["index_jet_a"], ev_id)
                self.assertEqual(out.index_jet_b, ref_t0["index_jet_b"], ev_id)
                self.assertEqual(out.index_lep_s, ref_t0["index_lep_S"], ev_id)
                self.assertEqual(out.index_lep_a, ref_t0["index_lep_a"], ev_id)
                self.assertEqual(out.index_lep_b, ref_t0["index_lep_b"], ev_id)
                self.assertEqual(out.lead_sjet_pt45, ref_t0["leadSjet_Pt45"], ev_id)

                for py_k, ref_k in (
                    ("pt_isr", "PTISR"),
                    ("r_isr", "RISR"),
                    ("m_perp", "Mperp"),
                    ("gamma_t", "gammaT"),
                    ("pt_cm", "PTCM"),
                    ("pz_cm", "PzCM"),
                    ("dphi_cm_i", "dphiCMI"),
                    ("dphi_met_v", "dphiMET_V"),
                    ("lephad_e_ratio", "lephad_E_ratio"),
                ):
                    got = getattr(out, py_k)
                    exp = ref_t0[ref_k]
                    self.assertTrue(
                        math.isclose(got, exp, rel_tol=1e-14, abs_tol=1e-14),
                        f"{ev_id} {ref_k}: got={got!r}, exp={exp!r}",
                    )

                solved = tree0.analyze(
                    combinatoric={"COMB_J": jets, "COMB_L": leps},
                    invisible_met={"INV": met},
                    cartesian=True,
                )
                self.assertEqual(solved.mass("S"), out.m_s)
                self.assertEqual(solved.mass("CM"), out.m_cm)
                self.assertEqual(solved.mass("ISR"), out.m_isr)
            else:
                n_cyl_t0 += 1
                cyl_events.append(ev)
                jets = [(j["pt"], j["eta"], j["phi"], j["m"]) for j in ev["jets"]]
                btags = [bool(j["btag_med"]) for j in ev["jets"]]
                leps = [(l["pt"], l["eta"], l["phi"], l["m"]) for l in ev["leptons"]]
                met_pt = float(ev["met"]["pt"])
                met_phi = float(ev["met"]["phi"])

                for j in ev["jets"]:
                    batch_j_pt.append(j["pt"])
                    batch_j_eta.append(j["eta"])
                    batch_j_phi.append(j["phi"])
                    batch_j_m.append(j["m"])
                    batch_j_btag.append(bool(j["btag_med"]))
                batch_j_off.append(len(batch_j_pt))

                for l in ev["leptons"]:
                    batch_l_pt.append(l["pt"])
                    batch_l_eta.append(l["eta"])
                    batch_l_phi.append(l["phi"])
                    batch_l_m.append(l["m"])
                batch_l_off.append(len(batch_l_pt))
                batch_met_pt.append(met_pt)
                batch_met_phi.append(met_phi)

                out = hep_rjr.solve_jets_leps_isr(jets, leps, met_pt, met_phi, jet_is_btag=btags)
                self.assertEqual(out.index_jet_isr, ref_t0["index_jet_ISR"], ev_id)
                self.assertEqual(out.index_jet_s, ref_t0["index_jet_S"], ev_id)
                self.assertEqual(out.index_jet_a, ref_t0["index_jet_a"], ev_id)
                self.assertEqual(out.index_jet_b, ref_t0["index_jet_b"], ev_id)
                self.assertEqual(out.index_lep_s, ref_t0["index_lep_S"], ev_id)

                t0_equal_mass_tie = (
                    out.n_jet_s == 0
                    and len(leps) == 2
                    and abs(leps[0][3] - leps[1][3]) < 1e-5
                )
                if t0_equal_mass_tie:
                    self.assertEqual(
                        {tuple(out.index_lep_a), tuple(out.index_lep_b)},
                        {tuple(ref_t0["index_lep_a"]), tuple(ref_t0["index_lep_b"])},
                        ev_id,
                    )
                else:
                    self.assertEqual(out.index_lep_a, ref_t0["index_lep_a"], ev_id)
                    self.assertEqual(out.index_lep_b, ref_t0["index_lep_b"], ev_id)

                self.assertEqual(out.n_bjet_isr, ref_t0["Nbjet_ISR"], ev_id)
                self.assertEqual(out.n_bjet_s, ref_t0["Nbjet_S"], ev_id)
                self.assertEqual(out.n_bjet_a, ref_t0["Nbjet_a"], ev_id)
                self.assertEqual(out.n_bjet_b, ref_t0["Nbjet_b"], ev_id)
                self.assertEqual(out.lead_sjet_pt45, ref_t0["leadSjet_Pt45"], ev_id)

                for py_k, ref_k in (
                    ("pt_isr", "PTISR"),
                    ("r_isr", "RISR"),
                    ("m_perp", "Mperp"),
                    ("gamma_t", "gammaT"),
                    ("pt_cm", "PTCM"),
                    ("pz_cm", "PzCM"),
                    ("dphi_cm_i", "dphiCMI"),
                    ("dphi_met_v", "dphiMET_V"),
                ):
                    got = getattr(out, py_k)
                    exp = ref_t0[ref_k]
                    self.assertTrue(
                        math.isclose(got, exp, rel_tol=1e-9, abs_tol=1e-7),
                        f"{ev_id} t0 {ref_k}: got={got!r}, exp={exp!r}",
                    )

                if "lephad_E_ratio" in ref_t0:
                    self.assertTrue(
                        math.isclose(
                            out.lephad_e_ratio,
                            ref_t0["lephad_E_ratio"],
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                    )

                ref_t1 = ev.get("ref_t1_lep")
                if ref_t1 is not None and len(leps) >= 2:
                    n_cyl_t1 += 1
                    out1 = hep_rjr.leps_isr_event(jets, leps, (met_pt, met_phi))
                    t1_equal_mass_tie = len(leps) == 2 and abs(leps[0][3] - leps[1][3]) < 1e-5
                    if t1_equal_mass_tie:
                        self.assertEqual(
                            {tuple(out1.index_lep_a), tuple(out1.index_lep_b)},
                            {
                                tuple(ref_t1["index_lep_a_LEP"]),
                                tuple(ref_t1["index_lep_b_LEP"]),
                            },
                            ev_id,
                        )
                    else:
                        self.assertEqual(out1.index_lep_a, ref_t1["index_lep_a_LEP"], ev_id)
                        self.assertEqual(out1.index_lep_b, ref_t1["index_lep_b_LEP"], ev_id)
                    self.assertEqual(out1.n_lep_a, ref_t1["Nlep_a_LEP"])
                    self.assertEqual(out1.n_lep_b, ref_t1["Nlep_b_LEP"])

                    for py_k, ref_k in (
                        ("pt_isr", "PTISR_LEP"),
                        ("r_isr", "RISR_LEP"),
                        ("m_perp", "Mperp_LEP"),
                        ("gamma_t", "gammaT_LEP"),
                        ("pt_cm", "PTCM_LEP"),
                        ("pz_cm", "PzCM_LEP"),
                        ("dphi_cm_i", "dphiCMI_LEP"),
                        ("dphi_met_v", "dphiMET_V_LEP"),
                        ("m_s", "MS_LEP"),
                        ("m_pa", "MPa_LEP"),
                        ("m_va", "MVa_LEP"),
                        ("m_a_ratio", "MaRatio_LEP"),
                        ("m_qv", "MQV_LEP"),
                        ("gamma_v", "gammaV_LEP"),
                        ("m_perp0", "Mperp0_LEP"),
                        ("gamma_t0", "gammaT0_LEP"),
                    ):
                        got = getattr(out1, py_k)
                        exp = ref_t1[ref_k]
                        self.assertTrue(
                            math.isclose(got, exp, rel_tol=1e-7, abs_tol=1e-6),
                            f"{ev_id} t1 {ref_k}: got={got!r}, exp={exp!r}",
                        )

                    if not t1_equal_mass_tie:
                        self.assertTrue(
                            math.isclose(out1.m_pb, ref_t1["MPb_LEP"], rel_tol=1e-7, abs_tol=1e-6)
                        )
                        self.assertTrue(
                            math.isclose(out1.m_vb, ref_t1["MVb_LEP"], rel_tol=1e-5, abs_tol=5e-6)
                        )
                        self.assertTrue(
                            math.isclose(
                                out1.m_b_ratio,
                                ref_t1["MbRatio_LEP"],
                                rel_tol=1e-5,
                                abs_tol=5e-6,
                            )
                        )

        self.assertEqual(n_cartesian, 12)
        self.assertEqual(n_cyl_t0, 19)
        self.assertGreater(n_cyl_t1, 0)

        # Batch verification across all 19 cylindrical events (both t=0 and t=1, Rayon parallel=True)
        res_t0 = hep_rjr.jets_leps_isr_batch(
            np.array(batch_j_off, dtype=np.int64),
            np.array(batch_j_pt, dtype=np.float64),
            np.array(batch_j_eta, dtype=np.float64),
            np.array(batch_j_phi, dtype=np.float64),
            np.array(batch_j_m, dtype=np.float64),
            np.array(batch_l_off, dtype=np.int64),
            np.array(batch_l_pt, dtype=np.float64),
            np.array(batch_l_eta, dtype=np.float64),
            np.array(batch_l_phi, dtype=np.float64),
            np.array(batch_l_m, dtype=np.float64),
            np.array(batch_met_pt, dtype=np.float64),
            np.array(batch_met_phi, dtype=np.float64),
            jet_is_btag=np.array(batch_j_btag, dtype=np.bool_),
            parallel=True,
        )
        self.assertTrue(bool(np.all(res_t0.valid)))
        for i, ev in enumerate(cyl_events):
            self.assertTrue(
                math.isclose(res_t0.pt_isr[i], ev["ref_t0"]["PTISR"], rel_tol=1e-9, abs_tol=1e-7)
            )
            self.assertTrue(
                math.isclose(res_t0.m_perp[i], ev["ref_t0"]["Mperp"], rel_tol=1e-9, abs_tol=1e-7)
            )

        res_t1 = hep_rjr.leps_isr_batch(
            np.array(batch_j_off, dtype=np.int64),
            np.array(batch_j_pt, dtype=np.float64),
            np.array(batch_j_eta, dtype=np.float64),
            np.array(batch_j_phi, dtype=np.float64),
            np.array(batch_j_m, dtype=np.float64),
            np.array(batch_l_off, dtype=np.int64),
            np.array(batch_l_pt, dtype=np.float64),
            np.array(batch_l_eta, dtype=np.float64),
            np.array(batch_l_phi, dtype=np.float64),
            np.array(batch_l_m, dtype=np.float64),
            np.array(batch_met_pt, dtype=np.float64),
            np.array(batch_met_phi, dtype=np.float64),
            parallel=True,
        )
        for i, ev in enumerate(cyl_events):
            if len(ev["leptons"]) >= 2 and ev.get("ref_t1_lep") is not None:
                self.assertTrue(bool(res_t1.valid[i]))
                self.assertTrue(
                    math.isclose(
                        res_t1.m_perp[i],
                        ev["ref_t1_lep"]["Mperp_LEP"],
                        rel_tol=1e-9,
                        abs_tol=1e-9,
                    )
                )
            else:
                self.assertFalse(bool(res_t1.valid[i]))

    def test_error_handling(self):
        with self.assertRaises(ValueError):
            hep_rjr.jets_leps_isr_event([], [], (100.0, 0.0))

        with self.assertRaises(ValueError):
            hep_rjr.leps_isr_event(
                [(100.0, 0.0, 0.0, 10.0)], [(20.0, 0.0, 0.0, 0.1)], (100.0, 0.0)
            )

        with self.assertRaises(ValueError):
            hep_rjr.jets_leps_isr_event([(float("nan"), 0.0, 0.0, 10.0)], [], (100.0, 0.0))

        with self.assertRaises(ValueError):
            hep_rjr.jets_leps_isr_batch(
                np.array([0, 2, 1], dtype=np.int64),
                np.array([100.0, 50.0]),
                np.array([0.0, 0.0]),
                np.array([0.0, 0.0]),
                np.array([5.0, 5.0]),
                np.array([0, 0, 0], dtype=np.int64),
                np.array([]),
                np.array([]),
                np.array([]),
                np.array([]),
                np.array([100.0, 100.0]),
                np.array([0.0, 0.0]),
            )

        b = hep_rjr.TreeBuilder("LAB")
        b.add_decay_frame("EMPTY", "LAB")
        with self.assertRaises(ValueError):
            b.build()

        # 1 jet + 0 leptons has no visible object in S -> rejected with RjrValueError
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.trace_jets_leps_isr([(100.0, 0.0, 0.0, 10.0)], [], (100.0, 3.0))

        tr = hep_rjr.trace_jets_leps_isr(
            [(100.0, 0.0, 0.0, 10.0)],
            [(40.0, 0.2, 2.5, 0.1)],
            (100.0, 3.0),
        )
        with self.assertRaises(hep_rjr.UnknownIdError):
            tr.four_vector_in("NO_SUCH_FRAME", "LAB")


# ============================================================================
# Wave 3: Review Fixes (#1-#10) + Full Wave 1 & Wave 2 Feature Coverage
# ============================================================================


class _CustomMapping(Mapping):
    """Minimal collections.abc.Mapping (not a dict) for testing Mapping acceptance."""

    def __init__(self, data: dict):
        self._data = dict(data)

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


class TestTypedExceptionsAndValueTypes(unittest.TestCase):
    def test_exception_hierarchy_and_typed_errors(self):
        self.assertTrue(issubclass(hep_rjr.RjrValueError, ValueError))
        self.assertTrue(issubclass(hep_rjr.UnknownIdError, hep_rjr.RjrValueError))
        self.assertTrue(issubclass(hep_rjr.UnknownIdError, ValueError))
        self.assertTrue(issubclass(hep_rjr.UnknownIdError, KeyError))

        tree, h = hep_rjr.pair_production_contraboost()
        with self.assertRaises(hep_rjr.UnknownIdError):
            tree.analyze(visible={"NO_SUCH_FRAME": (50.0, 0.0, 0.0, 0.0)})
        with self.assertRaises(KeyError):
            tree.analyze(visible={"NO_SUCH_FRAME": (50.0, 0.0, 0.0, 0.0)})
        with self.assertRaises(hep_rjr.UnknownIdError):
            tree.analyze(invisible_met={"NO_SUCH_GROUP": (50.0, 0.0)})

        solved = tree.analyze(
            visible={h.va: (80.0, 0.2, 0.3, 0.0), h.vb: (70.0, -0.3, 2.8, 0.0)},
            invisible_met={h.inv: (90.0, -1.2)},
        )
        with self.assertRaises(hep_rjr.UnknownIdError):
            solved.four_vector("MISSING")
        with self.assertRaises(hep_rjr.UnknownIdError):
            solved.four_vector(999)

        # Constants
        self.assertEqual(hep_rjr.MAX_JETS, 20)
        self.assertEqual(hep_rjr.MAX_LEPTONS, 20)
        self.assertGreater(hep_rjr.DEFAULT_MAX_TRIALS, 0)

    def test_charge_vec3_four_vector_extensions(self):
        q1 = hep_rjr.Charge(4, 6)
        self.assertEqual((q1.num, q1.den), (2, 3))
        self.assertAlmostEqual(q1.as_f64(), 2.0 / 3.0, places=15)
        self.assertAlmostEqual(float(q1), 2.0 / 3.0, places=15)

        q2 = hep_rjr.Charge(2, -3)
        self.assertEqual((q2.num, q2.den), (-2, 3))
        self.assertEqual(q1 + q2, hep_rjr.Charge.from_int(0))
        self.assertEqual(q1 - q2, hep_rjr.Charge(4, 3))
        self.assertEqual(-q1, q2)
        self.assertEqual(q1 + 1, hep_rjr.Charge(5, 3))
        self.assertEqual(q1 - 1, hep_rjr.Charge(-1, 3))
        self.assertEqual(str(hep_rjr.Charge.from_int(-1)), "-1")
        self.assertEqual(str(q1), "2/3")

        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.Charge(1, 0)

        v = hep_rjr.Vec3(1.0, 2.0, -3.0)
        self.assertEqual(2.5 * v, v * 2.5)
        self.assertTrue(v.is_finite)
        self.assertFalse(hep_rjr.Vec3(float("nan"), 0.0, 0.0).is_finite)

        p = hep_rjr.FourVector(10.0, -20.0, 30.0, 50.0)
        self.assertEqual(p * 2.0, hep_rjr.FourVector(20.0, -40.0, 60.0, 100.0))
        self.assertEqual(2.0 * p, p * 2.0)
        self.assertTrue(p.is_finite)
        self.assertFalse(hep_rjr.FourVector(0.0, 0.0, float("inf"), 10.0).is_finite)

        ev_t0 = hep_rjr.jets_leps_isr_event(
            [(200.0, 0.2, 0.4, 12.0), (80.0, -0.5, 2.5, 8.0)],
            [(45.0, 0.3, -1.8, 0.1)],
            (150.0, -2.5),
        )
        self.assertTrue(ev_t0.all_finite())
        ev_t1 = hep_rjr.leps_isr_event(
            [(200.0, 0.2, 0.4, 12.0)],
            [(45.0, 0.3, -1.8, 0.1), (35.0, -0.4, -2.6, 0.1)],
            (150.0, -2.5),
        )
        self.assertTrue(ev_t1.all_finite())


class TestReviewFixesInputAndBatch(unittest.TestCase):
    @unittest.skipUnless(_has("awkward"), "awkward is not installed")
    def test_fix1_coffea_style_awkward_subclass(self):
        import awkward as ak

        class NanoJetArray(ak.Array):
            """Simulated Coffea NanoEvents subclass outside the `awkward` module."""

        (
            j_off,
            j_pt,
            j_eta,
            j_phi,
            j_m,
            j_btag,
            l_off,
            l_pt,
            l_eta,
            l_phi,
            l_m,
            m_pt,
            m_phi,
        ) = _sample_batch_arrays()

        jets_plain = ak.zip(
            {
                "pt": hep_rjr.to_awkward(j_off, j_pt),
                "eta": hep_rjr.to_awkward(j_off, j_eta),
                "phi": hep_rjr.to_awkward(j_off, j_phi),
                "mass": hep_rjr.to_awkward(j_off, j_m),
            }
        )
        leps_plain = ak.zip(
            {
                "pt": hep_rjr.to_awkward(l_off, l_pt),
                "eta": hep_rjr.to_awkward(l_off, l_eta),
                "phi": hep_rjr.to_awkward(l_off, l_phi),
                "mass": hep_rjr.to_awkward(l_off, l_m),
            }
        )
        met_plain = ak.zip({"pt": ak.Array(m_pt), "phi": ak.Array(m_phi)})

        beh = dict(ak.behavior)
        beh["*", "NanoJet"] = NanoJetArray
        jets_sub = ak.Array(jets_plain.layout, with_name="NanoJet", behavior=beh)
        self.assertIsInstance(jets_sub, NanoJetArray)
        self.assertFalse(type(jets_sub).__module__.startswith("awkward"))

        r_plain = hep_rjr.jets_leps_isr(jets_plain, leps_plain, met_plain)
        r_sub = hep_rjr.jets_leps_isr(jets_sub, leps_plain, met_plain)
        np.testing.assert_array_equal(ak.to_numpy(r_sub.valid), ak.to_numpy(r_plain.valid))
        np.testing.assert_array_equal(ak.to_numpy(r_sub.pt_isr), ak.to_numpy(r_plain.pt_isr))
        np.testing.assert_array_equal(ak.to_numpy(r_sub.m_perp), ak.to_numpy(r_plain.m_perp))

    @unittest.skipUnless(_has("awkward"), "awkward is not installed")
    def test_fix2_sliced_and_derived_jagged_alignment(self):
        import awkward as ak

        (
            j_off,
            j_pt,
            j_eta,
            j_phi,
            j_m,
            j_btag,
            l_off,
            l_pt,
            l_eta,
            l_phi,
            l_m,
            m_pt,
            m_phi,
        ) = _sample_batch_arrays()

        # Construct full Awkward arrays, then slice a middle window [0:3] and [1:4]
        # so jets.pt retains trailing/leading buffer elements while derived
        # `btag_disc > 0.5` has packed/different underlying buffer length.
        btag_disc = np.where(j_btag, 0.9, 0.1)
        jets_full = ak.zip(
            {
                "pt": hep_rjr.to_awkward(j_off, j_pt),
                "eta": hep_rjr.to_awkward(j_off, j_eta),
                "phi": hep_rjr.to_awkward(j_off, j_phi),
                "mass": hep_rjr.to_awkward(j_off, j_m),
                "btag": hep_rjr.to_awkward(j_off, btag_disc),
            }
        )
        leps_full = ak.zip(
            {
                "pt": hep_rjr.to_awkward(l_off, l_pt),
                "eta": hep_rjr.to_awkward(l_off, l_eta),
                "phi": hep_rjr.to_awkward(l_off, l_phi),
                "mass": hep_rjr.to_awkward(l_off, l_m),
            }
        )
        met_full = ak.zip({"pt": ak.Array(m_pt), "phi": ak.Array(m_phi)})
        ref = hep_rjr.jets_leps_isr(
            jets_full, leps_full, met_full, jet_is_btag=jets_full.btag > 0.5
        )

        for sl in (slice(0, 3), slice(1, 4), slice(2, 4)):
            j_sl = jets_full[sl]
            l_sl = leps_full[sl]
            m_sl = met_full[sl]
            derived_btag = ak.to_packed(j_sl.btag > 0.5)
            got = hep_rjr.jets_leps_isr(j_sl, l_sl, m_sl, jet_is_btag=derived_btag)
            np.testing.assert_array_equal(ak.to_numpy(got.valid), ak.to_numpy(ref.valid)[sl])
            np.testing.assert_array_equal(
                ak.to_numpy(got.n_bjet_isr), ak.to_numpy(ref.n_bjet_isr)[sl]
            )
            np.testing.assert_array_equal(ak.to_numpy(got.n_bjet_s), ak.to_numpy(ref.n_bjet_s)[sl])

    def test_fix3_masked_numpy_rejection(self):
        (
            j_off,
            j_pt,
            j_eta,
            j_phi,
            j_m,
            j_btag,
            l_off,
            l_pt,
            l_eta,
            l_phi,
            l_m,
            m_pt,
            m_phi,
        ) = _sample_batch_arrays()

        # MaskedArray with an active mask MUST raise RjrValueError (subclass of ValueError)
        masked_pt = np.ma.array(j_pt, mask=[False, True] + [False] * (len(j_pt) - 2))
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr_batch(
                j_off, masked_pt, j_eta, j_phi, j_m, l_off, l_pt, l_eta, l_phi, l_m, m_pt, m_phi
            )
        masked_met = np.ma.array(m_pt, mask=[False, False, True, False])
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr(
                (j_off, j_pt, j_eta, j_phi, j_m),
                (l_off, l_pt, l_eta, l_phi, l_m),
                masked_met,
                m_phi,
            )

        # MaskedArray with ALL False mask (zero masked entries) is accepted cleanly
        unmasked_pt = np.ma.array(j_pt, mask=np.zeros(len(j_pt), dtype=bool))
        r_ref = hep_rjr.jets_leps_isr_batch(
            j_off, j_pt, j_eta, j_phi, j_m, l_off, l_pt, l_eta, l_phi, l_m, m_pt, m_phi
        )
        r_ok = hep_rjr.jets_leps_isr_batch(
            j_off, unmasked_pt, j_eta, j_phi, j_m, l_off, l_pt, l_eta, l_phi, l_m, m_pt, m_phi
        )
        np.testing.assert_array_equal(r_ok.pt_isr, r_ref.pt_isr)

    @unittest.skipUnless(_has("pyarrow"), "pyarrow is not installed")
    def test_fix3_pyarrow_null_rejection(self):
        import pyarrow as pa

        # Struct-level null in PyArrow ListArray of structs
        jets_struct_null = pa.array(
            [
                [{"pt": 200.0, "eta": 0.2, "phi": 0.4, "mass": 12.0}, None],
                [{"pt": 150.0, "eta": 0.1, "phi": 0.2, "mass": 10.0}],
            ]
        )
        leps_ok = pa.array(
            [
                [{"pt": 40.0, "eta": 0.1, "phi": 2.1, "mass": 0.1}],
                [{"pt": 35.0, "eta": -0.2, "phi": -2.0, "mass": 0.1}],
            ]
        )
        met_ok = pa.array([{"pt": 120.0, "phi": -2.2}, {"pt": 90.0, "phi": -2.5}])
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr(jets_struct_null, leps_ok, met_ok)

        # Field-level null inside struct
        jets_field_null = pa.array(
            [
                [{"pt": 200.0, "eta": None, "phi": 0.4, "mass": 12.0}],
                [{"pt": 150.0, "eta": 0.1, "phi": 0.2, "mass": 10.0}],
            ]
        )
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr(jets_field_null, leps_ok, met_ok)

        # List-level null
        jets_list_null = pa.array(
            [
                None,
                [{"pt": 150.0, "eta": 0.1, "phi": 0.2, "mass": 10.0}],
            ]
        )
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr(jets_list_null, leps_ok, met_ok)

        # Element-level null in jagged btag ListArray
        jets_ok = pa.array(
            [
                [
                    {"pt": 200.0, "eta": 0.2, "phi": 0.4, "mass": 12.0},
                    {"pt": 80.0, "eta": -0.4, "phi": 2.4, "mass": 8.0},
                ],
                [
                    {"pt": 150.0, "eta": 0.1, "phi": 0.2, "mass": 10.0},
                    {"pt": 60.0, "eta": 0.3, "phi": -1.5, "mass": 6.0},
                ],
            ]
        )
        btag_null = pa.array([[True, None], [False, True]])
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr(jets_ok, leps_ok, met_ok, jet_is_btag=btag_null)

        # Flat MET field null
        met_null = pa.array([{"pt": 120.0, "phi": None}, {"pt": 90.0, "phi": -2.5}])
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr(jets_ok, leps_ok, met_null)

        # Sliced PyArrow ListArray whose active slice has zero nulls succeeds!
        res_sliced = hep_rjr.jets_leps_isr(jets_struct_null.slice(1, 1), leps_ok.slice(1, 1), met_ok.slice(1, 1))
        self.assertEqual(res_sliced.valid.to_pylist(), [True])

    @unittest.skipUnless(_has("awkward"), "awkward is not installed")
    def test_fix3_awkward_option_types(self):
        import awkward as ak

        jets_plain = ak.Array(
            [
                [
                    {"pt": 200.0, "eta": 0.2, "phi": 0.4, "mass": 12.0},
                    {"pt": 80.0, "eta": -0.4, "phi": 2.4, "mass": 8.0},
                ],
                [
                    {"pt": 150.0, "eta": 0.1, "phi": 0.2, "mass": 10.0},
                    {"pt": 60.0, "eta": 0.3, "phi": -1.5, "mass": 6.0},
                ],
            ]
        )
        leps_plain = ak.Array(
            [
                [{"pt": 40.0, "eta": 0.1, "phi": 2.1, "mass": 0.1}],
                [{"pt": 35.0, "eta": -0.2, "phi": -2.0, "mass": 0.1}],
            ]
        )
        met_plain = ak.Array([{"pt": 120.0, "phi": -2.2}, {"pt": 90.0, "phi": -2.5}])

        # Option-typed Awkward arrays with ZERO nulls unwrap cleanly and match plain results
        jets_opt_clean = ak.mask(jets_plain, [[True, True], [True, True]])
        met_pt_unmasked = ak.Array(
            ak.contents.UnmaskedArray(ak.contents.NumpyArray(np.array([120.0, 90.0])))
        )
        met_phi_opt_clean = ak.mask(ak.Array([-2.2, -2.5]), [True, True])
        r_ref = hep_rjr.jets_leps_isr(jets_plain, leps_plain, met_plain)
        r_opt = hep_rjr.jets_leps_isr(
            jets_opt_clean, leps_plain, met_pt_unmasked, met_phi_opt_clean
        )
        np.testing.assert_array_equal(ak.to_numpy(r_opt.pt_isr), ak.to_numpy(r_ref.pt_isr))

        # Option-typed Awkward arrays WITH nulls raise RjrValueError
        jets_with_null = ak.Array(
            [
                [{"pt": 200.0, "eta": 0.2, "phi": 0.4, "mass": 12.0}, None],
                [{"pt": 150.0, "eta": 0.1, "phi": 0.2, "mass": 10.0}],
            ]
        )
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr(jets_with_null, leps_plain, met_plain)

        met_with_null = ak.Array([{"pt": 120.0, "phi": -2.2}, None])
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr(jets_plain, leps_plain, met_with_null)

        pt_leaf_null = ak.Array([[200.0, None], [150.0, 60.0]])
        with self.assertRaises(hep_rjr.RjrValueError):
            hep_rjr.jets_leps_isr(
                (pt_leaf_null, jets_plain.eta, jets_plain.phi, jets_plain.mass),
                leps_plain,
                met_plain,
            )

    def test_fix4_zero_width_regular_inputs(self):
        # 2D NumPy array with shape (n_ev, 0) must NOT raise ZeroDivisionError!
        n_ev = 3
        j_pt = np.array([[200.0, 80.0], [180.0, 70.0], [160.0, 60.0]], dtype=np.float64)
        j_eta = np.zeros((n_ev, 2), dtype=np.float64)
        j_phi = np.array([[0.2, 2.5], [0.1, -2.6], [-0.3, 2.2]], dtype=np.float64)
        j_m = np.full((n_ev, 2), 10.0, dtype=np.float64)
        empty2d = np.empty((n_ev, 0), dtype=np.float64)
        met_pt = np.array([140.0, 120.0, 100.0], dtype=np.float64)
        met_phi = np.array([-2.3, 2.7, -2.5], dtype=np.float64)

        res = hep_rjr.jets_leps_isr(
            (j_pt, j_eta, j_phi, j_m),
            (empty2d, empty2d, empty2d, empty2d),
            met_pt,
            met_phi,
        )
        self.assertEqual(list(res.valid), [True, True, True])
        self.assertEqual(list(res.n_lep_s), [0, 0, 0])

        # Also test zero-width jets (all invalid)
        res0 = hep_rjr.jets_leps_isr(
            (empty2d, empty2d, empty2d, empty2d),
            (empty2d, empty2d, empty2d, empty2d),
            met_pt,
            met_phi,
        )
        self.assertEqual(list(res0.valid), [False, False, False])

        if _has("awkward"):
            import awkward as ak

            ak_empty_reg = ak.from_numpy(empty2d, regulararray=True)
            ak_empty_np2d = ak.from_numpy(empty2d, regulararray=False)
            ak_empty_ra = ak.Array(
                ak.contents.RegularArray(ak.contents.EmptyArray(), size=0, zeros_length=n_ev)
            )
            for empty_lep in (ak_empty_reg, ak_empty_np2d, ak_empty_ra):
                r_ak = hep_rjr.jets_leps_isr(
                    (
                        ak.from_numpy(j_pt, regulararray=True),
                        ak.from_numpy(j_eta, regulararray=True),
                        ak.from_numpy(j_phi, regulararray=True),
                        ak.from_numpy(j_m, regulararray=True),
                    ),
                    (empty_lep, empty_lep, empty_lep, empty_lep),
                    ak.Array(met_pt),
                    ak.Array(met_phi),
                )
                np.testing.assert_array_equal(ak.to_numpy(r_ak.pt_isr), res.pt_isr)

    def test_fix5_solve_jets_leps_isr_cartesian_with_polar_met_phi(self):
        jets_polar = [(210.0, 0.3, 0.5, 12.0), (85.0, -0.4, 2.6, 8.0)]
        leps_polar = [(42.0, 0.2, -1.9, 0.1)]
        met_pt, met_phi = 165.0, -2.4

        jets_cart = [hep_rjr.FourVector.from_pt_eta_phi_m(*j).to_tuple() for j in jets_polar]
        leps_cart = [hep_rjr.FourVector.from_pt_eta_phi_m(*l).to_tuple() for l in leps_polar]

        ref = hep_rjr.jets_leps_isr_event(jets_polar, leps_polar, (met_pt, met_phi))
        got = hep_rjr.solve_jets_leps_isr(
            jets_cart, leps_cart, met_pt, met_phi, cartesian=True
        )
        self.assertAlmostEqual(got.pt_isr, ref.pt_isr, places=12)
        self.assertAlmostEqual(got.r_isr, ref.r_isr, places=12)
        self.assertAlmostEqual(got.m_perp, ref.m_perp, places=12)

    def test_fix6_engine_charge_resolution_and_custom_mapping(self):
        tree, h = hep_rjr.pair_production_contraboost()
        # Pass int FrameId in visible and str FrameName in visible_charges (and vice versa!)
        solved = tree.analyze(
            visible=_CustomMapping(
                {h.va: (80.0, 0.2, 0.3, 0.0), "Vb": (70.0, -0.3, 2.8, 0.0)}
            ),
            invisible_met=_CustomMapping({"INV": (90.0, -1.2)}),
            visible_charges=_CustomMapping({"Va": hep_rjr.Charge(2, 3), h.vb: -1}),
        )
        self.assertEqual(solved.charge("Va"), hep_rjr.Charge(2, 3))
        self.assertEqual(solved.charge("Vb"), hep_rjr.Charge(-1, 1))
        self.assertEqual(solved.charge("X"), hep_rjr.Charge(-1, 3))

        # Orphan charge for a frame without visible input raises RjrValueError
        b = hep_rjr.TreeBuilder("LAB")
        x = b.add_decay_frame("X", b.lab_frame)
        va = b.add_visible_frame("Va", x)
        vb = b.add_visible_frame("Vb", x)
        t2 = b.build()
        with self.assertRaises(hep_rjr.RjrValueError):
            t2.analyze(
                visible={va: (50.0, 0.0, 0.0, 0.0)},
                visible_charges={vb: 1},
            )

    def test_fix8_trace_rank_lookup_and_preserved_options(self):
        jets = [
            (220.0, 0.2, 0.4, 12.0),
            (110.0, -0.5, 2.4, 10.0),
            (75.0, 0.6, -2.1, 8.0),
            (45.0, -0.3, 1.4, 6.0),
        ]
        leps = [(40.0, 0.1, -1.5, 0.1)]
        met = (170.0, -2.6)

        tr_full = hep_rjr.trace_jets_leps_isr(jets, leps, met)
        self.assertEqual(tr_full.n_outer_candidates, 15)

        tr_cap = hep_rjr.trace_jets_leps_isr(jets, leps, met, max_outer_candidates=3)
        self.assertEqual(tr_cap.n_outer_candidates, 15)
        self.assertEqual(tr_cap.n_recorded_candidates, 3)

        c0 = tr_cap.candidate_by_rank(0)
        c1 = tr_cap.candidate_by_rank(1)
        self.assertIsNotNone(c0)
        self.assertIsNotNone(c1)
        self.assertIsNone(tr_cap.candidate_by_rank(3))
        expected_margin = (c1["outer_metric"] - c0["outer_metric"]) / c0["outer_metric"]
        self.assertAlmostEqual(tr_cap.runner_up_margin, expected_margin, places=12)

        # Override to an out-of-cap candidate (rank 10 from tr_full);
        # options (max_outer_candidates=3) must be preserved and candidate_by_rank(0)/(1)
        # must still return true ranks even when the overridden candidate is appended!
        c10 = tr_full.candidate_by_rank(10)
        tr_ov = tr_cap.with_override(
            c10["isr_mask"], c10["best_lep_mask"], c10["best_sjet_mask"]
        )
        self.assertTrue(tr_ov.is_overridden)
        self.assertLessEqual(tr_ov.n_recorded_candidates, 4)  # 3 capped + 1 forced override
        self.assertEqual(tr_ov.candidate_by_rank(0)["isr_mask"], c0["isr_mask"])
        self.assertEqual(tr_ov.candidate_by_rank(1)["isr_mask"], c1["isr_mask"])
        self.assertAlmostEqual(tr_ov.runner_up_margin, expected_margin, places=12)

        # select_candidate(1) selects true rank 1 and preserves max_outer_candidates!
        tr_r1 = tr_ov.select_candidate(1)
        self.assertEqual(tr_r1.selected_masks[0], c1["isr_mask"])
        self.assertEqual(tr_r1.n_recorded_candidates, 3)

    def test_fix9_batch_empty_s_deterministic_errors_mask_cartesian_and_solvers(self):
        # 5 events:
        # 0: valid (2 jets + 1 lep)
        # 1: 1 jet + 0 lep (empty S -> valid=False)
        # 2: valid (2 jets + 0 lep)
        # 3: NaN jet pt
        # 4: NaN met pt
        j_off = np.array([0, 2, 3, 5, 7, 9], dtype=np.int64)
        j_pt = np.array([200.0, 80.0, 150.0, 190.0, 70.0, float("nan"), 60.0, 180.0, 50.0])
        j_eta = np.array([0.2, -0.4, 0.1, 0.3, -0.2, 0.0, 0.0, 0.1, -0.1])
        j_phi = np.array([0.4, 2.4, 0.0, 0.5, -2.5, 0.0, 1.0, 0.2, -2.0])
        j_m = np.full(9, 10.0)
        l_off = np.array([0, 1, 1, 1, 1, 1], dtype=np.int64)
        l_pt = np.array([40.0])
        l_eta = np.array([0.1])
        l_phi = np.array([-1.8])
        l_m = np.array([0.1])
        m_pt = np.array([150.0, 100.0, 130.0, 110.0, float("nan")])
        m_phi = np.array([-2.5, 3.0, -2.4, 1.0, 0.0])

        # Deterministic lowest-index error reporting in BOTH serial and parallel!
        for _ in range(5):
            for par in (False, True):
                with self.assertRaises(hep_rjr.RjrValueError) as ctx:
                    hep_rjr.jets_leps_isr_batch(
                        j_off, j_pt, j_eta, j_phi, j_m,
                        l_off, l_pt, l_eta, l_phi, l_m,
                        m_pt, m_phi, parallel=par, on_error="raise",
                    )
                self.assertIn("event 3", str(ctx.exception))

        # on_error="invalid": marks events 3 & 4 invalid without aborting; event 1 (empty S) also invalid
        res_lenient = hep_rjr.jets_leps_isr_batch(
            j_off, j_pt, j_eta, j_phi, j_m,
            l_off, l_pt, l_eta, l_phi, l_m,
            m_pt, m_phi, parallel=True, on_error="invalid",
        )
        self.assertEqual(list(res_lenient.valid), [True, False, True, False, False])
        self.assertTrue(np.isnan(res_lenient.pt_isr[1]))
        self.assertTrue(np.isnan(res_lenient.pt_isr[3]))
        self.assertTrue(np.isnan(res_lenient.pt_isr[4]))

        # mask skips events 3 & 4 even under on_error="raise"!
        mask = np.array([True, True, True, False, False], dtype=bool)
        res_masked = hep_rjr.jets_leps_isr_batch(
            j_off, j_pt, j_eta, j_phi, j_m,
            l_off, l_pt, l_eta, l_phi, l_m,
            m_pt, m_phi, parallel=True, mask=mask, on_error="raise",
        )
        self.assertEqual(list(res_masked.valid), [True, False, True, False, False])
        self.assertEqual(res_masked.pt_isr[0], res_lenient.pt_isr[0])
        self.assertEqual(res_masked.pt_isr[2], res_lenient.pt_isr[2])

        # cartesian_met=True matches polar MET
        met_x = np.where(np.isfinite(m_pt), m_pt * np.cos(m_phi), m_pt)
        met_y = np.where(np.isfinite(m_pt), m_pt * np.sin(m_phi), m_pt)
        res_cart = hep_rjr.jets_leps_isr(
            (j_off, j_pt, j_eta, j_phi, j_m),
            (l_off, l_pt, l_eta, l_phi, l_m),
            met_x,
            met_y,
            mask=mask,
            cartesian_met=True,
        )
        np.testing.assert_allclose(res_cart.pt_isr[0], res_masked.pt_isr[0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(res_cart.m_perp[2], res_masked.m_perp[2], rtol=0, atol=1e-12)

        # max_trials cap in batch & reusable single-event solvers
        solver_t0 = hep_rjr.JetsLepsIsrSolver(max_trials=1000)
        self.assertEqual(solver_t0.max_trials, 1000)
        solver_t0.reserve(6, 4)
        jets0 = [(200.0, 0.2, 0.4, 10.0), (80.0, -0.4, 2.4, 10.0)]
        leps0 = [(40.0, 0.1, -1.8, 0.1)]
        ev_reused = solver_t0.solve(jets0, leps0, (150.0, -2.5))
        self.assertEqual(ev_reused.pt_isr, res_masked.pt_isr[0])

        solver_t0.max_trials = 1
        with self.assertRaises(hep_rjr.RjrValueError):
            solver_t0.solve(
                [(200.0, 0.2, 0.4, 12.0), (80.0, -0.4, 2.4, 10.0), (50.0, 0.1, -1.0, 8.0)],
                leps0,
                (150.0, -2.5),
            )

        solver_t1 = hep_rjr.LepsIsrSolver()
        solver_t1.reserve(4)
        ev_t1 = solver_t1.solve(
            [(200.0, 0.2, 0.4, 12.0)],
            [(45.0, 0.3, -1.8, 0.1), (35.0, -0.4, -2.6, 0.1)],
            (150.0, -2.5),
        )
        self.assertTrue(ev_t1.all_finite())


class TestNewBuiltInJigsawsAndCustomRules(unittest.TestCase):
    def test_five_new_builtin_jigsaws_tags_beam_and_dependency_frame(self):
        # 1. MinMassDiffInv + MaxProbBreitWignerInv on pair production
        for kind in ("min_mass_diff", "max_prob_bw"):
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
            m_j = b.add_set_mass_inv_jigsaw("InvM", inv)
            eta_j = b.add_set_rapidity_inv_jigsaw("InvEta", inv)
            b.add_inv_dependency_frame(eta_j, x, 0)
            _ = m_j

            if kind == "min_mass_diff":
                sp = b.add_min_mass_diff_inv_jigsaw("InvSplit", inv, n_pairs=2)
            else:
                sp = b.add_max_prob_bw_inv_jigsaw("InvSplit", inv, [173.0, 173.0], [1.5, 1.5])
            b.add_inv_visible_frame(sp, va, 0)
            b.add_inv_visible_frame(sp, vb, 1)
            b.add_inv_invisible_frame(sp, ia, 0)
            b.add_inv_invisible_frame(sp, ib, 1)

            tree = b.build()
            solved = tree.analyze(
                visible={va: (80.0, 0.2, 0.3, 5.0), vb: (70.0, -0.3, 2.7, 5.0)},
                invisible_met={inv: (110.0, -1.4)},
            )
            self.assertGreater(solved.mass(xa), 0.0)
            self.assertGreater(solved.mass(xb), 0.0)

        # 2. MinMassChi2Comb, MinMassDiffComb, MaxProbBreitWignerComb + tags + beam search
        for kind in ("chi2", "diff", "bw"):
            b = hep_rjr.TreeBuilder("LAB")
            b.set_max_combinatoric_trials(10_000)
            x = b.add_decay_frame("X", b.lab_frame)
            xa = b.add_decay_frame("Xa", x)
            xb = b.add_decay_frame("Xb", x)
            va = b.add_visible_frame("Va", xa)
            vb = b.add_visible_frame("Vb", xb)

            cg = b.add_combinatoric_group("JETS")
            b.add_frame_to_group(cg, va)
            b.add_frame_to_group(cg, vb)
            b.set_min_elements(cg, va, 2, exclusive=True)
            b.set_min_elements(cg, vb, 2, exclusive=True)

            if kind == "chi2":
                cj = b.add_min_mass_chi2_comb_jigsaw("C", cg, 2, 2, [80.4, 80.4], [10.0, 10.0])
            elif kind == "diff":
                cj = b.add_min_mass_diff_comb_jigsaw("C", cg, 2, 2)
            else:
                cj = b.add_max_prob_bw_comb_jigsaw("C", cg, 2, 2, [80.4, 80.4], [2.1, 2.1])

            b.add_comb_frame(cj, va, 0)
            b.add_comb_frame(cj, vb, 1)
            b.add_object_frame(cj, va, 0)
            b.add_object_frame(cj, vb, 1)
            b.set_comb_required_tags(cj, 0, 0b01)
            b.set_comb_forbidden_tags(cj, 1, 0b10)
            b.set_comb_search_mode(cj, "beam", beam_width=8)

            tree = b.build()
            self.assertEqual(tree.max_combinatoric_trials, 10_000)
            ev = hep_rjr.EventData()
            ev.add_combinatoric(cg, (60.0, 0.2, 0.1, 5.0), charge=hep_rjr.Charge(2, 3), tags=0b11)
            ev.add_combinatoric(cg, (55.0, -0.3, 1.0, 5.0), charge=hep_rjr.Charge(-1, 3), tags=0b01)
            ev.add_combinatoric(cg, (65.0, 0.4, -2.2, 5.0), charge=hep_rjr.Charge(2, 3), tags=0b00)
            ev.add_combinatoric(cg, (50.0, -0.2, -1.2, 5.0), charge=hep_rjr.Charge(-1, 3), tags=0b00)
            solved = tree.analyze(ev)
            va_elems = solved.frame_elements(cg, va)
            vb_elems = solved.frame_elements(cg, vb)
            self.assertEqual(len(va_elems), 2)
            self.assertEqual(len(vb_elems), 2)
            # Element 0 has tag 0b10 (forbidden in slot 1), so MUST land in Va (slot 0)
            self.assertIn(0, va_elems)
            self.assertNotIn(0, vb_elems)

    def test_python_custom_invisible_and_combinatoric_rules(self):
        # Custom invisible rule: split parent 50/50 in parent frame, with custom minimum_mass!
        inv_calls = []

        def custom_inv_min_mass(ctx: hep_rjr.InvisibleRuleContext) -> float:
            self.assertEqual(ctx.n_children(), 2)
            self.assertEqual(ctx.n_visible(), 2)
            m0 = ctx.child_minimum_mass(0)
            m1 = ctx.child_minimum_mass(1)
            _ = ctx.visible(0)
            _ = ctx.visible_parts(0)
            _ = ctx.mass_frames(0)
            _ = ctx.mass_frame_parts(0)
            return m0 + m1 + 5.0

        def custom_inv_solve(ctx: hep_rjr.InvisibleRuleContext):
            inv_calls.append(ctx.n_children())
            p = ctx.parent()
            return [0.5 * p, 0.5 * p]

        # Custom combinatoric metric rule: minimize |m(Va) - m(Vb)|
        metric_calls = []

        def custom_comb_metric(ctx: hep_rjr.CombinatoricRuleContext) -> float:
            metric_calls.append(ctx.n_partitions())
            _ = ctx.object(0)
            _ = ctx.object_parts(0)
            _ = ctx.partition_parts(0)
            _ = ctx.object_charge(0)
            _ = ctx.partition_charge(0)
            _ = ctx.partition_tags(0)
            _ = ctx.partition_tags_union(0)
            _ = ctx.is_transverse()
            _ = ctx.transverse_axis()
            return abs(ctx.partition(0).m - ctx.partition(1).m)

        b = hep_rjr.TreeBuilder("LAB")
        x = b.add_decay_frame("X", b.lab_frame)
        xa = b.add_decay_frame("Xa", x)
        xb = b.add_decay_frame("Xb", x)
        va = b.add_visible_frame("Va", xa)
        vb = b.add_visible_frame("Vb", xb)
        ia = b.add_invisible_frame("Ia", xa)
        ib = b.add_invisible_frame("Ib", xb)
        b.set_invisible_min_mass(ia, 10.0)
        b.set_invisible_min_mass(ib, 15.0)

        cg = b.add_combinatoric_group("VIS")
        b.add_frame_to_group(cg, va)
        b.add_frame_to_group(cg, vb)
        b.set_min_elements(cg, va, 2, exclusive=True)
        b.set_min_elements(cg, vb, 2, exclusive=True)
        cj = b.add_combinatoric_jigsaw("CustomComb", cg, 2, 2, custom_comb_metric)
        b.add_comb_frame(cj, va, 0)
        b.add_comb_frame(cj, vb, 1)
        b.add_object_frame(cj, va, 0)
        b.add_object_frame(cj, vb, 1)

        inv = b.add_invisible_group("INV")
        b.add_frame_to_group(inv, ia)
        b.add_frame_to_group(inv, ib)
        b.add_set_mass_inv_jigsaw("InvM", inv)
        eta_j = b.add_set_rapidity_inv_jigsaw("InvEta", inv)
        b.add_inv_visible_frame(eta_j, x, 0)
        sp = b.add_invisible_jigsaw(
            "CustomInv",
            inv,
            2,
            2,
            custom_inv_solve,
            minimum_mass=custom_inv_min_mass,
            uses_mass_frames=True,
            depends_on_child_minimum_masses=True,
        )
        b.add_inv_visible_frame(sp, va, 0)
        b.add_inv_visible_frame(sp, vb, 1)
        b.add_inv_mass_frame(sp, va, 0)
        b.add_inv_mass_frame(sp, vb, 1)
        b.add_inv_invisible_frame(sp, ia, 0)
        b.add_inv_invisible_frame(sp, ib, 1)

        tree = b.build()
        solved = tree.analyze(
            combinatoric={
                cg: [
                    (70.0, 0.2, 0.1, 5.0),
                    (60.0, -0.1, 0.9, 5.0),
                    (65.0, 0.3, -2.3, 5.0),
                    (55.0, -0.2, -1.4, 5.0),
                ]
            },
            invisible_met={inv: (100.0, -1.2)},
        )
        self.assertGreater(len(inv_calls), 0)
        self.assertGreater(len(metric_calls), 0)
        # 50/50 split -> Ia and Ib have identical lab four-vectors
        p_ia = solved.four_vector(ia)
        p_ib = solved.four_vector(ib)
        self.assertAlmostEqual(p_ia.px, p_ib.px, places=10)
        self.assertAlmostEqual(p_ia.py, p_ib.py, places=10)
        self.assertAlmostEqual(p_ia.e, p_ib.e, places=10)
        # Minimum mass of I = 10 + 15 + 5 = 30 GeV
        self.assertAlmostEqual((p_ia + p_ib).m, 30.0, places=9)

    def test_python_custom_combinatoric_solve_algorithm(self):
        # Custom solve(ctx) that calls ctx.try_assignment(...) directly!
        seen_trials = []

        def custom_solve(ctx: hep_rjr.CombinatoricSolveContext):
            self.assertEqual(ctx.n_inputs(), 3)
            self.assertEqual(ctx.n_partitions(), 2)
            self.assertEqual(len(ctx.input_elements()), 3)
            self.assertEqual(len(ctx.child_constraints()), 2)
            best = None
            best_score = float("inf")
            for cand in ([0, 0, 1], [0, 1, 0], [1, 0, 0]):
                score = ctx.try_assignment(cand)
                if score is not None:
                    seen_trials.append((cand, score))
                    if score < best_score:
                        best_score = score
                        best = cand
            return best

        b = hep_rjr.TreeBuilder("LAB")
        x = b.add_decay_frame("X", b.lab_frame)
        va = b.add_visible_frame("Va", x)
        vb = b.add_visible_frame("Vb", x)
        cg = b.add_combinatoric_group("G")
        b.add_frame_to_group(cg, va)
        b.add_frame_to_group(cg, vb)
        b.set_min_elements(cg, va, 1)
        b.set_min_elements(cg, vb, 1)
        cj = b.add_combinatoric_jigsaw(
            "CustomSolve",
            cg,
            2,
            2,
            evaluate=lambda ctx: ctx.partition(0).m2 + ctx.partition(1).m2,
            solve=custom_solve,
        )
        b.add_comb_frame(cj, va, 0)
        b.add_comb_frame(cj, vb, 1)
        b.add_object_frame(cj, va, 0)
        b.add_object_frame(cj, vb, 1)

        tree = b.build()
        solved = tree.analyze(
            combinatoric={
                cg: [
                    (80.0, 0.1, 0.0, 5.0),
                    (75.0, 0.2, 0.2, 5.0),
                    (90.0, -0.3, 3.0, 5.0),
                ]
            }
        )
        self.assertEqual(len(seen_trials), 3)
        # Jets 0 and 1 are collinear (dphi=0.2), jet 2 is back-to-back -> [0, 0, 1] minimizes m^2
        self.assertEqual(solved.frame_elements(cg, va), [0, 1])
        self.assertEqual(solved.frame_elements(cg, vb), [2])


class TestTopologiesSerializationWorkspaceAndBatch(unittest.TestCase):
    def test_all_prebuilt_topologies_and_handles(self):
        t_t0, h_t0 = hep_rjr.jets_leps_isr_with_handles()
        self.assertEqual(h_t0.lab, t_t0.lab_frame)
        self.assertIn("lab", h_t0.to_dict())

        t_t1, h_t1 = hep_rjr.leps_isr_with_handles()
        self.assertEqual(h_t1.lab, t_t1.lab_frame)

        t_cb, h_cb = hep_rjr.pair_production_contraboost(10.0, 10.0)
        t_mm, h_mm = hep_rjr.pair_production_min_masses_sq(10.0, 10.0)
        self.assertEqual(h_cb.to_dict().keys(), h_mm.to_dict().keys())

        ev_pair = (
            hep_rjr.EventData()
            .set_visible(h_cb.va, (90.0, 0.3, 0.4, 0.0))
            .set_visible(h_cb.vb, (85.0, -0.4, 2.7, 0.0))
            .set_invisible_met(h_cb.inv, (120.0, -1.5))
        )
        s_cb = t_cb.analyze(ev_pair)
        s_mm = t_mm.analyze(ev_pair)
        self.assertGreater(s_cb.mass(h_cb.x), 20.0)
        self.assertGreater(s_mm.mass(h_mm.x), 20.0)

        # Di-top dileptonic (with and without charge constraints)
        t_tt2l, h_tt2l = hep_rjr.di_top_dileptonic(use_charge_constraints=True)
        ev_tt2l = (
            hep_rjr.EventData()
            .set_combinatoric(
                h_tt2l.b_comb,
                [(80.0, 0.4, 0.3, 4.5), (75.0, -0.5, -2.4, 4.5)],
            )
            .set_combinatoric(
                h_tt2l.l_comb,
                [(50.0, 0.2, 0.8, 0.1), (45.0, -0.3, -2.0, 0.1)],
                charges=[1, -1],
            )
            .set_invisible_met(h_tt2l.inv, (95.0, 1.6))
        )
        s_tt2l = t_tt2l.analyze(ev_tt2l)
        self.assertGreater(s_tt2l.mass(h_tt2l.ta), 0.0)
        self.assertGreater(s_tt2l.mass(h_tt2l.tb), 0.0)
        self.assertEqual(s_tt2l.charge(h_tt2l.la), hep_rjr.Charge.from_int(1))
        self.assertEqual(s_tt2l.charge(h_tt2l.lb), hep_rjr.Charge.from_int(-1))

        # Di-top semileptonic
        t_tt1l, h_tt1l = hep_rjr.di_top_semileptonic()
        ev_tt1l = (
            hep_rjr.EventData()
            .set_visible(h_tt1l.lep, (55.0, 0.2, 0.6, 0.1))
            .set_combinatoric(
                h_tt1l.j_comb,
                [
                    (85.0, 0.4, 0.3, 5.0),
                    (80.0, -0.5, -2.4, 5.0),
                    (60.0, -0.2, -1.7, 5.0),
                    (55.0, -0.6, -2.8, 5.0),
                ],
            )
            .set_invisible_met(h_tt1l.inv, (70.0, 1.3))
        )
        s_tt1l = t_tt1l.analyze(ev_tt1l)
        self.assertGreater(s_tt1l.mass(h_tt1l.t_had), 0.0)
        self.assertGreater(s_tt1l.mass(h_tt1l.t_lep), 0.0)

        # Higgs -> tau tau (with and without ISR)
        t_h0, h_h0 = hep_rjr.higgs_to_tautau(with_isr=False)
        self.assertIsNone(h_h0.isr)
        self.assertIsNone(h_h0.cm)
        t_h1, h_h1 = hep_rjr.higgs_to_tautau(with_isr=True)
        self.assertIsNotNone(h_h1.isr)
        self.assertIsNotNone(h_h1.cm)
        s_h1 = t_h1.analyze(
            visible={
                h_h1.isr: (180.0, 0.1, 0.2, 10.0),
                h_h1.va: (45.0, -0.2, -2.6, 1.0),
                h_h1.vb: (40.0, 0.3, 2.8, 1.0),
            },
            invisible_met={h_h1.inv: (110.0, -3.0)},
        )
        self.assertGreater(s_h1.mass(h_h1.h), 0.0)

        # Gluino pair 4-jet
        t_gl, h_gl = hep_rjr.gluino_pair_4jet(min_lsp_mass=50.0)
        s_gl = t_gl.analyze(
            combinatoric={
                h_gl.j_comb: [
                    (200.0, 0.3, 0.4, 10.0),
                    (180.0, -0.2, 0.9, 10.0),
                    (190.0, 0.4, -2.5, 10.0),
                    (160.0, -0.3, -1.9, 10.0),
                ]
            },
            invisible_met={h_gl.inv: (250.0, 1.8)},
        )
        self.assertGreater(s_gl.mass(h_gl.ga), 50.0)

    def test_serialization_pickle_viz_workspace_and_new_frame_queries(self):
        import pickle

        tree, h = hep_rjr.pair_production_contraboost()
        # JSON + Spec JSON + Pickle round-trip
        j_str = tree.to_json(pretty=True)
        t_json = hep_rjr.LabTree.from_json(j_str)
        spec_str = tree.to_spec_json()
        t_spec = hep_rjr.LabTree.from_spec_json(spec_str)
        t_pkl = pickle.loads(pickle.dumps(tree))

        ev_by_id = (
            hep_rjr.EventData()
            .set_visible(h.va, (95.0, 0.3, 0.4, 0.0), charge=1)
            .set_visible(h.vb, (85.0, -0.4, 2.6, 0.0), charge=-1)
            .set_invisible_met(h.inv, (115.0, -1.3))
        )
        ev_by_name = (
            hep_rjr.EventData()
            .set_visible("Va", (95.0, 0.3, 0.4, 0.0), charge=1)
            .set_visible("Vb", (85.0, -0.4, 2.6, 0.0), charge=-1)
            .set_invisible_met("INV", (115.0, -1.3))
        )
        ws = tree.new_workspace()
        s_ref = tree.analyze_with(ws, ev_by_id)
        for other_tree in (t_json, t_pkl):
            s_o = other_tree.analyze(ev_by_id)
            self.assertEqual(s_o.mass("X"), s_ref.mass("X"))
            self.assertEqual(s_o.mass("Xa"), s_ref.mass("Xa"))
        s_spec = t_spec.analyze(ev_by_name)
        self.assertEqual(s_spec.mass("X"), s_ref.mass("X"))
        self.assertEqual(s_spec.mass("Xa"), s_ref.mass("Xa"))

        # Visualization exports
        dot = tree.to_dot()
        self.assertIn("digraph", dot)
        mmd = tree.to_mermaid()
        self.assertIn("flowchart", mmd)
        summ = tree.summary()
        self.assertIn("LAB", summ)
        s_dot = s_ref.to_dot()
        self.assertIn("digraph", s_dot)

        # New RestFrame queries on SolvedTree
        self.assertEqual(s_ref.depth("LAB"), 0)
        self.assertEqual(s_ref.depth("X"), 1)
        self.assertEqual(s_ref.depth("Va"), 3)
        self.assertEqual(s_ref.frame_depth("X", "Va"), 2)
        self.assertEqual(s_ref.frame_at_depth("X", 1, "Va"), h.xa)
        self.assertEqual(s_ref.sibling_frame("Xa"), h.xb)
        self.assertEqual(set(s_ref.visible_descendants("X")), {h.va, h.vb})
        self.assertEqual(set(s_ref.invisible_descendants("X")), {h.ia, h.ib})
        self.assertGreater(len(s_ref.descendant_frames("X")), 4)
        self.assertTrue(np.isfinite(s_ref.transverse_mass("X", "LAB")))
        self.assertTrue(np.isfinite(s_ref.transverse_momentum("X", "LAB")))
        self.assertTrue(np.isfinite(s_ref.delta_phi_invisible("X")))
        self.assertGreater(s_ref.sum_visible_momentum("X"), 0.0)
        self.assertGreater(s_ref.sum_invisible_momentum("X"), 0.0)
        self.assertEqual(s_ref.charge("X"), hep_rjr.Charge.from_int(0))

    def test_lab_tree_analyze_batch_events_and_columnar(self):
        tree, h = hep_rjr.pair_production_contraboost()
        va_list = [(90.0, 0.2, 0.3, 0.0), (110.0, -0.1, 1.0, 0.0), (75.0, 0.5, -0.8, 0.0)]
        vb_list = [(80.0, -0.3, 2.7, 0.0), (95.0, 0.2, -2.1, 0.0), (85.0, -0.4, 2.2, 0.0)]
        met_list = [(105.0, -1.4), (130.0, 2.5), (90.0, 0.6)]

        ev_datas = [
            hep_rjr.EventData()
            .set_visible("Va", va)
            .set_visible("Vb", vb)
            .set_invisible_met("INV", met)
            for va, vb, met in zip(va_list, vb_list, met_list)
        ]
        obs = {
            "m_x": ("mass", "X"),
            "m_xa": ("mass", "Xa"),
            "pt_x": ("pt", "X"),
            "cos_x": ("cos_decay_angle", "X"),
            "gamma_xa": ("gamma_in_parent", "Xa"),
        }

        res_seq = tree.analyze_batch(ev_datas, obs, parallel=False)
        res_par = tree.analyze_batch(ev_datas, obs, parallel=True)
        for k in ("valid", "m_x", "m_xa", "pt_x", "cos_x", "gamma_xa"):
            np.testing.assert_array_equal(res_seq[k], res_par[k])
        self.assertEqual(list(res_seq["valid"]), [True, True, True])

        # Exact parity with single-event analyze()
        for i, ev in enumerate(ev_datas):
            s = tree.analyze(ev)
            self.assertEqual(res_seq["m_x"][i], s.mass("X"))
            self.assertEqual(res_seq["m_xa"][i], s.mass("Xa"))

        # Columnar flat NumPy dict matches EventData list bit-for-bit!
        va_arr = np.array(va_list, dtype=np.float64)
        vb_arr = np.array(vb_list, dtype=np.float64)
        met_arr = np.array(met_list, dtype=np.float64)
        res_col = tree.analyze_batch(
            {"Va": va_arr, "Vb": vb_arr, "INV": met_arr}, obs, parallel=True
        )
        np.testing.assert_array_equal(res_col["m_x"], res_seq["m_x"])
        np.testing.assert_array_equal(res_col["m_xa"], res_seq["m_xa"])

        # Structured dict + Awkward columnar input
        if _has("awkward"):
            import awkward as ak

            va_ak = ak.Array(
                [{"pt": p[0], "eta": p[1], "phi": p[2], "mass": p[3]} for p in va_list]
            )
            vb_ak = ak.Array(
                [{"pt": p[0], "eta": p[1], "phi": p[2], "mass": p[3]} for p in vb_list]
            )
            met_ak = ak.Array([{"pt": m[0], "phi": m[1]} for m in met_list])
            res_ak = tree.analyze_batch(
                {"visible": {"Va": va_ak, "Vb": vb_ak}, "invisible_met": {"INV": met_ak}},
                obs,
                parallel=True,
            )
            np.testing.assert_array_equal(res_ak["m_x"], res_seq["m_x"])

        # Deterministic error + on_error="invalid"
        bad_va = va_arr.copy()
        bad_va[1, 0] = float("nan")
        bad_va[2, 0] = float("nan")
        with self.assertRaises(hep_rjr.RjrValueError) as ctx:
            tree.analyze_batch(
                {"Va": bad_va, "Vb": vb_arr, "INV": met_arr},
                obs,
                parallel=True,
                on_error="raise",
            )
        self.assertIn("event 1", str(ctx.exception))

        res_bad = tree.analyze_batch(
            {"Va": bad_va, "Vb": vb_arr, "INV": met_arr},
            obs,
            parallel=True,
            on_error="invalid",
        )
        self.assertEqual(list(res_bad["valid"]), [True, False, False])
        self.assertEqual(res_bad["m_x"][0], res_seq["m_x"][0])
        self.assertTrue(np.isnan(res_bad["m_x"][1]) and np.isnan(res_bad["m_x"][2]))


class TestGenModuleAndDiagnosticsIntegration(unittest.TestCase):
    def test_seeded_rng_and_momentum_spec(self):
        import hep_rjr.gen as rjr_gen

        self.assertIs(rjr_gen, hep_rjr.gen)
        r1 = rjr_gen.SeededRng(42)
        r2 = r1.copy()
        self.assertEqual(r1, r2)
        self.assertEqual(r1.next_u64(), r2.next_u64())
        self.assertEqual(r1.uniform01(), r2.uniform01())
        self.assertEqual(r1.normal(0.0, 1.0), r2.normal(0.0, 1.0))
        self.assertEqual(r1.exponential(10.0), r2.exponential(10.0))
        bw1 = r1.breit_wigner(91.2, 2.5, 60.0, 120.0)
        bw2 = r2.breit_wigner(91.2, 2.5, 60.0, 120.0)
        self.assertEqual(bw1, bw2)
        self.assertTrue(60.0 <= bw1 <= 120.0)

        spec = rjr_gen.MomentumSpec.uniform(-1.0, 1.0)
        self.assertEqual(spec.kind, "uniform")
        v = spec.sample(r1)
        self.assertTrue(-1.0 <= v <= 1.0)

    def test_gen_tree_truth_to_reco_and_diagnostics(self):
        import pickle
        from hep_rjr import gen

        # Build a ppLabGen symmetric pair-production generator tree with Breit-Wigner resonances
        gb = gen.GenTreeBuilder("LAB", sqrt_s=13000.0)
        x = gb.add_decay_frame("X", gb.lab_frame, 1000.0)
        xa = gb.add_resonance_frame("Xa", x, 400.0, 15.0)
        xb = gb.add_resonance_frame("Xb", x, 400.0, 15.0)
        gb.set_resonance_mass_range(xa, 250.0, 490.0)
        gb.set_resonance_mass_range(xb, 250.0, 490.0)
        va = gb.add_visible_frame("Va", xa, 0.0)
        ia = gb.add_invisible_frame("Ia", xa, 100.0)
        vb = gb.add_visible_frame("Vb", xb, 0.0)
        ib = gb.add_invisible_frame("Ib", xb, 100.0)
        gb.set_visible_charge(va, hep_rjr.Charge(1, 1))
        gb.set_visible_charge(vb, hep_rjr.Charge(-1, 1))
        gb.set_visible_tags(va, 0b01)
        gb.set_visible_tags(vb, 0b10)
        gb.set_lab_pt(gen.MomentumSpec.exponential(80.0))
        gtree = gb.build()

        self.assertEqual(gtree.pp_sqrt_s, 13000.0)
        self.assertEqual(gtree.frame_by_name("Xa"), xa)
        self.assertEqual(gtree.frame_info("Xa")["kind"], "ResonanceGen")

        # JSON & pickle round-trip
        gtree_pkl = pickle.loads(pickle.dumps(gtree))
        evs_seq = gtree.generate_batch(40, seed=777, parallel=False)
        evs_par = gtree_pkl.generate_batch(40, seed=777, parallel=True)
        self.assertEqual(len(evs_seq), 40)
        for a, b in zip(evs_seq, evs_par):
            self.assertEqual(a.four_vector("Va"), b.four_vector("Va"))
            self.assertEqual(a.met(), b.met())
            self.assertAlmostEqual(a.mass("X"), 1000.0, places=9)
            self.assertEqual(a.charge("Va"), hep_rjr.Charge(1, 1))
            self.assertEqual(a.tags("Vb"), 0b10)

        # Map truth -> reconstruction (PairProduction ContraBoost + Gluino 4-jet combinatorics)
        reco_tree, h = hep_rjr.pair_production_contraboost(100.0, 100.0)
        mapping = (
            gen.EventMapping(gtree, reco_tree)
            .map_visible("Va", "Va")
            .map_visible("Vb", "Vb")
            .map_invisible("INV", ["Ia", "Ib"])
        )
        truth_mx = np.empty(len(evs_seq), dtype=np.float64)
        reco_mx = np.empty(len(evs_seq), dtype=np.float64)
        ws = reco_tree.new_workspace()
        for idx, gev in enumerate(evs_seq):
            mapped = gev.to_event_data(mapping)
            solved = reco_tree.analyze_with(ws, mapped.event)
            truth_mx[idx] = gev.mass("X")
            reco_mx[idx] = solved.mass(h.x)
        self.assertTrue(np.all(np.isfinite(reco_mx)))
        self.assertTrue(np.all(reco_mx > 0.0))

        # Combinatoric truth efficiency on a 4-jet gluino pair tree
        gb4 = gen.GenTreeBuilder("LAB")
        gx = gb4.add_decay_frame("X", gb4.lab_frame, 1200.0)
        gga = gb4.add_decay_frame("Ga", gx, 500.0)
        ggb = gb4.add_decay_frame("Gb", gx, 500.0)
        gj1 = gb4.add_visible_frame("j1", gga, 5.0)
        gj2 = gb4.add_visible_frame("j2", gga, 5.0)
        gxa = gb4.add_invisible_frame("Xa", gga, 100.0)
        gj3 = gb4.add_visible_frame("j3", ggb, 5.0)
        gj4 = gb4.add_visible_frame("j4", ggb, 5.0)
        gxb = gb4.add_invisible_frame("Xb", ggb, 100.0)
        gb4.set_lab_pt(("exponential", 40.0))
        gt4 = gb4.build()

        gl_tree, gh = hep_rjr.gluino_pair_4jet(min_lsp_mass=100.0)
        map4 = (
            gen.EventMapping(gt4, gl_tree)
            .map_combinatoric(
                gh.j_comb,
                [(gj1, gh.ja), (gj2, gh.ja), (gj3, gh.jb), (gj4, gh.jb)],
                sort_by_pt=True,
            )
            .map_invisible(gh.inv, [gxa, gxb])
        )
        evs4 = gt4.generate_batch(30, seed=1234, parallel=True)
        matches = []
        pt_x = []
        ws4 = gl_tree.new_workspace()
        for gev in evs4:
            mev = gev.to_event_data(map4)
            s4 = gl_tree.analyze_with(ws4, mev.event)
            self.assertEqual(len(mev.truth_group_assignments), 1)
            ok = mev.matches_group_up_to_swap(s4, gh.j_comb, [(gh.ja, gh.jb)])
            matches.append(ok)
            pt_x.append(gev.four_vector("X").pt)
        self.assertGreater(sum(matches), 0)

        # End-to-end diagnostics integration when hep-fig is installed
        if _has("hep_fig"):
            res_plot = hep_rjr.diagnostics.resolution_profile(truth_mx, reco_mx, bins=5)
            eff_plot = hep_rjr.diagnostics.combinatoric_efficiency(
                np.asarray(matches, dtype=bool), np.asarray(pt_x), bins=5
            )
            self.assertIsNotNone(res_plot)
            self.assertIsNotNone(eff_plot)


class TestRuntimeVsStubAndPackagingConsistency(unittest.TestCase):
    def test_init_pyi_matches_runtime_exports_classes_and_signatures(self):
        import ast
        import inspect
        import pathlib

        pyi_path = (
            pathlib.Path(hep_rjr.__file__).resolve().parent / "__init__.pyi"
        )
        tree = ast.parse(pyi_path.read_text(encoding="utf-8"))

        # Collect top-level declarations from __init__.pyi
        stub_classes: dict[str, ast.ClassDef] = {}
        stub_funcs: dict[str, ast.FunctionDef] = {}
        stub_names: set[str] = set()

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                stub_classes[node.name] = node
                stub_names.add(node.name)
            elif isinstance(node, ast.FunctionDef):
                stub_funcs[node.name] = node
                stub_names.add(node.name)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                stub_names.add(node.target.id)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    stub_names.add(alias.asname or alias.name)

        # 1. Every symbol in hep_rjr.__all__ must be declared in __init__.pyi
        runtime_all = set(hep_rjr.__all__)
        missing_in_stub = runtime_all - stub_names
        self.assertEqual(
            missing_in_stub,
            set(),
            f"Runtime __all__ symbols missing from __init__.pyi: {sorted(missing_in_stub)}",
        )

        # Every declared class/function in __init__.pyi must exist at runtime
        for name in set(stub_classes) | set(stub_funcs):
            self.assertTrue(
                hasattr(hep_rjr, name),
                f"Stub symbol {name!r} in __init__.pyi does not exist at runtime",
            )

        def stub_arg_names(fn: ast.FunctionDef, *, drop_self: bool) -> list[str]:
            a = fn.args
            names = [p.arg for p in a.posonlyargs] + [p.arg for p in a.args] + [p.arg for p in a.kwonlyargs]
            if drop_self and names and names[0] in ("self", "cls"):
                names = names[1:]
            return names

        def check_class(cls_name: str, rt_cls: type, stub_cls: ast.ClassDef) -> None:
            stub_methods: dict[str, ast.FunctionDef] = {}
            stub_props: set[str] = set()
            stub_class_attrs: set[str] = set()
            for item in stub_cls.body:
                if isinstance(item, ast.FunctionDef):
                    is_prop = any(
                        (isinstance(d, ast.Name) and d.id == "property")
                        or (isinstance(d, ast.Attribute) and d.attr == "setter")
                        for d in item.decorator_list
                    )
                    if is_prop:
                        stub_props.add(item.name)
                    else:
                        stub_methods[item.name] = item
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    stub_class_attrs.add(item.target.id)

            stub_public = (set(stub_methods) | stub_props | stub_class_attrs) - {
                "__init__", "__eq__", "__ne__", "__hash__", "__add__", "__sub__",
                "__neg__", "__mul__", "__rmul__", "__len__", "__getitem__", "__iter__",
                "__float__", "__reduce__",
            }

            # Collect runtime public attributes defined on the class (skipping NamedTuple helpers & Exception base attrs)
            skip_attrs = {"count", "index", "add_note", "args", "with_traceback"}
            rt_public = {
                a for a in dir(rt_cls) if not a.startswith("_") and a not in skip_attrs
            }

            missing_members = rt_public - stub_public
            extra_members = stub_public - rt_public
            self.assertEqual(
                missing_members,
                set(),
                f"{cls_name}: runtime attributes missing from __init__.pyi: {sorted(missing_members)}",
            )
            self.assertEqual(
                extra_members,
                set(),
                f"{cls_name}: stale attributes in __init__.pyi missing at runtime: {sorted(extra_members)}",
            )

            # Check method parameter names for inspectable methods
            for mname, mnode in stub_methods.items():
                if mname.startswith("__"):
                    continue
                rt_attr = getattr(rt_cls, mname)
                try:
                    sig = inspect.signature(rt_attr)
                except (ValueError, TypeError):
                    continue
                is_static = any(
                    isinstance(d, ast.Name) and d.id == "staticmethod"
                    for d in mnode.decorator_list
                )
                rt_params = [
                    p.name
                    for p in sig.parameters.values()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                ]
                if not is_static and rt_params and rt_params[0] in ("self", "cls"):
                    rt_params = rt_params[1:]
                st_params = stub_arg_names(mnode, drop_self=not is_static)
                self.assertEqual(
                    st_params,
                    rt_params,
                    f"{cls_name}.{mname} parameter mismatch: stub={st_params} vs runtime={rt_params}",
                )

        # 2. Check all top-level exported classes
        for cname, cnode in stub_classes.items():
            if cname == "gen":
                continue
            check_class(cname, getattr(hep_rjr, cname), cnode)

        # 3. Check hep_rjr.gen submodule classes
        gen_stub_cls = stub_classes["gen"]
        gen_inner_classes = {
            item.name: item for item in gen_stub_cls.body if isinstance(item, ast.ClassDef)
        }
        self.assertEqual(set(gen_inner_classes), set(hep_rjr.gen.__all__))
        for gname, gnode in gen_inner_classes.items():
            check_class(f"gen.{gname}", getattr(hep_rjr.gen, gname), gnode)

        # 4. Check all top-level function parameter names
        for fname, fnode in stub_funcs.items():
            rt_fn = getattr(hep_rjr, fname)
            sig = inspect.signature(rt_fn)
            rt_params = [
                p.name
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            ]
            st_params = stub_arg_names(fnode, drop_self=False)
            self.assertEqual(
                st_params,
                rt_params,
                f"Function {fname} parameter mismatch: stub={st_params} vs runtime={rt_params}",
            )

    def test_packaging_metadata_and_notices(self):
        import pathlib

        py_root = pathlib.Path(hep_rjr.__file__).resolve().parents[2]
        pyproject = (py_root / "pyproject.toml").read_text(encoding="utf-8")
        self.assertNotIn("Operating System :: OS Independent", pyproject)
        self.assertIn("Operating System :: POSIX :: Linux", pyproject)
        self.assertIn("Operating System :: MacOS :: MacOS X", pyproject)
        self.assertIn("numpy>=1.26", pyproject)
        self.assertIn("THIRD-PARTY-NOTICES", pyproject)
        self.assertTrue((py_root / "THIRD-PARTY-NOTICES").is_file())


if __name__ == "__main__":
    unittest.main()
