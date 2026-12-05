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

        self.assertEqual(list(res_par.valid), [True, True, False, False])
        self.assertTrue(np.isnan(res_par.pt_isr[2]) and np.isnan(res_par.pt_isr[3]))

        for field in res_par._fields:
            a = getattr(res_par, field)
            b = getattr(res_seq, field)
            if isinstance(a, tuple):
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])
            else:
                np.testing.assert_array_equal(a, b)

        for ev in (0, 1):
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

        # Empty jets=None in high-level leps_isr
        res_no_jets = hep_rjr.leps_isr(
            None,
            (l_off, l_pt, l_eta, l_phi, l_m),
            (m_pt, m_phi),
        )
        self.assertEqual(list(res_no_jets.valid), [True, True, False, False])
        self.assertEqual(res_no_jets.m_perp[1], res_par.m_perp[1])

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

        # t=1 Leps_ISR with Awkward
        res_t1 = hep_rjr.leps_isr(jets_ak, leps_ak, met_ak)
        self.assertIsInstance(res_t1.index_lep_a, ak.Array)
        self.assertEqual(list(ak.to_numpy(res_t1.valid)), [True, True, False, False])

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

        tr = hep_rjr.trace_jets_leps_isr([(100.0, 0.0, 0.0, 10.0)], [], (100.0, 3.0))
        with self.assertRaises(ValueError):
            tr.four_vector_in("NO_SUCH_FRAME", "LAB")


if __name__ == "__main__":
    unittest.main()
