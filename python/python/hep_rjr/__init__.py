"""Fast, deterministic, inspectable Recursive Jigsaw Reconstruction (RJR).

Wraps the Rust ``hep-rjr`` engine with zero-copy NumPy, Awkward Array, and PyArrow adapters.
Columnar batch kernels release the Python GIL so Rayon thread parallelism scales across cores,
widening contiguous ``float32`` NanoAOD branches losslessly to ``float64`` in registers without
allocating intermediate copies.
"""

from __future__ import annotations

from collections.abc import Mapping
import sys
from typing import Any, Literal, NamedTuple

import numpy as _np

from . import _hep_rjr as _ext
from ._hep_rjr import (
    DEFAULT_MAX_TRIALS,
    MAX_JETS,
    MAX_LEPTONS,
    Charge,
    CombinatoricObject,
    CombinatoricRuleContext,
    CombinatoricSolveContext,
    DiTopDileptonicHandles,
    DiTopSemileptonicHandles,
    EngineTrace,
    EngineWorkspace,
    EventData,
    EventTrace,
    FourVector,
    GluinoPairHandles,
    HiggsToTauTauHandles,
    InvisibleRuleContext,
    JetsLepsIsrEvent,
    JetsLepsIsrHandles,
    JetsLepsIsrSolver,
    LabTree,
    LepsIsrEvent,
    LepsIsrHandles,
    LepsIsrSolver,
    PairProductionHandles,
    RjrValueError,
    SolvedTree,
    TreeBuilder,
    UnknownIdError,
    Vec3,
    __version__,
    gen,
    jets_leps_isr_event,
    leps_isr_event,
    override_jets_leps_isr,
    trace_jets_leps_isr,
)

# Register the compiled `hep_rjr.gen` submodule in sys.modules so
# `import hep_rjr.gen` and `from hep_rjr.gen import GenTreeBuilder` work directly.
sys.modules.setdefault(f"{__name__}.gen", gen)


# Convenience top-level aliases for prebuilt topology factories
def jets_leps_isr_with_handles() -> tuple[LabTree, JetsLepsIsrHandles]:
    """Builds the general-engine ``JetsLeps_ISR`` tree paired with typed handles."""
    return LabTree.jets_leps_isr_with_handles()


def leps_isr_with_handles() -> tuple[LabTree, LepsIsrHandles]:
    """Builds the general-engine ``Leps_ISR`` tree paired with typed handles."""
    return LabTree.leps_isr_with_handles()


def pair_production_contraboost(
    min_mass_ia: float = 0.0,
    min_mass_ib: float = 0.0,
) -> tuple[LabTree, PairProductionHandles]:
    """Builds a symmetric pair-production ``X -> Xa(Va Ia) + Xb(Vb Ib)`` ContraBoost tree."""
    return LabTree.pair_production_contraboost(min_mass_ia, min_mass_ib)


def pair_production_min_masses_sq(
    min_mass_ia: float = 0.0,
    min_mass_ib: float = 0.0,
) -> tuple[LabTree, PairProductionHandles]:
    """Builds a symmetric pair-production ``X -> Xa(Va Ia) + Xb(Vb Ib)`` MinMassesSq tree."""
    return LabTree.pair_production_min_masses_sq(min_mass_ia, min_mass_ib)


def di_top_dileptonic(
    use_charge_constraints: bool = False,
) -> tuple[LabTree, DiTopDileptonicHandles]:
    """Builds a dileptonic ``ttbar`` tree with b-jet combinatorics and ContraBoost split."""
    return LabTree.di_top_dileptonic(use_charge_constraints)


def di_top_semileptonic() -> tuple[LabTree, DiTopSemileptonicHandles]:
    """Builds a semileptonic ``ttbar`` tree with jet combinatorics and single-neutrino recoil."""
    return LabTree.di_top_semileptonic()


def higgs_to_tautau(
    with_isr: bool = False,
) -> tuple[LabTree, HiggsToTauTauHandles]:
    """Builds a ``H -> tau tau`` tree, optionally preceded by an ISR recoil frame."""
    return LabTree.higgs_to_tautau(with_isr)


def gluino_pair_4jet(
    min_lsp_mass: float = 0.0,
) -> tuple[LabTree, GluinoPairHandles]:
    """Builds a 4-jet gluino pair-production tree with jet hemisphere combinatorics."""
    return LabTree.gluino_pair_4jet(min_lsp_mass)


__all__ = [
    "__version__",
    "MAX_JETS",
    "MAX_LEPTONS",
    "DEFAULT_MAX_TRIALS",
    "RjrValueError",
    "UnknownIdError",
    "Charge",
    "FourVector",
    "Vec3",
    "JetsLepsIsrResult",
    "LepsIsrResult",
    "JetsLepsIsrEvent",
    "LepsIsrEvent",
    "JetsLepsIsrSolver",
    "LepsIsrSolver",
    "EventTrace",
    "CombinatoricObject",
    "EventData",
    "EngineWorkspace",
    "InvisibleRuleContext",
    "CombinatoricRuleContext",
    "CombinatoricSolveContext",
    "TreeBuilder",
    "LabTree",
    "SolvedTree",
    "EngineTrace",
    "JetsLepsIsrHandles",
    "LepsIsrHandles",
    "PairProductionHandles",
    "DiTopDileptonicHandles",
    "DiTopSemileptonicHandles",
    "HiggsToTauTauHandles",
    "GluinoPairHandles",
    "jets_leps_isr_with_handles",
    "leps_isr_with_handles",
    "pair_production_contraboost",
    "pair_production_min_masses_sq",
    "di_top_dileptonic",
    "di_top_semileptonic",
    "higgs_to_tautau",
    "gluino_pair_4jet",
    "jets_leps_isr",
    "jets_leps_isr_batch",
    "leps_isr",
    "leps_isr_batch",
    "jets_leps_isr_event",
    "solve_jets_leps_isr",
    "leps_isr_event",
    "trace_jets_leps_isr",
    "override_jets_leps_isr",
    "to_awkward",
    "to_arrow",
    "gen",
    "diagnostics",
]


_T0_FLAT_FIELDS = (
    "valid",
    "pt_isr",
    "r_isr",
    "m_perp",
    "gamma_t",
    "pt_cm",
    "pz_cm",
    "dphi_cm_i",
    "dphi_met_v",
    "lephad_e_ratio",
    "lead_sjet_pt45",
    "b_side_is_a",
    "n_jet_isr",
    "n_jet_s",
    "n_jet_a",
    "n_jet_b",
    "n_bjet_isr",
    "n_bjet_s",
    "n_bjet_a",
    "n_bjet_b",
    "n_lep_s",
    "n_lep_a",
    "n_lep_b",
    "eta_cm",
    "phi_cm",
    "m_cm",
    "cos_cm",
    "dphi_cm",
    "p_s",
    "m_s",
    "cos_s",
    "dphi_s",
    "dphi_si",
    "pt_s",
    "eta_s",
    "phi_s",
    "pz_s",
    "m_x2a",
    "m_x2b",
    "m_v",
    "m_va",
    "m_vb",
    "m_ja",
    "m_jb",
    "m_la",
    "m_lb",
    "cos_ja",
    "cos_jb",
    "cos_la",
    "cos_lb",
    "p_isr",
    "m_isr",
    "r_isr_t",
    "p_x2",
    "p_x2_boost_t",
    "m_x2a_boost_t",
    "m_x2b_boost_t",
    "m_s_perp_cm0",
    "m_a_perp_cm0",
    "m_b_perp_cm0",
    "m_q_perp_cm0",
    "gamma_perp_cm0",
    "m_s_cm0",
    "m_a_cm0",
    "m_b_cm0",
    "m_q_cm0",
    "gamma_cm0",
    "m_qv",
    "gamma_v",
    "cos_decay_angle_s",
    "cos_decay_angle_pa",
    "cos_decay_angle_pb",
    "e_lep_lab",
    "e_had_lab",
    "e_l",
    "e_j",
    "e_l_boost_t",
    "e_j_boost_t",
)

_T0_JAGGED_FIELDS = (
    "index_jet_isr",
    "index_jet_s",
    "index_jet_a",
    "index_jet_b",
    "index_lep_s",
    "index_lep_a",
    "index_lep_b",
)

_T1_FLAT_FIELDS = (
    "valid",
    "pt_isr",
    "r_isr",
    "m_perp",
    "gamma_t",
    "pt_cm",
    "pz_cm",
    "dphi_cm_i",
    "dphi_met_v",
    "m_s",
    "m_pa",
    "m_pb",
    "m_va",
    "m_vb",
    "m_a_ratio",
    "m_b_ratio",
    "m_qv",
    "gamma_v",
    "m_perp0",
    "gamma_t0",
    "b_side_is_a",
    "n_lep_a",
    "n_lep_b",
)

_T1_JAGGED_FIELDS = (
    "index_lep_a",
    "index_lep_b",
)


class JetsLepsIsrResult(NamedTuple):
    """Columnar output bundle for the ``JetsLeps_ISR`` ISR-recoil topology."""

    valid: Any
    # Primary kinematics
    pt_isr: Any
    r_isr: Any
    m_perp: Any
    gamma_t: Any
    pt_cm: Any
    pz_cm: Any
    dphi_cm_i: Any
    dphi_met_v: Any
    lephad_e_ratio: Any
    lead_sjet_pt45: Any
    b_side_is_a: Any
    # Jagged object indices (post-BSideIsA relabeling)
    index_jet_isr: Any
    index_jet_s: Any
    index_jet_a: Any
    index_jet_b: Any
    index_lep_s: Any
    index_lep_a: Any
    index_lep_b: Any
    # Multiplicities
    n_jet_isr: Any
    n_jet_s: Any
    n_jet_a: Any
    n_jet_b: Any
    n_bjet_isr: Any
    n_bjet_s: Any
    n_bjet_a: Any
    n_bjet_b: Any
    n_lep_s: Any
    n_lep_a: Any
    n_lep_b: Any
    # Extended t = 0 observables
    eta_cm: Any
    phi_cm: Any
    m_cm: Any
    cos_cm: Any
    dphi_cm: Any
    p_s: Any
    m_s: Any
    cos_s: Any
    dphi_s: Any
    dphi_si: Any
    pt_s: Any
    eta_s: Any
    phi_s: Any
    pz_s: Any
    m_x2a: Any
    m_x2b: Any
    m_v: Any
    m_va: Any
    m_vb: Any
    m_ja: Any
    m_jb: Any
    m_la: Any
    m_lb: Any
    cos_ja: Any
    cos_jb: Any
    cos_la: Any
    cos_lb: Any
    p_isr: Any
    m_isr: Any
    r_isr_t: Any
    p_x2: Any
    p_x2_boost_t: Any
    m_x2a_boost_t: Any
    m_x2b_boost_t: Any
    m_s_perp_cm0: Any
    m_a_perp_cm0: Any
    m_b_perp_cm0: Any
    m_q_perp_cm0: Any
    gamma_perp_cm0: Any
    m_s_cm0: Any
    m_a_cm0: Any
    m_b_cm0: Any
    m_q_cm0: Any
    gamma_cm0: Any
    m_qv: Any
    gamma_v: Any
    cos_decay_angle_s: Any
    cos_decay_angle_pa: Any
    cos_decay_angle_pb: Any
    e_lep_lab: Any
    e_had_lab: Any
    e_l: Any
    e_j: Any
    e_l_boost_t: Any
    e_j_boost_t: Any


class LepsIsrResult(NamedTuple):
    """Columnar output bundle for the leptonic ``Leps_ISR`` ISR-recoil topology."""

    valid: Any
    pt_isr: Any
    r_isr: Any
    m_perp: Any
    gamma_t: Any
    pt_cm: Any
    pz_cm: Any
    dphi_cm_i: Any
    dphi_met_v: Any
    m_s: Any
    m_pa: Any
    m_pb: Any
    m_va: Any
    m_vb: Any
    m_a_ratio: Any
    m_b_ratio: Any
    m_qv: Any
    gamma_v: Any
    m_perp0: Any
    gamma_t0: Any
    b_side_is_a: Any
    index_lep_a: Any
    index_lep_b: Any
    n_lep_a: Any
    n_lep_b: Any


# ---------------------------------------------------------------------------
# Internal optional adapters (zero-copy for NumPy, Awkward Array, PyArrow)
# ---------------------------------------------------------------------------


def _needs(module: str, what: str):
    try:
        return __import__(module)
    except ImportError:
        raise ImportError(f"{what} needs {module}: pip install {module}") from None


def _is_awkward(x: Any) -> bool:
    ak = sys.modules.get("awkward")
    return ak is not None and isinstance(x, ak.Array)


def _is_arrow(x: Any) -> bool:
    pa = sys.modules.get("pyarrow")
    return pa is not None and isinstance(x, (pa.Array, pa.ChunkedArray))


def _reject_masked_numpy(x: Any, label: str = "input") -> Any:
    if _np.ma.isMaskedArray(x):
        if _np.any(_np.ma.getmaskarray(x)):
            raise RjrValueError(
                f"{label}: masked NumPy arrays containing masked entries are not supported"
            )
        return _np.asarray(x.data)
    return x


def _as_numpy_checked(x: Any, label: str = "input", *, dtype: Any = None) -> _np.ndarray:
    x = _reject_masked_numpy(x, label)
    return _np.asarray(x) if dtype is None else _np.asarray(x, dtype=dtype)


def _strip_awkward_options_flat(x: Any, label: str = "input") -> Any:
    import awkward as ak

    layout = x.layout
    if isinstance(layout, (ak.contents.NumpyArray, ak.contents.EmptyArray)):
        return x
    if layout.is_option:
        if bool(ak.any(ak.is_none(x, axis=0))):
            raise RjrValueError(
                f"{label}: Awkward Array contains null (None) entries, which are not supported"
            )
        x = ak.drop_none(x, axis=0)
    return x


def _strip_awkward_options_jagged(x: Any, label: str = "input") -> Any:
    import awkward as ak

    layout = x.layout
    if isinstance(layout, (ak.contents.ListOffsetArray, ak.contents.RegularArray)):
        content = layout.content
        if isinstance(content, (ak.contents.NumpyArray, ak.contents.EmptyArray)):
            return x
    if isinstance(layout, ak.contents.NumpyArray) and layout.data.ndim == 2:
        return x

    if layout.is_option:
        if bool(ak.any(ak.is_none(x, axis=0))):
            raise RjrValueError(
                f"{label}: Awkward Array contains list-level null (None) entries, which are not supported"
            )
        x = ak.drop_none(x, axis=0)
        layout = x.layout

    # Check element-level option wrapper (even under ListArray / IndexedArray / RegularArray).
    has_inner_opt = bool(getattr(getattr(layout, "content", None), "is_option", False))
    if has_inner_opt or bool(ak.any(ak.is_none(x, axis=-1))):
        if bool(ak.any(ak.is_none(x, axis=-1))):
            raise RjrValueError(
                f"{label}: Awkward Array contains element-level null (None) entries, which are not supported"
            )
        x = ak.drop_none(x, axis=-1)
    return x


def _is_jagged_input(x: Any) -> bool:
    if isinstance(x, tuple) and len(x) == 2:
        return True
    if _is_awkward(x):
        return x.ndim >= 2
    if _is_arrow(x):
        import pyarrow as pa

        t = x.type if isinstance(x, pa.ChunkedArray) else getattr(x, "type", None)
        return t is not None and (pa.types.is_list(t) or pa.types.is_large_list(t))
    return isinstance(x, _np.ndarray) and x.ndim == 2


def _normalize_offsets(off: _np.ndarray) -> _np.ndarray:
    off64 = _as_numpy_checked(off, "offsets", dtype=_np.int64)
    if len(off64) == 0:
        return _np.zeros(1, dtype=_np.int64)
    base = int(off64[0])
    return off64 if base == 0 else off64 - base


def _extract_active(off: _np.ndarray, vals: _np.ndarray) -> _np.ndarray:
    if len(off) == 0:
        return vals[:0]
    start = int(off[0])
    stop = int(off[-1])
    if start < 0 or stop < start or stop > len(vals):
        raise RjrValueError(
            f"jagged offsets slice [{start}:{stop}] out of bounds for values of length {len(vals)}"
        )
    return vals[start:stop]


def _as_jagged(x: Any, *, default_empty_dtype=_np.float64, label: str = "input"):
    """Extracts ``(offsets, values, kind)`` from an Awkward Array, PyArrow List/LargeListArray,
    ``(offsets, values)`` tuple, or 2D NumPy array without copying contiguous buffers."""
    if isinstance(x, tuple) and len(x) == 2:
        return (
            _as_numpy_checked(x[0], f"{label}.offsets"),
            _as_numpy_checked(x[1], f"{label}.values"),
            "numpy",
        )

    if _is_awkward(x):
        import awkward as ak

        x = _strip_awkward_options_jagged(x, label)
        layout = x.layout
        if isinstance(layout, ak.contents.ListOffsetArray):
            content = layout.content
            if isinstance(content, ak.contents.NumpyArray) and content.data.ndim == 1:
                return _np.asarray(layout.offsets.data), _np.asarray(content.data), "awkward"
            if isinstance(content, ak.contents.EmptyArray):
                return (
                    _np.asarray(layout.offsets.data),
                    _np.empty(0, dtype=default_empty_dtype),
                    "awkward",
                )
        elif isinstance(layout, ak.contents.RegularArray):
            content = layout.content
            n_ev = layout.length
            size = layout.size
            if isinstance(content, ak.contents.NumpyArray) and content.data.ndim == 1:
                offsets = _np.arange(n_ev + 1, dtype=_np.int64) * size
                return offsets, _np.asarray(content.data)[: n_ev * size], "awkward"
            if isinstance(content, ak.contents.EmptyArray):
                offsets = _np.arange(n_ev + 1, dtype=_np.int64) * size
                return offsets, _np.empty(0, dtype=default_empty_dtype), "awkward"
        elif isinstance(layout, ak.contents.NumpyArray) and layout.data.ndim == 2:
            data = _np.asarray(layout.data)
            n_ev, width = data.shape
            offsets = _np.arange(n_ev + 1, dtype=_np.int64) * width
            return offsets, _np.ascontiguousarray(data).reshape(-1), "awkward"

        packed = ak.to_packed(x)
        pl = packed.layout
        if isinstance(pl, ak.contents.ListOffsetArray):
            if isinstance(pl.content, ak.contents.NumpyArray) and pl.content.data.ndim == 1:
                return _np.asarray(pl.offsets.data), _np.asarray(pl.content.data), "awkward"
            if isinstance(pl.content, ak.contents.EmptyArray):
                return (
                    _np.asarray(pl.offsets.data),
                    _np.empty(0, dtype=default_empty_dtype),
                    "awkward",
                )
        elif isinstance(pl, ak.contents.RegularArray):
            n_ev = pl.length
            size = pl.size
            if isinstance(pl.content, ak.contents.NumpyArray) and pl.content.data.ndim == 1:
                offsets = _np.arange(n_ev + 1, dtype=_np.int64) * size
                return offsets, _np.asarray(pl.content.data)[: n_ev * size], "awkward"
            if isinstance(pl.content, ak.contents.EmptyArray):
                offsets = _np.arange(n_ev + 1, dtype=_np.int64) * size
                return offsets, _np.empty(0, dtype=default_empty_dtype), "awkward"
        elif isinstance(pl, ak.contents.NumpyArray) and pl.data.ndim == 2:
            data = _np.asarray(pl.data)
            n_ev, width = data.shape
            offsets = _np.arange(n_ev + 1, dtype=_np.int64) * width
            return offsets, _np.ascontiguousarray(data).reshape(-1), "awkward"
        raise TypeError(
            f"{label}: expected a 1-level jagged numeric/boolean Awkward Array, got layout {type(pl).__name__}"
        )

    if _is_arrow(x):
        import pyarrow as pa

        arr = x.combine_chunks() if isinstance(x, pa.ChunkedArray) else x
        if isinstance(arr, (pa.ListArray, pa.LargeListArray)):
            if arr.null_count != 0:
                raise RjrValueError(f"{label}: list-level nulls in PyArrow ListArray are not supported")
            offsets = arr.offsets.to_numpy(zero_copy_only=False)
            start = int(offsets[0]) if len(offsets) > 0 else 0
            stop = int(offsets[-1]) if len(offsets) > 0 else 0
            active_vals = arr.values.slice(start, stop - start)
            if active_vals.null_count != 0:
                raise RjrValueError(
                    f"{label}: element-level nulls in PyArrow ListArray values are not supported"
                )
            norm_off = offsets if start == 0 else offsets - start
            values = active_vals.to_numpy(zero_copy_only=False)
            return norm_off, values, "arrow"
        raise TypeError(
            f"{label}: expected PyArrow ListArray or LargeListArray, got {type(x).__name__}"
        )

    if isinstance(x, _np.ndarray) and x.ndim == 2:
        arr2 = _reject_masked_numpy(x, label)
        n_ev, width = arr2.shape
        offsets = _np.arange(n_ev + 1, dtype=_np.int64) * width
        values = _np.ascontiguousarray(arr2).reshape(-1)
        return offsets, values, "numpy"

    raise TypeError(
        f"{label}: expected an Awkward Array, PyArrow ListArray/LargeListArray, or (offsets, values) tuple; "
        f"got {type(x).__name__}"
    )


def _as_flat(x: Any, label: str = "input"):
    """Extracts ``(values_1d, kind)`` from a NumPy, Awkward, PyArrow array, or sequence."""
    if isinstance(x, _np.ndarray):
        return _reject_masked_numpy(x, label), "numpy"
    if _is_awkward(x):
        import awkward as ak

        x = _strip_awkward_options_flat(x, label)
        layout = x.layout
        if isinstance(layout, ak.contents.NumpyArray) and layout.data.ndim == 1:
            return _np.asarray(layout.data), "awkward"
        if isinstance(layout, ak.contents.EmptyArray):
            return _np.empty(0, dtype=_np.float64), "awkward"
        return _as_numpy_checked(ak.to_numpy(x), label), "awkward"
    if _is_arrow(x):
        import pyarrow as pa

        arr = x.combine_chunks() if isinstance(x, pa.ChunkedArray) else x
        if arr.null_count != 0:
            raise RjrValueError(f"{label}: nulls in PyArrow array are not supported")
        return arr.to_numpy(zero_copy_only=False), "arrow"
    return _as_numpy_checked(x, label), "numpy"


def _align_jagged(pairs: list[tuple[_np.ndarray, _np.ndarray]], names: list[str]):
    off0 = pairs[0][0]
    all_same = True
    for o, _ in pairs[1:]:
        if o is not off0 and (o.shape != off0.shape or not _np.array_equal(o, off0)):
            all_same = False
            break
    if (
        all_same
        and len(off0) > 0
        and int(off0[0]) == 0
        and len({len(v) for _, v in pairs}) == 1
        and int(off0[-1]) <= len(pairs[0][1])
    ):
        return off0, [v for _, v in pairs]
    norm0 = _normalize_offsets(off0)
    aligned = [_extract_active(off0, pairs[0][1])]
    for (o, v), name in zip(pairs[1:], names[1:]):
        no = _normalize_offsets(o)
        if no.shape != norm0.shape or not _np.array_equal(no, norm0):
            raise RjrValueError(f"{name}: jagged offsets do not match primary array offsets")
        aligned.append(_extract_active(o, v))
    return norm0, aligned


def _pick_field(available: set[str], candidates: tuple[str, ...], label: str) -> str:
    for c in candidates:
        if c in available:
            return c
    raise KeyError(
        f"{label}: missing field (expected one of {candidates}, found {sorted(available)})"
    )


def _four_vector_field_names(fields: set[str], label: str, *, cartesian: bool) -> tuple[str, str, str, str]:
    if cartesian:
        return (
            _pick_field(fields, ("px", "Px", "PX", "x", "X"), label),
            _pick_field(fields, ("py", "Py", "PY", "y", "Y"), label),
            _pick_field(fields, ("pz", "Pz", "PZ", "z", "Z"), label),
            _pick_field(fields, ("e", "E", "energy", "Energy", "t", "T"), label),
        )
    return (
        _pick_field(fields, ("pt", "PT", "pT"), label),
        _pick_field(fields, ("eta", "Eta"), label),
        _pick_field(fields, ("phi", "Phi"), label),
        _pick_field(fields, ("mass", "m", "M"), label),
    )


def _extract_collection(
    obj: Any,
    name: str,
    n_events_hint: int | None = None,
    *,
    cartesian: bool = False,
):
    """Extracts ``(offsets, c0, c1, c2, c3, kind)`` from:
    - ``None`` (empty collection for ``n_events_hint`` events),
    - 5-tuple ``(offsets, c0, c1, c2, c3)`` of NumPy arrays,
    - 4-tuple ``(c0, c1, c2, c3)`` of jagged Awkward / PyArrow / ``(offsets, values)`` arrays,
    - Awkward ``Array`` of records with ``pt/eta/phi/(mass|m)`` (or ``px/py/pz/e``) fields,
    - PyArrow ``ListArray`` / ``LargeListArray`` of structs with those fields,
    - Mapping ``{"pt": ..., "eta": ..., "phi": ..., "mass"|"m": ...[, "offsets": ...]}``.
    """
    if obj is None:
        if n_events_hint is None:
            raise RjrValueError(
                f"{name}: cannot be None without another collection defining n_events"
            )
        off = _np.zeros(n_events_hint + 1, dtype=_np.int64)
        empty = _np.empty(0, dtype=_np.float64)
        return off, empty, empty, empty, empty, "numpy"

    if isinstance(obj, tuple):
        if len(obj) == 5:
            off, c0, c1, c2, c3 = obj
            return (
                _as_numpy_checked(off, f"{name}.offsets"),
                _as_numpy_checked(c0, f"{name}[1]"),
                _as_numpy_checked(c1, f"{name}[2]"),
                _as_numpy_checked(c2, f"{name}[3]"),
                _as_numpy_checked(c3, f"{name}[4]"),
                "numpy",
            )
        if len(obj) == 4:
            o0, v0, kind = _as_jagged(obj[0], label=f"{name}[0]")
            o1, v1, _ = _as_jagged(obj[1], label=f"{name}[1]")
            o2, v2, _ = _as_jagged(obj[2], label=f"{name}[2]")
            o3, v3, _ = _as_jagged(obj[3], label=f"{name}[3]")
            off, (v0, v1, v2, v3) = _align_jagged(
                [(o0, v0), (o1, v1), (o2, v2), (o3, v3)],
                [f"{name}[0]", f"{name}[1]", f"{name}[2]", f"{name}[3]"],
            )
            return off, v0, v1, v2, v3, kind
        raise TypeError(
            f"{name}: tuple must be (offsets, c0, c1, c2, c3) or (c0, c1, c2, c3); got len {len(obj)}"
        )

    if _is_awkward(obj):
        import awkward as ak

        # Reject list-level or record-level nulls before reading fields.
        layout = obj.layout
        if layout.is_option:
            if bool(ak.any(ak.is_none(obj, axis=0))):
                raise RjrValueError(
                    f"{name}: Awkward Array contains list-level null (None) entries, which are not supported"
                )
            obj = ak.drop_none(obj, axis=0)
            layout = obj.layout
        inner_is_opt = bool(getattr(getattr(layout, "content", None), "is_option", False))
        if inner_is_opt:
            if bool(ak.any(ak.is_none(obj, axis=-1))):
                raise RjrValueError(
                    f"{name}: Awkward Array contains record-level null (None) entries, which are not supported"
                )
            obj = ak.drop_none(obj, axis=-1)

        fields = set(ak.fields(obj))
        if fields:
            f0, f1, f2, f3 = _four_vector_field_names(fields, name, cartesian=cartesian)
            o0, v0, _ = _as_jagged(obj[f0], label=f"{name}.{f0}")
            o1, v1, _ = _as_jagged(obj[f1], label=f"{name}.{f1}")
            o2, v2, _ = _as_jagged(obj[f2], label=f"{name}.{f2}")
            o3, v3, _ = _as_jagged(obj[f3], label=f"{name}.{f3}")
            off, (v0, v1, v2, v3) = _align_jagged(
                [(o0, v0), (o1, v1), (o2, v2), (o3, v3)],
                [f"{name}.{f0}", f"{name}.{f1}", f"{name}.{f2}", f"{name}.{f3}"],
            )
            return off, v0, v1, v2, v3, "awkward"

        # Handle empty jagged Awkward arrays (e.g. ak.Array([[], []])) or 3D list of 4-tuples.
        packed = ak.to_packed(obj)
        pl = packed.layout
        if isinstance(pl, ak.contents.ListOffsetArray):
            if isinstance(pl.content, ak.contents.EmptyArray):
                off = _np.asarray(pl.offsets.data)
                empty = _np.empty(0, dtype=_np.float64)
                return off, empty, empty, empty, empty, "awkward"
            if (
                isinstance(pl.content, ak.contents.RegularArray)
                and pl.content.size == 4
                and isinstance(pl.content.content, ak.contents.NumpyArray)
            ):
                off = _np.asarray(pl.offsets.data)
                flat = _np.asarray(pl.content.content.data).reshape(-1, 4)
                return (
                    off,
                    _np.ascontiguousarray(flat[:, 0]),
                    _np.ascontiguousarray(flat[:, 1]),
                    _np.ascontiguousarray(flat[:, 2]),
                    _np.ascontiguousarray(flat[:, 3]),
                    "awkward",
                )
        if isinstance(pl, ak.contents.RegularArray):
            if isinstance(pl.content, ak.contents.EmptyArray) or pl.size == 0:
                off = _np.zeros(pl.length + 1, dtype=_np.int64)
                empty = _np.empty(0, dtype=_np.float64)
                return off, empty, empty, empty, empty, "awkward"
        raise TypeError(
            f"{name}: expected an Awkward Array of records with 4-vector fields, "
            f"got layout {type(pl).__name__}"
        )

    if _is_arrow(obj):
        import pyarrow as pa

        arr = obj.combine_chunks() if isinstance(obj, pa.ChunkedArray) else obj
        if isinstance(arr, (pa.ListArray, pa.LargeListArray)):
            if arr.null_count != 0:
                raise RjrValueError(f"{name}: list-level nulls in PyArrow ListArray are not supported")
            offsets = arr.offsets.to_numpy(zero_copy_only=False)
            start = int(offsets[0]) if len(offsets) > 0 else 0
            stop = int(offsets[-1]) if len(offsets) > 0 else 0
            active_vals = arr.values.slice(start, stop - start)
            if pa.types.is_struct(active_vals.type):
                if active_vals.null_count != 0:
                    raise RjrValueError(
                        f"{name}: struct-level nulls in PyArrow ListArray are not supported"
                    )
                fields = {active_vals.type[i].name for i in range(active_vals.type.num_fields)}
                f0, f1, f2, f3 = _four_vector_field_names(fields, name, cartesian=cartesian)
                cols = []
                for fname in (f0, f1, f2, f3):
                    col = active_vals.field(fname)
                    if col.null_count != 0:
                        raise RjrValueError(
                            f"{name}.{fname}: field-level nulls in PyArrow struct array are not supported"
                        )
                    cols.append(col.to_numpy(zero_copy_only=False))
                norm_off = offsets if start == 0 else offsets - start
                return norm_off, cols[0], cols[1], cols[2], cols[3], "arrow"
        raise TypeError(
            f"{name}: expected PyArrow ListArray/LargeListArray of structs with 4-vector fields, "
            f"got {type(obj).__name__}"
        )

    if isinstance(obj, Mapping):
        keys = set(obj.keys())
        f0, f1, f2, f3 = _four_vector_field_names(keys, name, cartesian=cartesian)
        if "offsets" in keys:
            return (
                _as_numpy_checked(obj["offsets"], f"{name}.offsets"),
                _as_numpy_checked(obj[f0], f"{name}.{f0}"),
                _as_numpy_checked(obj[f1], f"{name}.{f1}"),
                _as_numpy_checked(obj[f2], f"{name}.{f2}"),
                _as_numpy_checked(obj[f3], f"{name}.{f3}"),
                "numpy",
            )
        o0, v0, kind = _as_jagged(obj[f0], label=f"{name}.{f0}")
        o1, v1, _ = _as_jagged(obj[f1], label=f"{name}.{f1}")
        o2, v2, _ = _as_jagged(obj[f2], label=f"{name}.{f2}")
        o3, v3, _ = _as_jagged(obj[f3], label=f"{name}.{f3}")
        off, (v0, v1, v2, v3) = _align_jagged(
            [(o0, v0), (o1, v1), (o2, v2), (o3, v3)],
            [f"{name}.{f0}", f"{name}.{f1}", f"{name}.{f2}", f"{name}.{f3}"],
        )
        return off, v0, v1, v2, v3, kind

    raise TypeError(
        f"{name}: expected (offsets, c0, c1, c2, c3) tuple, (c0, c1, c2, c3) jagged tuple, "
        f"Awkward Array, PyArrow ListArray of structs, or Mapping; got {type(obj).__name__}"
    )


def _met_field_names(fields: set[str], label: str, *, cartesian: bool) -> tuple[str, str]:
    if cartesian:
        return (
            _pick_field(fields, ("px", "Px", "PX", "x", "X", "met_x", "MET_x"), label),
            _pick_field(fields, ("py", "Py", "PY", "y", "Y", "met_y", "MET_y"), label),
        )
    return (
        _pick_field(fields, ("pt", "PT", "pT", "MET"), label),
        _pick_field(fields, ("phi", "Phi", "MET_phi"), label),
    )


def _extract_met_columns(met_pt: Any, met_phi: Any, *, cartesian: bool = False):
    if met_phi is not None:
        c0, k1 = _as_flat(met_pt, "met_pt")
        c1, _ = _as_flat(met_phi, "met_phi")
        return c0, c1, k1

    if isinstance(met_pt, tuple) and len(met_pt) == 2:
        c0, k1 = _as_flat(met_pt[0], "met[0]")
        c1, _ = _as_flat(met_pt[1], "met[1]")
        return c0, c1, k1

    if _is_awkward(met_pt):
        import awkward as ak

        met_pt = _strip_awkward_options_flat(met_pt, "met")
        fields = set(ak.fields(met_pt))
        f0, f1 = _met_field_names(fields, "met", cartesian=cartesian)
        c0, _ = _as_flat(met_pt[f0], f"met.{f0}")
        c1, _ = _as_flat(met_pt[f1], f"met.{f1}")
        return c0, c1, "awkward"

    if _is_arrow(met_pt):
        import pyarrow as pa

        arr = met_pt.combine_chunks() if isinstance(met_pt, pa.ChunkedArray) else met_pt
        if arr.null_count != 0:
            raise RjrValueError("met: struct-level nulls in PyArrow array are not supported")
        if pa.types.is_struct(arr.type):
            fields = {arr.type[i].name for i in range(arr.type.num_fields)}
            f0, f1 = _met_field_names(fields, "met", cartesian=cartesian)
            col0 = arr.field(f0)
            col1 = arr.field(f1)
            if col0.null_count != 0:
                raise RjrValueError(f"met.{f0}: field-level nulls in PyArrow struct are not supported")
            if col1.null_count != 0:
                raise RjrValueError(f"met.{f1}: field-level nulls in PyArrow struct are not supported")
            return (
                col0.to_numpy(zero_copy_only=False),
                col1.to_numpy(zero_copy_only=False),
                "arrow",
            )

    if isinstance(met_pt, Mapping):
        keys = set(met_pt.keys())
        f0, f1 = _met_field_names(keys, "met", cartesian=cartesian)
        c0, k1 = _as_flat(met_pt[f0], f"met.{f0}")
        c1, _ = _as_flat(met_pt[f1], f"met.{f1}")
        return c0, c1, k1

    if isinstance(met_pt, _np.ndarray) and met_pt.ndim == 2 and met_pt.shape[1] == 2:
        arr2 = _reject_masked_numpy(met_pt, "met")
        return (
            _np.ascontiguousarray(arr2[:, 0]),
            _np.ascontiguousarray(arr2[:, 1]),
            "numpy",
        )

    raise TypeError(
        "met: pass (met_pt, met_phi) as two arguments or a 2-tuple / Awkward record / PyArrow struct"
    )


def _extract_flat_four_vectors(obj: Any, name: str, *, cartesian: bool = False):
    """Extracts 4 aligned 1D NumPy arrays ``(c0, c1, c2, c3)`` for a flat per-event
    four-vector column (used by ``LabTree.analyze_batch``)."""
    if isinstance(obj, tuple) and len(obj) == 4:
        c0, _ = _as_flat(obj[0], f"{name}[0]")
        c1, _ = _as_flat(obj[1], f"{name}[1]")
        c2, _ = _as_flat(obj[2], f"{name}[2]")
        c3, _ = _as_flat(obj[3], f"{name}[3]")
        return c0, c1, c2, c3

    if isinstance(obj, _np.ndarray) and obj.ndim == 2 and obj.shape[1] == 4:
        arr2 = _reject_masked_numpy(obj, name)
        return (
            _np.ascontiguousarray(arr2[:, 0]),
            _np.ascontiguousarray(arr2[:, 1]),
            _np.ascontiguousarray(arr2[:, 2]),
            _np.ascontiguousarray(arr2[:, 3]),
        )

    if _is_awkward(obj):
        import awkward as ak

        obj = _strip_awkward_options_flat(obj, name)
        fields = set(ak.fields(obj))
        if fields:
            f0, f1, f2, f3 = _four_vector_field_names(fields, name, cartesian=cartesian)
            c0, _ = _as_flat(obj[f0], f"{name}.{f0}")
            c1, _ = _as_flat(obj[f1], f"{name}.{f1}")
            c2, _ = _as_flat(obj[f2], f"{name}.{f2}")
            c3, _ = _as_flat(obj[f3], f"{name}.{f3}")
            return c0, c1, c2, c3
        arr2 = _as_numpy_checked(ak.to_numpy(obj), name)
        if arr2.ndim == 2 and arr2.shape[1] == 4:
            return (
                _np.ascontiguousarray(arr2[:, 0]),
                _np.ascontiguousarray(arr2[:, 1]),
                _np.ascontiguousarray(arr2[:, 2]),
                _np.ascontiguousarray(arr2[:, 3]),
            )
        raise TypeError(
            f"{name}: expected Awkward record array with 4-vector fields or (N, 4) array"
        )

    if _is_arrow(obj):
        import pyarrow as pa

        arr = obj.combine_chunks() if isinstance(obj, pa.ChunkedArray) else obj
        if arr.null_count != 0:
            raise RjrValueError(f"{name}: struct-level nulls in PyArrow array are not supported")
        if pa.types.is_struct(arr.type):
            fields = {arr.type[i].name for i in range(arr.type.num_fields)}
            f0, f1, f2, f3 = _four_vector_field_names(fields, name, cartesian=cartesian)
            cols = []
            for fname in (f0, f1, f2, f3):
                col = arr.field(fname)
                if col.null_count != 0:
                    raise RjrValueError(
                        f"{name}.{fname}: field-level nulls in PyArrow struct are not supported"
                    )
                cols.append(col.to_numpy(zero_copy_only=False))
            return cols[0], cols[1], cols[2], cols[3]
        raise TypeError(f"{name}: expected PyArrow StructArray with 4-vector fields")

    if isinstance(obj, Mapping):
        keys = set(obj.keys())
        f0, f1, f2, f3 = _four_vector_field_names(keys, name, cartesian=cartesian)
        c0, _ = _as_flat(obj[f0], f"{name}.{f0}")
        c1, _ = _as_flat(obj[f1], f"{name}.{f1}")
        c2, _ = _as_flat(obj[f2], f"{name}.{f2}")
        c3, _ = _as_flat(obj[f3], f"{name}.{f3}")
        return c0, c1, c2, c3

    arr2 = _as_numpy_checked(obj, name)
    if arr2.ndim == 2 and arr2.shape[1] == 4:
        return (
            _np.ascontiguousarray(arr2[:, 0]),
            _np.ascontiguousarray(arr2[:, 1]),
            _np.ascontiguousarray(arr2[:, 2]),
            _np.ascontiguousarray(arr2[:, 3]),
        )
    raise TypeError(
        f"{name}: expected 4-tuple of 1D arrays, (N, 4) array, Awkward record array, "
        f"PyArrow StructArray, or Mapping; got {type(obj).__name__}"
    )


def _is_four_vector_column(obj: Any, *, cartesian: bool) -> bool:
    """Heuristic distinguishing a 4-component invisible 4-vector column from a 2-component MET column."""
    if isinstance(obj, tuple):
        return len(obj) == 4
    if isinstance(obj, _np.ndarray):
        return obj.ndim == 2 and obj.shape[1] == 4
    if _is_awkward(obj):
        import awkward as ak

        fields = set(ak.fields(obj))
        if fields:
            try:
                _four_vector_field_names(fields, "inv", cartesian=cartesian)
                return True
            except KeyError:
                return False
        return False
    if _is_arrow(obj):
        import pyarrow as pa

        arr = obj.combine_chunks() if isinstance(obj, pa.ChunkedArray) else obj
        if pa.types.is_struct(arr.type):
            fields = {arr.type[i].name for i in range(arr.type.num_fields)}
            try:
                _four_vector_field_names(fields, "inv", cartesian=cartesian)
                return True
            except KeyError:
                return False
        return False
    if isinstance(obj, Mapping):
        try:
            _four_vector_field_names(set(obj.keys()), "inv", cartesian=cartesian)
            return True
        except KeyError:
            return False
    return False


def _extract_lab_tree_columnar(
    topo: dict[str, Any],
    events: Mapping[Any, Any],
    cartesian: bool,
):
    """Internal helper invoked by ``LabTree.analyze_batch`` for columnar Mapping inputs.

    Supports both:
      - Flat mappings keyed by frame/group name or ID, e.g.
        ``{"Va": va_col, "Vb": vb_col, "INV": met_col}``, and
      - Structured mappings with any subset of
        ``{"visible": ..., "combinatoric": ..., "invisible_met": ..., "invisible_four_vector": ...}``.
    """
    frames_by_name = {f["name"]: f for f in topo["frames"]}
    frames_by_id = {f["id"]: f for f in topo["frames"]}
    groups_by_name = {g["name"]: g for g in topo["groups"]}
    groups_by_id = {g["id"]: g for g in topo["groups"]}

    def resolve_frame(k: Any) -> dict[str, Any]:
        if isinstance(k, str):
            if k in frames_by_name:
                return frames_by_name[k]
            raise UnknownIdError(f"unknown frame name {k!r}")
        if isinstance(k, int) and not isinstance(k, bool):
            if k in frames_by_id:
                return frames_by_id[k]
            raise UnknownIdError(f"unknown frame ID {k}")
        raise TypeError(f"expected frame name (str) or ID (int), got {type(k).__name__}")

    def resolve_group(k: Any) -> dict[str, Any]:
        if isinstance(k, str):
            if k in groups_by_name:
                return groups_by_name[k]
            raise UnknownIdError(f"unknown group name {k!r}")
        if isinstance(k, int) and not isinstance(k, bool):
            if k in groups_by_id:
                return groups_by_id[k]
            raise UnknownIdError(f"unknown group ID {k}")
        raise TypeError(f"expected group name (str) or ID (int), got {type(k).__name__}")

    structured_keys = {"visible", "combinatoric", "invisible_met", "invisible_four_vector"}
    event_keys = list(events.keys())
    is_structured = bool(event_keys) and all(
        isinstance(k, str)
        and k in structured_keys
        and k not in frames_by_name
        and k not in groups_by_name
        and (events[k] is None or isinstance(events[k], Mapping))
        for k in event_keys
    )

    vis_list: list[tuple[int, Any, Any, Any, Any]] = []
    comb_list: list[tuple[int, Any, Any, Any, Any, Any]] = []
    inv_met_list: list[tuple[int, Any, Any]] = []
    inv_fv_list: list[tuple[int, Any, Any, Any, Any]] = []
    n_events: int | None = None

    def record_n(n: int, label: str) -> None:
        nonlocal n_events
        if n_events is None:
            n_events = n
        elif n != n_events:
            raise RjrValueError(
                f"{label}: event count ({n}) does not match previous columns ({n_events})"
            )

    if is_structured:
        vis_map = events.get("visible")
        if vis_map is not None:
            for k, col in vis_map.items():
                f = resolve_frame(k)
                c0, c1, c2, c3 = _extract_flat_four_vectors(col, str(k), cartesian=cartesian)
                record_n(len(c0), str(k))
                vis_list.append((f["id"], c0, c1, c2, c3))

        comb_map = events.get("combinatoric")
        if comb_map is not None:
            for k, col in comb_map.items():
                g = resolve_group(k)
                if g["kind"] != "Combinatoric":
                    raise RjrValueError(f"{k!r} is not a combinatoric group")
                off, c0, c1, c2, c3, _ = _extract_collection(
                    col, str(k), n_events, cartesian=cartesian
                )
                record_n(max(len(off) - 1, 0), str(k))
                comb_list.append((g["id"], off, c0, c1, c2, c3))

        inv_met_map = events.get("invisible_met")
        if inv_met_map is not None:
            for k, col in inv_met_map.items():
                g = resolve_group(k)
                if g["kind"] != "Invisible":
                    raise RjrValueError(f"{k!r} is not an invisible group")
                m0, m1, _ = _extract_met_columns(col, None, cartesian=cartesian)
                record_n(len(m0), str(k))
                inv_met_list.append((g["id"], m0, m1))

        inv_fv_map = events.get("invisible_four_vector")
        if inv_fv_map is not None:
            for k, col in inv_fv_map.items():
                g = resolve_group(k)
                if g["kind"] != "Invisible":
                    raise RjrValueError(f"{k!r} is not an invisible group")
                c0, c1, c2, c3 = _extract_flat_four_vectors(col, str(k), cartesian=cartesian)
                record_n(len(c0), str(k))
                inv_fv_list.append((g["id"], c0, c1, c2, c3))
    else:
        for k, col in events.items():
            # Try group first for string names matching groups, or frame if matching visible frame.
            if isinstance(k, str):
                in_groups = k in groups_by_name
                in_frames = k in frames_by_name
                if in_groups and in_frames:
                    raise RjrValueError(
                        f"key {k!r} matches both a frame and a group; use structured "
                        f"{{'visible': ..., 'combinatoric': ..., 'invisible_met': ...}} dict"
                    )
                if in_groups:
                    g = groups_by_name[k]
                    if g["kind"] == "Combinatoric":
                        off, c0, c1, c2, c3, _ = _extract_collection(
                            col, k, n_events, cartesian=cartesian
                        )
                        record_n(max(len(off) - 1, 0), k)
                        comb_list.append((g["id"], off, c0, c1, c2, c3))
                    else:
                        if _is_four_vector_column(col, cartesian=cartesian):
                            c0, c1, c2, c3 = _extract_flat_four_vectors(
                                col, k, cartesian=cartesian
                            )
                            record_n(len(c0), k)
                            inv_fv_list.append((g["id"], c0, c1, c2, c3))
                        else:
                            m0, m1, _ = _extract_met_columns(col, None, cartesian=cartesian)
                            record_n(len(m0), k)
                            inv_met_list.append((g["id"], m0, m1))
                elif in_frames:
                    f = frames_by_name[k]
                    c0, c1, c2, c3 = _extract_flat_four_vectors(col, k, cartesian=cartesian)
                    record_n(len(c0), k)
                    vis_list.append((f["id"], c0, c1, c2, c3))
                else:
                    raise UnknownIdError(f"unknown frame or group name {k!r}")
            else:
                raise RjrValueError(
                    f"integer key {k!r} is ambiguous in flat columnar mapping; pass string names "
                    f"or a structured {{'visible': ..., 'combinatoric': ..., 'invisible_met': ...}} dict"
                )

    return (0 if n_events is None else n_events), vis_list, comb_list, inv_met_list, inv_fv_list


def _wrap_flat(values: _np.ndarray, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(ak.contents.NumpyArray(values))
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.array(values)
    return values


def _wrap_jagged(offsets: _np.ndarray, values: _np.ndarray, kind: str):
    if kind == "awkward":
        ak = _needs("awkward", "Awkward output")
        return ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(offsets), ak.contents.NumpyArray(values)
            )
        )
    if kind == "arrow":
        pa = _needs("pyarrow", "PyArrow output")
        return pa.LargeListArray.from_arrays(offsets, pa.array(values))
    return offsets, values


def _resolve_output_kind(
    output_format: Literal["auto", "numpy", "awkward", "arrow"],
    *detected_kinds: str,
) -> str:
    if output_format == "auto":
        for k in detected_kinds:
            if k in ("awkward", "arrow"):
                return k
        return "numpy"
    if output_format in ("numpy", "awkward", "arrow"):
        return output_format
    raise RjrValueError(
        f"output_format must be 'auto', 'numpy', 'awkward', or 'arrow'; got {output_format!r}"
    )


def _pack_t0_result(raw: dict[str, Any], kind: str) -> JetsLepsIsrResult:
    kwargs: dict[str, Any] = {}
    for name in _T0_FLAT_FIELDS:
        kwargs[name] = _wrap_flat(raw[name], kind)
    for name in _T0_JAGGED_FIELDS:
        off, vals = raw[name]
        kwargs[name] = _wrap_jagged(off, vals, kind)
    return JetsLepsIsrResult(**kwargs)


def _pack_t1_result(raw: dict[str, Any], kind: str) -> LepsIsrResult:
    kwargs: dict[str, Any] = {}
    for name in _T1_FLAT_FIELDS:
        kwargs[name] = _wrap_flat(raw[name], kind)
    for name in _T1_JAGGED_FIELDS:
        off, vals = raw[name]
        kwargs[name] = _wrap_jagged(off, vals, kind)
    return LepsIsrResult(**kwargs)


# ---------------------------------------------------------------------------
# Interop helpers (matching hep-columns)
# ---------------------------------------------------------------------------


def to_awkward(offsets_or_jagged: Any, values: Any = None):
    """Wraps ``(offsets, values)`` as an Awkward ``ListOffsetArray`` zero-copy."""
    ak = _needs("awkward", "to_awkward()")
    if values is None:
        if _is_awkward(offsets_or_jagged):
            return offsets_or_jagged
        offsets, values, _ = _as_jagged(offsets_or_jagged)
    else:
        offsets = offsets_or_jagged
    off = _as_numpy_checked(offsets, "offsets", dtype=_np.int64)
    val = _as_numpy_checked(values, "values")
    return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(off), ak.contents.NumpyArray(val)))


def to_arrow(offsets_or_jagged: Any, values: Any = None):
    """Wraps ``(offsets, values)`` as a PyArrow ``LargeListArray``."""
    pa = _needs("pyarrow", "to_arrow()")
    if values is None:
        if _is_arrow(offsets_or_jagged):
            return offsets_or_jagged
        offsets, values, _ = _as_jagged(offsets_or_jagged)
    else:
        offsets = offsets_or_jagged
    off = _as_numpy_checked(offsets, "offsets", dtype=_np.int64)
    val = _as_numpy_checked(values, "values")
    return pa.LargeListArray.from_arrays(off, pa.array(val))


# ---------------------------------------------------------------------------
# Public columnar batch & convenience wrappers
# ---------------------------------------------------------------------------


def jets_leps_isr_batch(
    jet_offsets,
    jet_pt,
    jet_eta,
    jet_phi,
    jet_m,
    lep_offsets,
    lep_pt,
    lep_eta,
    lep_phi,
    lep_m,
    met_pt,
    met_phi,
    jet_is_btag=None,
    parallel: bool = True,
    *,
    mask=None,
    cartesian: bool = False,
    cartesian_met: bool = False,
    on_error: Literal["raise", "invalid"] = "raise",
    max_trials: int | None = None,
) -> JetsLepsIsrResult:
    """GIL-released columnar ``JetsLeps_ISR`` batch solver on raw NumPy arrays.

    Zero-copy borrows contiguous ``float32`` and ``float64`` NumPy arrays and widens ``float32``
    to ``float64`` in registers. Events with ``Njet == 0``, empty ``S`` (e.g. 1 jet, 0 leptons),
    or ``mask[i] == False`` are marked with ``valid[i] = False``, ``NaN`` float observables,
    ``0`` counts, and empty index lists. Pass ``on_error="invalid"`` to mark events failing
    input validation (non-finite inputs, ``Njet > MAX_JETS``, or trial-cap exhaustion) as
    invalid instead of raising.
    """
    raw = _ext.jets_leps_isr_batch(
        _as_numpy_checked(jet_offsets, "jet_offsets"),
        _as_numpy_checked(jet_pt, "jet_pt"),
        _as_numpy_checked(jet_eta, "jet_eta"),
        _as_numpy_checked(jet_phi, "jet_phi"),
        _as_numpy_checked(jet_m, "jet_m"),
        _as_numpy_checked(lep_offsets, "lep_offsets"),
        _as_numpy_checked(lep_pt, "lep_pt"),
        _as_numpy_checked(lep_eta, "lep_eta"),
        _as_numpy_checked(lep_phi, "lep_phi"),
        _as_numpy_checked(lep_m, "lep_m"),
        _as_numpy_checked(met_pt, "met_pt"),
        _as_numpy_checked(met_phi, "met_phi"),
        None if jet_is_btag is None else _as_numpy_checked(jet_is_btag, "jet_is_btag"),
        parallel,
        mask=None if mask is None else _as_numpy_checked(mask, "mask"),
        cartesian=cartesian,
        cartesian_met=cartesian_met,
        on_error=on_error,
        max_trials=max_trials,
    )
    return _pack_t0_result(raw, "numpy")


def leps_isr_batch(
    jet_offsets,
    jet_pt,
    jet_eta,
    jet_phi,
    jet_m,
    lep_offsets,
    lep_pt,
    lep_eta,
    lep_phi,
    lep_m,
    met_pt,
    met_phi,
    parallel: bool = True,
    *,
    mask=None,
    cartesian: bool = False,
    cartesian_met: bool = False,
    on_error: Literal["raise", "invalid"] = "raise",
    max_trials: int | None = None,
) -> LepsIsrResult:
    """GIL-released columnar ``Leps_ISR`` batch solver on raw NumPy arrays.

    Events with ``Njet == 0``, ``Nlep < 2``, or ``mask[i] == False`` are handled gracefully
    with ``valid[i] = False``, ``NaN`` float observables, ``0`` counts, and empty index lists.
    """
    raw = _ext.leps_isr_batch(
        _as_numpy_checked(jet_offsets, "jet_offsets"),
        _as_numpy_checked(jet_pt, "jet_pt"),
        _as_numpy_checked(jet_eta, "jet_eta"),
        _as_numpy_checked(jet_phi, "jet_phi"),
        _as_numpy_checked(jet_m, "jet_m"),
        _as_numpy_checked(lep_offsets, "lep_offsets"),
        _as_numpy_checked(lep_pt, "lep_pt"),
        _as_numpy_checked(lep_eta, "lep_eta"),
        _as_numpy_checked(lep_phi, "lep_phi"),
        _as_numpy_checked(lep_m, "lep_m"),
        _as_numpy_checked(met_pt, "met_pt"),
        _as_numpy_checked(met_phi, "met_phi"),
        parallel,
        mask=None if mask is None else _as_numpy_checked(mask, "mask"),
        cartesian=cartesian,
        cartesian_met=cartesian_met,
        on_error=on_error,
        max_trials=max_trials,
    )
    return _pack_t1_result(raw, "numpy")


def jets_leps_isr(
    jets,
    leptons,
    met_pt,
    met_phi=None,
    *,
    jet_is_btag=None,
    parallel: bool = True,
    output_format: Literal["auto", "numpy", "awkward", "arrow"] = "auto",
    mask=None,
    cartesian: bool = False,
    cartesian_met: bool = False,
    on_error: Literal["raise", "invalid"] = "raise",
    max_trials: int | None = None,
) -> JetsLepsIsrResult:
    """High-level columnar ``JetsLeps_ISR`` solver for NumPy, Awkward Array, and PyArrow.

    ``jets`` and ``leptons`` may each be:
      - an Awkward ``Array`` (including Coffea NanoEvents / vector subclasses) with
        ``pt``/``eta``/``phi``/(``mass`` or ``m``) fields (or ``px``/``py``/``pz``/``E`` when ``cartesian=True``),
      - a PyArrow ``ListArray``/``LargeListArray`` of structs with ``pt``/``eta``/``phi``/``mass``,
      - a 5-tuple ``(offsets, pt, eta, phi, m)`` of NumPy arrays,
      - a 4-tuple ``(pt, eta, phi, m)`` of jagged Awkward/PyArrow/``(offsets, values)`` arrays, or
      - ``None`` for ``leptons`` (0 leptons in every event).

    ``met_pt`` and ``met_phi`` may be passed as two 1D arrays, or ``met_pt`` alone as a
    ``(met_pt, met_phi)`` tuple, Awkward record array, or PyArrow struct array. When
    ``cartesian_met=True``, MET components are interpreted as Cartesian ``(px, py)``.
    """
    m_pt, m_phi, m_kind = _extract_met_columns(met_pt, met_phi, cartesian=cartesian_met)
    n_events = len(m_pt)
    j_off, j_pt, j_eta, j_phi, j_m, j_kind = _extract_collection(
        jets, "jets", n_events, cartesian=cartesian
    )
    l_off, l_pt, l_eta, l_phi, l_m, l_kind = _extract_collection(
        leptons, "leptons", n_events, cartesian=cartesian
    )

    btag_vals = None
    if jet_is_btag is not None:
        if _is_jagged_input(jet_is_btag):
            b_off, b_v, _ = _as_jagged(
                jet_is_btag, default_empty_dtype=_np.bool_, label="jet_is_btag"
            )
            j_off, (j_pt, j_eta, j_phi, j_m, btag_vals) = _align_jagged(
                [
                    (j_off, j_pt),
                    (j_off, j_eta),
                    (j_off, j_phi),
                    (j_off, j_m),
                    (b_off, b_v),
                ],
                ["jets.pt", "jets.eta", "jets.phi", "jets.m", "jet_is_btag"],
            )
        else:
            btag_vals, _ = _as_flat(jet_is_btag, "jet_is_btag")

    mask_vals = None if mask is None else _as_flat(mask, "mask")[0]

    raw = _ext.jets_leps_isr_batch(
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
        btag_vals,
        parallel,
        mask=mask_vals,
        cartesian=cartesian,
        cartesian_met=cartesian_met,
        on_error=on_error,
        max_trials=max_trials,
    )
    out_kind = _resolve_output_kind(output_format, j_kind, l_kind, m_kind)
    return _pack_t0_result(raw, out_kind)


def leps_isr(
    jets,
    leptons,
    met_pt,
    met_phi=None,
    *,
    parallel: bool = True,
    output_format: Literal["auto", "numpy", "awkward", "arrow"] = "auto",
    mask=None,
    cartesian: bool = False,
    cartesian_met: bool = False,
    on_error: Literal["raise", "invalid"] = "raise",
    max_trials: int | None = None,
) -> LepsIsrResult:
    """High-level columnar ``Leps_ISR`` solver for NumPy, Awkward Array, and PyArrow.

    Accepts the same container formats as :func:`jets_leps_isr`; events with ``Njet == 0``
    or ``Nlep < 2`` are returned with ``valid[i] = False``.
    """
    m_pt, m_phi, m_kind = _extract_met_columns(met_pt, met_phi, cartesian=cartesian_met)
    n_events = len(m_pt)
    j_off, j_pt, j_eta, j_phi, j_m, j_kind = _extract_collection(
        jets, "jets", n_events, cartesian=cartesian
    )
    l_off, l_pt, l_eta, l_phi, l_m, l_kind = _extract_collection(
        leptons, "leptons", n_events, cartesian=cartesian
    )
    mask_vals = None if mask is None else _as_flat(mask, "mask")[0]

    raw = _ext.leps_isr_batch(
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
        parallel,
        mask=mask_vals,
        cartesian=cartesian,
        cartesian_met=cartesian_met,
        on_error=on_error,
        max_trials=max_trials,
    )
    out_kind = _resolve_output_kind(output_format, l_kind, j_kind, m_kind)
    return _pack_t1_result(raw, out_kind)


def solve_jets_leps_isr(
    jets,
    leptons,
    met,
    met_phi: float | None = None,
    *,
    cartesian: bool = False,
    jet_is_btag=None,
    max_trials: int | None = None,
) -> JetsLepsIsrEvent:
    """Single-event ``JetsLeps_ISR`` convenience wrapper accepting either
    ``(jets, leptons, met)`` or ``(jets, leptons, met_pt, met_phi)``.

    When ``met_phi`` is provided, ``(met, met_phi)`` is always converted as polar
    ``(pt, phi)`` via :meth:`Vec3.from_pt_phi` even when ``cartesian=True`` is set
    for the jet/lepton four-vectors.
    """
    met_arg = Vec3.from_pt_phi(met, met_phi) if met_phi is not None else met
    return jets_leps_isr_event(
        jets,
        leptons,
        met_arg,
        cartesian=cartesian,
        jet_is_btag=jet_is_btag,
        max_trials=max_trials,
    )


def __getattr__(name: str) -> Any:
    if name == "diagnostics":
        import importlib

        mod = importlib.import_module(f"{__name__}.diagnostics")
        globals()["diagnostics"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
