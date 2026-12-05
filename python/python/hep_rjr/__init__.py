"""Fast, deterministic, inspectable Recursive Jigsaw Reconstruction (RJR).

Wraps the Rust ``hep-rjr`` engine with zero-copy NumPy, Awkward Array, and PyArrow adapters.
Columnar batch kernels release the Python GIL so Rayon thread parallelism scales across cores,
widening contiguous ``float32`` NanoAOD branches losslessly to ``float64`` in registers without
allocating intermediate copies.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, NamedTuple

import numpy as _np

from . import _hep_rjr as _ext
from ._hep_rjr import (
    EngineTrace,
    EventTrace,
    FourVector,
    JetsLepsIsrEvent,
    LabTree,
    LepsIsrEvent,
    SolvedTree,
    TreeBuilder,
    Vec3,
    __version__,
    jets_leps_isr_event,
    leps_isr_event,
    override_jets_leps_isr,
    trace_jets_leps_isr,
)

__all__ = [
    "__version__",
    "FourVector",
    "Vec3",
    "JetsLepsIsrResult",
    "LepsIsrResult",
    "JetsLepsIsrEvent",
    "LepsIsrEvent",
    "EventTrace",
    "TreeBuilder",
    "LabTree",
    "SolvedTree",
    "EngineTrace",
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
    mod = type(x).__module__
    return mod == "awkward" or mod.startswith("awkward.")


def _is_arrow(x: Any) -> bool:
    mod = type(x).__module__
    return mod == "pyarrow" or mod.startswith("pyarrow.")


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
    off64 = _np.asarray(off, dtype=_np.int64)
    if len(off64) == 0:
        return _np.zeros(1, dtype=_np.int64)
    base = int(off64[0])
    return off64 if base == 0 else off64 - base


def _extract_active(off: _np.ndarray, vals: _np.ndarray) -> _np.ndarray:
    if len(off) == 0:
        return vals[:0]
    return vals[int(off[0]) : int(off[-1])]


def _as_jagged(x: Any, *, default_empty_dtype=_np.float64):
    """Extracts ``(offsets, values, kind)`` from an Awkward Array, PyArrow List/LargeListArray,
    ``(offsets, values)`` tuple, or 2D NumPy array without copying contiguous buffers."""
    if isinstance(x, tuple) and len(x) == 2:
        return _np.asarray(x[0]), _np.asarray(x[1]), "numpy"

    if _is_awkward(x):
        import awkward as ak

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
            if isinstance(content, ak.contents.NumpyArray) and content.data.ndim == 1:
                n_ev = layout.length
                size = layout.size
                offsets = _np.arange(0, (n_ev + 1) * size, size, dtype=_np.int64)
                return offsets, _np.asarray(content.data), "awkward"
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
            if isinstance(pl.content, ak.contents.NumpyArray) and pl.content.data.ndim == 1:
                n_ev = pl.length
                size = pl.size
                offsets = _np.arange(0, (n_ev + 1) * size, size, dtype=_np.int64)
                return offsets, _np.asarray(pl.content.data), "awkward"
        raise TypeError(
            f"expected a 1-level jagged numeric/boolean Awkward Array, got layout {type(pl).__name__}"
        )

    if _is_arrow(x):
        import pyarrow as pa

        arr = x.combine_chunks() if isinstance(x, pa.ChunkedArray) else x
        if isinstance(arr, (pa.ListArray, pa.LargeListArray)):
            if arr.null_count != 0:
                raise ValueError("list-level nulls in PyArrow ListArray are not supported")
            offsets = arr.offsets.to_numpy(zero_copy_only=False)
            values = arr.values.to_numpy(zero_copy_only=False)
            return offsets, values, "arrow"
        raise TypeError(f"expected PyArrow ListArray or LargeListArray, got {type(x).__name__}")

    if isinstance(x, _np.ndarray) and x.ndim == 2:
        n_ev, width = x.shape
        offsets = _np.arange(0, (n_ev + 1) * width, width, dtype=_np.int64)
        values = _np.ascontiguousarray(x).reshape(-1)
        return offsets, values, "numpy"

    raise TypeError(
        f"expected an Awkward Array, PyArrow ListArray/LargeListArray, or (offsets, values) tuple; "
        f"got {type(x).__name__}"
    )


def _as_flat(x: Any):
    """Extracts ``(values_1d, kind)`` from a NumPy, Awkward, PyArrow array, or sequence."""
    if isinstance(x, _np.ndarray):
        return x, "numpy"
    if _is_awkward(x):
        import awkward as ak

        layout = x.layout
        if isinstance(layout, ak.contents.NumpyArray) and layout.data.ndim == 1:
            return _np.asarray(layout.data), "awkward"
        if isinstance(layout, ak.contents.EmptyArray):
            return _np.empty(0, dtype=_np.float64), "awkward"
        return _np.asarray(ak.to_numpy(x)), "awkward"
    if _is_arrow(x):
        import pyarrow as pa

        arr = x.combine_chunks() if isinstance(x, pa.ChunkedArray) else x
        return arr.to_numpy(zero_copy_only=False), "arrow"
    return _np.asarray(x), "numpy"


def _align_jagged(pairs: list[tuple[_np.ndarray, _np.ndarray]], names: list[str]):
    off0 = pairs[0][0]
    all_same = True
    for o, _ in pairs[1:]:
        if o is not off0 and (o.shape != off0.shape or not _np.array_equal(o, off0)):
            all_same = False
            break
    if all_same:
        return off0, [v for _, v in pairs]
    norm0 = _normalize_offsets(off0)
    aligned = [_extract_active(off0, pairs[0][1])]
    for (o, v), name in zip(pairs[1:], names[1:]):
        no = _normalize_offsets(o)
        if no.shape != norm0.shape or not _np.array_equal(no, norm0):
            raise ValueError(f"{name}: jagged offsets do not match primary array offsets")
        aligned.append(_extract_active(o, v))
    return norm0, aligned


def _pick_field(available: set[str], candidates: tuple[str, ...], label: str) -> str:
    for c in candidates:
        if c in available:
            return c
    raise KeyError(f"{label}: missing field (expected one of {candidates}, found {sorted(available)})")


def _extract_collection(obj: Any, name: str, n_events_hint: int | None = None):
    """Extracts ``(offsets, pt, eta, phi, m, kind)`` from:
    - ``None`` (empty collection for ``n_events_hint`` events),
    - 5-tuple ``(offsets, pt, eta, phi, m)`` of NumPy arrays,
    - 4-tuple ``(pt, eta, phi, m)`` of jagged Awkward / PyArrow / ``(offsets, values)`` arrays,
    - Awkward ``Array`` of records with ``pt/eta/phi/(mass|m)`` fields (or empty jagged lists),
    - PyArrow ``ListArray`` / ``LargeListArray`` of structs with ``pt/eta/phi/(mass|m)`` fields,
    - Mapping ``{"pt": ..., "eta": ..., "phi": ..., "mass"|"m": ...[, "offsets": ...]}``.
    """
    if obj is None:
        if n_events_hint is None:
            raise ValueError(f"{name}: cannot be None without another collection defining n_events")
        off = _np.zeros(n_events_hint + 1, dtype=_np.int64)
        empty = _np.empty(0, dtype=_np.float64)
        return off, empty, empty, empty, empty, "numpy"

    if isinstance(obj, tuple):
        if len(obj) == 5:
            off, pt, eta, phi, m = obj
            return (
                _np.asarray(off),
                _np.asarray(pt),
                _np.asarray(eta),
                _np.asarray(phi),
                _np.asarray(m),
                "numpy",
            )
        if len(obj) == 4:
            pt_o, pt_v, kind = _as_jagged(obj[0])
            eta_o, eta_v, _ = _as_jagged(obj[1])
            phi_o, phi_v, _ = _as_jagged(obj[2])
            m_o, m_v, _ = _as_jagged(obj[3])
            off, (pt_v, eta_v, phi_v, m_v) = _align_jagged(
                [(pt_o, pt_v), (eta_o, eta_v), (phi_o, phi_v), (m_o, m_v)],
                [f"{name}.pt", f"{name}.eta", f"{name}.phi", f"{name}.m"],
            )
            return off, pt_v, eta_v, phi_v, m_v, kind
        raise TypeError(
            f"{name}: tuple must be (offsets, pt, eta, phi, m) or (pt, eta, phi, m); got len {len(obj)}"
        )

    if _is_awkward(obj):
        import awkward as ak

        fields = set(ak.fields(obj))
        if fields:
            f_pt = _pick_field(fields, ("pt", "PT", "pT"), name)
            f_eta = _pick_field(fields, ("eta", "Eta"), name)
            f_phi = _pick_field(fields, ("phi", "Phi"), name)
            f_m = _pick_field(fields, ("mass", "m", "M"), name)
            pt_o, pt_v, _ = _as_jagged(obj[f_pt])
            eta_o, eta_v, _ = _as_jagged(obj[f_eta])
            phi_o, phi_v, _ = _as_jagged(obj[f_phi])
            m_o, m_v, _ = _as_jagged(obj[f_m])
            off, (pt_v, eta_v, phi_v, m_v) = _align_jagged(
                [(pt_o, pt_v), (eta_o, eta_v), (phi_o, phi_v), (m_o, m_v)],
                [f"{name}.{f_pt}", f"{name}.{f_eta}", f"{name}.{f_phi}", f"{name}.{f_m}"],
            )
            return off, pt_v, eta_v, phi_v, m_v, "awkward"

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
        raise TypeError(
            f"{name}: expected an Awkward Array of records with pt/eta/phi/mass fields, "
            f"got layout {type(pl).__name__}"
        )

    if _is_arrow(obj):
        import pyarrow as pa

        arr = obj.combine_chunks() if isinstance(obj, pa.ChunkedArray) else obj
        if isinstance(arr, (pa.ListArray, pa.LargeListArray)):
            if arr.null_count != 0:
                raise ValueError(f"{name}: list-level nulls in PyArrow ListArray are not supported")
            offsets = arr.offsets.to_numpy(zero_copy_only=False)
            vals = arr.values
            if pa.types.is_struct(vals.type):
                fields = {vals.type[i].name for i in range(vals.type.num_fields)}
                f_pt = _pick_field(fields, ("pt", "PT", "pT"), name)
                f_eta = _pick_field(fields, ("eta", "Eta"), name)
                f_phi = _pick_field(fields, ("phi", "Phi"), name)
                f_m = _pick_field(fields, ("mass", "m", "M"), name)
                return (
                    offsets,
                    vals.field(f_pt).to_numpy(zero_copy_only=False),
                    vals.field(f_eta).to_numpy(zero_copy_only=False),
                    vals.field(f_phi).to_numpy(zero_copy_only=False),
                    vals.field(f_m).to_numpy(zero_copy_only=False),
                    "arrow",
                )
        raise TypeError(
            f"{name}: expected PyArrow ListArray/LargeListArray of structs with pt/eta/phi/mass fields, "
            f"got {type(obj).__name__}"
        )

    if isinstance(obj, Mapping):
        keys = set(obj.keys())
        f_pt = _pick_field(keys, ("pt", "PT", "pT"), name)
        f_eta = _pick_field(keys, ("eta", "Eta"), name)
        f_phi = _pick_field(keys, ("phi", "Phi"), name)
        f_m = _pick_field(keys, ("mass", "m", "M"), name)
        if "offsets" in keys:
            return (
                _np.asarray(obj["offsets"]),
                _np.asarray(obj[f_pt]),
                _np.asarray(obj[f_eta]),
                _np.asarray(obj[f_phi]),
                _np.asarray(obj[f_m]),
                "numpy",
            )
        pt_o, pt_v, kind = _as_jagged(obj[f_pt])
        eta_o, eta_v, _ = _as_jagged(obj[f_eta])
        phi_o, phi_v, _ = _as_jagged(obj[f_phi])
        m_o, m_v, _ = _as_jagged(obj[f_m])
        off, (pt_v, eta_v, phi_v, m_v) = _align_jagged(
            [(pt_o, pt_v), (eta_o, eta_v), (phi_o, phi_v), (m_o, m_v)],
            [f"{name}.{f_pt}", f"{name}.{f_eta}", f"{name}.{f_phi}", f"{name}.{f_m}"],
        )
        return off, pt_v, eta_v, phi_v, m_v, kind

    raise TypeError(
        f"{name}: expected (offsets, pt, eta, phi, m) tuple, (pt, eta, phi, m) jagged tuple, "
        f"Awkward Array, PyArrow ListArray of structs, or dict; got {type(obj).__name__}"
    )


def _extract_met_columns(met_pt: Any, met_phi: Any):
    if met_phi is not None:
        pt_v, k1 = _as_flat(met_pt)
        phi_v, _ = _as_flat(met_phi)
        return pt_v, phi_v, k1

    if isinstance(met_pt, tuple) and len(met_pt) == 2:
        pt_v, k1 = _as_flat(met_pt[0])
        phi_v, _ = _as_flat(met_pt[1])
        return pt_v, phi_v, k1

    if _is_awkward(met_pt):
        import awkward as ak

        fields = set(ak.fields(met_pt))
        f_pt = _pick_field(fields, ("pt", "PT", "pT", "MET"), "met")
        f_phi = _pick_field(fields, ("phi", "Phi", "MET_phi"), "met")
        pt_v, _ = _as_flat(met_pt[f_pt])
        phi_v, _ = _as_flat(met_pt[f_phi])
        return pt_v, phi_v, "awkward"

    if _is_arrow(met_pt):
        import pyarrow as pa

        arr = met_pt.combine_chunks() if isinstance(met_pt, pa.ChunkedArray) else met_pt
        if pa.types.is_struct(arr.type):
            fields = {arr.type[i].name for i in range(arr.type.num_fields)}
            f_pt = _pick_field(fields, ("pt", "PT", "pT", "MET"), "met")
            f_phi = _pick_field(fields, ("phi", "Phi", "MET_phi"), "met")
            return (
                arr.field(f_pt).to_numpy(zero_copy_only=False),
                arr.field(f_phi).to_numpy(zero_copy_only=False),
                "arrow",
            )

    if isinstance(met_pt, Mapping):
        keys = set(met_pt.keys())
        f_pt = _pick_field(keys, ("pt", "PT", "pT", "MET"), "met")
        f_phi = _pick_field(keys, ("phi", "Phi", "MET_phi"), "met")
        pt_v, k1 = _as_flat(met_pt[f_pt])
        phi_v, _ = _as_flat(met_pt[f_phi])
        return pt_v, phi_v, k1

    if isinstance(met_pt, _np.ndarray) and met_pt.ndim == 2 and met_pt.shape[1] == 2:
        return (
            _np.ascontiguousarray(met_pt[:, 0]),
            _np.ascontiguousarray(met_pt[:, 1]),
            "numpy",
        )

    raise TypeError(
        "met: pass (met_pt, met_phi) as two arguments or a 2-tuple / Awkward record / PyArrow struct"
    )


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
    raise ValueError(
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
    off = _np.asarray(offsets, dtype=_np.int64)
    val = _np.asarray(values)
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
    off = _np.asarray(offsets, dtype=_np.int64)
    val = _np.asarray(values)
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
) -> JetsLepsIsrResult:
    """GIL-released columnar ``JetsLeps_ISR`` batch solver on raw NumPy arrays.

    Zero-copy borrows contiguous ``float32`` and ``float64`` NumPy arrays and widens ``float32``
    to ``float64`` in registers. Events with ``Njet == 0`` are handled gracefully with
    ``valid[i] = False``, ``NaN`` float observables, ``0`` counts, and empty index lists.
    """
    raw = _ext.jets_leps_isr_batch(
        _np.asarray(jet_offsets),
        _np.asarray(jet_pt),
        _np.asarray(jet_eta),
        _np.asarray(jet_phi),
        _np.asarray(jet_m),
        _np.asarray(lep_offsets),
        _np.asarray(lep_pt),
        _np.asarray(lep_eta),
        _np.asarray(lep_phi),
        _np.asarray(lep_m),
        _np.asarray(met_pt),
        _np.asarray(met_phi),
        None if jet_is_btag is None else _np.asarray(jet_is_btag),
        parallel,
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
) -> LepsIsrResult:
    """GIL-released columnar ``Leps_ISR`` batch solver on raw NumPy arrays.

    Events with ``Nlep < 2`` are handled gracefully with ``valid[i] = False``, ``NaN`` float
    observables, ``0`` counts, and empty index lists.
    """
    raw = _ext.leps_isr_batch(
        _np.asarray(jet_offsets),
        _np.asarray(jet_pt),
        _np.asarray(jet_eta),
        _np.asarray(jet_phi),
        _np.asarray(jet_m),
        _np.asarray(lep_offsets),
        _np.asarray(lep_pt),
        _np.asarray(lep_eta),
        _np.asarray(lep_phi),
        _np.asarray(lep_m),
        _np.asarray(met_pt),
        _np.asarray(met_phi),
        parallel,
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
) -> JetsLepsIsrResult:
    """High-level columnar ``JetsLeps_ISR`` solver for NumPy, Awkward Array, and PyArrow.

    ``jets`` and ``leptons`` may each be:
      - an Awkward ``Array`` with ``pt``/``eta``/``phi``/(``mass`` or ``m``) fields,
      - a PyArrow ``ListArray``/``LargeListArray`` of structs with ``pt``/``eta``/``phi``/``mass``,
      - a 5-tuple ``(offsets, pt, eta, phi, m)`` of NumPy arrays,
      - a 4-tuple ``(pt, eta, phi, m)`` of jagged Awkward/PyArrow/``(offsets, values)`` arrays, or
      - ``None`` for ``leptons`` (0 leptons in every event).

    ``met_pt`` and ``met_phi`` may be passed as two 1D arrays, or ``met_pt`` alone as a
    ``(met_pt, met_phi)`` tuple, Awkward record array, or PyArrow struct array.
    """
    m_pt, m_phi, m_kind = _extract_met_columns(met_pt, met_phi)
    n_events = len(m_pt)
    j_off, j_pt, j_eta, j_phi, j_m, j_kind = _extract_collection(jets, "jets", n_events)
    l_off, l_pt, l_eta, l_phi, l_m, l_kind = _extract_collection(leptons, "leptons", n_events)

    btag_vals = None
    if jet_is_btag is not None:
        if _is_jagged_input(jet_is_btag):
            b_off, b_v, _ = _as_jagged(jet_is_btag, default_empty_dtype=_np.bool_)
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
            btag_vals, _ = _as_flat(jet_is_btag)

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
) -> LepsIsrResult:
    """High-level columnar ``Leps_ISR`` solver for NumPy, Awkward Array, and PyArrow.

    Accepts the same container formats as :func:`jets_leps_isr`; ``jets`` may also be ``None``
    when evaluating events without hadronic recoil.
    """
    m_pt, m_phi, m_kind = _extract_met_columns(met_pt, met_phi)
    n_events = len(m_pt)
    j_off, j_pt, j_eta, j_phi, j_m, j_kind = _extract_collection(jets, "jets", n_events)
    l_off, l_pt, l_eta, l_phi, l_m, l_kind = _extract_collection(leptons, "leptons", n_events)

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
) -> JetsLepsIsrEvent:
    """Single-event ``JetsLeps_ISR`` convenience wrapper accepting either
    ``(jets, leptons, met)`` or ``(jets, leptons, met_pt, met_phi)``."""
    met_arg = (met, met_phi) if met_phi is not None else met
    return jets_leps_isr_event(
        jets,
        leptons,
        met_arg,
        cartesian=cartesian,
        jet_is_btag=jet_is_btag,
    )


def __getattr__(name: str) -> Any:
    if name == "diagnostics":
        import importlib

        mod = importlib.import_module(f"{__name__}.diagnostics")
        globals()["diagnostics"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
