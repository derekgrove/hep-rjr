"""Publication-grade RJR diagnostic plots built on ``hep-fig`` v1.0+.

Every plotting function in this module uses a lazy import of ``hep_fig`` so that
``import hep_rjr`` and ``from hep_rjr import diagnostics`` work in NumPy-only
environments without ``hep-fig`` installed.  Calling any plot builder without
``hep-fig`` raises a clear :class:`ImportError` pointing to
``pip install "hep-rjr[plots]"``.

All builders accept columnar NumPy, Awkward Array, or PyArrow outputs from
:func:`hep_rjr.jets_leps_isr` / :func:`hep_rjr.leps_isr` (automatically filtering
by ``valid`` masks and finite values), return a live customizable
:class:`hep_fig.Figure` (or rendered :class:`hep_fig.Figure` for
:func:`correlation_matrix`), and optionally save directly when ``out=...`` is
provided.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import os
from typing import Any

import numpy as np

__all__ = [
    "isr_plateau",
    "combinatoric_margin",
    "jigsaw_comparison",
    "correlation_matrix",
    "boost_ladder",
    "candidate_sensitivity",
    "overview",
]

PathLike = str | os.PathLike[str]

# Colourblind-safe palette aligned with hep-fig's default palette.
_PALETTE: tuple[str, ...] = (
    "#3F90DA",
    "#BD1F01",
    "#3D9350",
    "#832DB6",
    "#FFA90E",
    "#E76300",
    "#6CA3A8",
    "#A96B59",
)

_LINE_STYLES: tuple[str, ...] = ("solid", "dashed", "dashdot", "dotted", "longdash")

# Canonical parent -> child TLatex labels for ISR recoil trees.
_CANONICAL_EDGE_LABELS: dict[str, str] = {
    "CM": "LAB #rightarrow CM",
    "ISR": "CM #rightarrow ISR",
    "S": "CM #rightarrow S",
    "X2a": "S #rightarrow X_{2a}",
    "X2b": "S #rightarrow X_{2b}",
    "Va": "X_{2a} #rightarrow V_{a}",
    "Vb": "X_{2b} #rightarrow V_{b}",
    "Ia": "X_{2a} #rightarrow I_{a}",
    "Ib": "X_{2b} #rightarrow I_{b}",
    "X1a": "X_{2a} #rightarrow X_{1a}",
    "X1b": "X_{2b} #rightarrow X_{1b}",
    "Pa": "S #rightarrow P_{a}",
    "Pb": "S #rightarrow P_{b}",
}


# ---------------------------------------------------------------------------
# Lazy dependency import & common figure helpers
# ---------------------------------------------------------------------------


def _import_hep_fig() -> Any:
    """Lazily import ``hep_fig`` (>= 1.0) only when a diagnostic plot is built."""
    try:
        import hep_fig  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            'hep_rjr.diagnostics requires hep-fig>=1.0: pip install "hep-rjr[plots]"'
        ) from exc
    return hep_fig


def _make_figure(
    hf: Any,
    *,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    suptitle: str | None = None,
    width: float | None = None,
    height: float | None = None,
    grid_header: bool = False,
) -> Any:
    """Create a ``hep_fig.Figure`` with clean generic defaults."""
    eff_status = "" if (experiment == "none" and status is None) else status
    if grid_header and lumi is not None:
        return hf.Figure(
            experiment=experiment,
            status=eff_status,
            header_right=lumi,
            suptitle=suptitle,
            width=width,
            height=height,
        )
    return hf.Figure(
        experiment=experiment,
        status=eff_status,
        lumi=lumi,
        suptitle=suptitle,
        width=width,
        height=height,
    )


def _maybe_save(fig: Any, out: PathLike | None, dpi: float) -> Any:
    if out is not None:
        fig.save(out, dpi=float(dpi))
    return fig


def _add_step_overlay(
    panel: Any,
    values: np.ndarray,
    edges: np.ndarray,
    *,
    label: str,
    color: str,
    style: str = "solid",
    fill_alpha: float = 0.16,
    line_width: float = 2.1,
    zorder: float = 4.0,
) -> None:
    """Draw a semi-transparent filled step histogram with a crisp outline."""
    vals = values.tolist()
    edg = edges.tolist()
    if fill_alpha > 0.0:
        panel.add_hist(
            vals,
            edges=edg,
            label=None,
            draw="stepfilled",
            color=color,
            alpha=fill_alpha,
            width=0.0,
            zorder=zorder - 0.5,
        )
    panel.add_hist(
        vals,
        edges=edg,
        label=label,
        draw="step",
        color=color,
        style=style,
        width=line_width,
        zorder=zorder,
    )


def _step_curve_points(
    edges: np.ndarray,
    values: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Build step-like (x, y) vertices with NaN breaks at invalid bins for ``add_curve``."""
    xs: list[float] = []
    ys: list[float] = []
    n = len(values)
    for i in range(n):
        v = float(values[i])
        if math.isfinite(v):
            xs.append(float(edges[i]))
            ys.append(v)
            xs.append(float(edges[i + 1]))
            ys.append(v)
        elif xs and math.isfinite(ys[-1]):
            xs.append(float(edges[i]))
            ys.append(math.nan)
    return xs, ys


# ---------------------------------------------------------------------------
# NumPy / Awkward / PyArrow / EventTrace data extraction helpers
# ---------------------------------------------------------------------------


def _to_1d_float(arr: Any) -> np.ndarray:
    """Convert a NumPy, Awkward, PyArrow, or Python sequence to 1D float64."""
    mod = type(arr).__module__
    if mod.startswith("pyarrow"):
        raw = arr.to_numpy(zero_copy_only=False)
        return np.asarray(raw, dtype=np.float64).ravel()
    if mod.startswith("awkward"):
        try:
            import awkward as ak  # type: ignore[import-not-found]

            raw = ak.to_numpy(arr, allow_missing=True)
            if np.ma.isMaskedArray(raw):
                raw = np.ma.filled(raw.astype(np.float64), np.nan)
            return np.asarray(raw, dtype=np.float64).ravel()
        except Exception:
            pass
    return np.asarray(arr, dtype=np.float64).ravel()


def _to_1d_bool(arr: Any) -> np.ndarray:
    """Convert a NumPy, Awkward, PyArrow, or Python sequence to 1D bool."""
    mod = type(arr).__module__
    if mod.startswith("pyarrow"):
        raw = arr.to_numpy(zero_copy_only=False)
        return np.asarray(raw, dtype=np.bool_).ravel()
    if mod.startswith("awkward"):
        try:
            import awkward as ak  # type: ignore[import-not-found]

            raw = ak.to_numpy(arr, allow_missing=False)
            return np.asarray(raw, dtype=np.bool_).ravel()
        except Exception:
            pass
    return np.asarray(arr, dtype=np.bool_).ravel()


def _has_field(obj: Any, name: str) -> bool:
    if isinstance(obj, Mapping):
        return name in obj
    if hasattr(obj, name):
        return True
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) and len(obj) > 0:
        first = obj[0]
        if hasattr(first, "observables") and callable(first.observables):
            first = first.observables()
        return hasattr(first, name) or (isinstance(first, Mapping) and name in first)
    return False


def _extract_raw_field(obj: Any, name: str) -> np.ndarray:
    """Extract a raw 1D float64 array for field *name* without applying ``valid`` yet."""
    if isinstance(obj, Mapping):
        if name not in obj:
            raise KeyError(f"Result mapping does not contain required field {name!r}")
        return _to_1d_float(obj[name])
    if hasattr(obj, name):
        return _to_1d_float(getattr(obj, name))
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        vals: list[float] = []
        for item in obj:
            ev = item.observables() if (hasattr(item, "observables") and callable(item.observables)) else item
            if isinstance(ev, Mapping):
                vals.append(float(ev[name]))
            else:
                vals.append(float(getattr(ev, name)))
        return np.asarray(vals, dtype=np.float64)
    raise TypeError(
        f"Expected a hep_rjr result, mapping, or event sequence containing {name!r} "
        f"(got {type(obj).__name__})"
    )


def _extract_valid_mask(obj: Any, length: int) -> np.ndarray:
    """Return a 1D boolean validity mask of length *length*."""
    if isinstance(obj, Mapping) and "valid" in obj:
        mask = _to_1d_bool(obj["valid"])
    elif hasattr(obj, "valid"):
        mask = _to_1d_bool(obj.valid)
    else:
        return np.ones(length, dtype=np.bool_)
    if len(mask) != length:
        raise ValueError(
            f"result.valid length ({len(mask)}) does not match field length ({length})"
        )
    return mask


def _extract_valid_1d(result: Any, field: str) -> np.ndarray:
    """Extract finite valid float64 values for *field* from *result*."""
    arr = _extract_raw_field(result, field)
    if len(arr) == 0:
        return arr
    mask = _extract_valid_mask(result, len(arr)) & np.isfinite(arr)
    return arr[mask]


def _extract_valid_pair(result: Any, x_field: str, y_field: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract aligned finite valid (x, y) arrays from *result*."""
    x = _extract_raw_field(result, x_field)
    y = _extract_raw_field(result, y_field)
    if len(x) != len(y):
        raise ValueError(
            f"Field lengths do not match: {x_field!r} ({len(x)}) vs {y_field!r} ({len(y)})"
        )
    if len(x) == 0:
        return x, y
    mask = _extract_valid_mask(result, len(x)) & np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _trace_margin_rel(trace: Any) -> float | None:
    """Return relative outer combinatoric margin ``delta_M_T^2 / M_{T,winner}^2`` or ``None``."""
    n_cand = getattr(trace, "n_outer_candidates", None)
    if n_cand is not None and int(n_cand) < 2:
        return None
    cands = trace.candidates()
    if len(cands) < 2:
        return None
    c0 = cands[0]
    c1 = cands[1]
    winner_metric = float(c0.get("outer_metric", 0.0))
    if "delta_outer_from_winner" in c1:
        delta = float(c1["delta_outer_from_winner"])
    else:
        delta = float(c1.get("outer_metric", winner_metric)) - winner_metric
    if not (math.isfinite(winner_metric) and math.isfinite(delta)):
        return None
    denom = max(abs(winner_metric), 1e-30)
    return max(delta, 0.0) / denom


def _trace_n_jets(trace: Any) -> int:
    """Return total jet multiplicity of a traced ``JetsLeps_ISR`` event."""
    obs = trace.observables()
    return int(obs.n_jet_isr) + int(obs.n_jet_s)


def _trace_m_i(trace: Any) -> float:
    """Extract invisible system invariant mass ``M_I`` from an ``EventTrace``."""
    if hasattr(trace, "to_dict") and callable(trace.to_dict):
        d = trace.to_dict()
        p2 = d.get("phase2_invisible_split")
        if isinstance(p2, Mapping) and "m_i" in p2:
            val = float(p2["m_i"])
            return val if math.isfinite(val) else math.nan
    try:
        x1a = trace.four_vector_in("X1a", "LAB")
        x1b = trace.four_vector_in("X1b", "LAB")
        val = float((x1a + x1b).m)
        return val if math.isfinite(val) else math.nan
    except Exception:
        return math.nan


def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-based) in pure NumPy, matching ``scipy.stats.rankdata``."""
    n = len(a)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pairwise_corr(x: np.ndarray, y: np.ndarray, method: str) -> float | None:
    """Compute Pearson or Spearman correlation on finite pairs, returning ``None`` if undefined."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return None
    xv = x[mask]
    yv = y[mask]
    if method == "spearman":
        xv = _rankdata_avg(xv)
        yv = _rankdata_avg(yv)
    dx = xv - np.mean(xv)
    dy = yv - np.mean(yv)
    sx = float(np.sqrt(np.dot(dx, dx)))
    sy = float(np.sqrt(np.dot(dy, dy)))
    if sx <= 0.0 or sy <= 0.0:
        return None
    r = float(np.dot(dx, dy) / (sx * sy))
    if not math.isfinite(r):
        return None
    return max(-1.0, min(1.0, r))


def _auto_range(
    values: np.ndarray,
    *,
    lo_pct: float = 1.0,
    hi_pct: float = 99.0,
    pad_frac: float = 0.06,
    clamp_min: float | None = None,
    fallback: tuple[float, float] = (0.0, 1.0),
) -> tuple[float, float]:
    """Compute a clean robust (lo, hi) axis range from finite 1D data."""
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return fallback
    if len(finite) <= 8:
        lo = float(np.min(finite))
        hi = float(np.max(finite))
    else:
        lo = float(np.percentile(finite, lo_pct))
        hi = float(np.percentile(finite, hi_pct))
    span = hi - lo
    if span <= 0.0:
        half = max(abs(lo) * 0.15, 1.0)
        lo -= half
        hi += half
    else:
        lo -= pad_frac * span
        hi += pad_frac * span
    if clamp_min is not None:
        lo = max(clamp_min, lo)
        if hi <= lo:
            hi = lo + max(abs(lo) * 0.2, 1.0)
    return (lo, hi)


def _solve_tree_series(tree: Any, events: Sequence[Any], frame: Any) -> np.ndarray:
    """Evaluate a ``LabTree`` across *events* and extract ``solved.mass(frame)`` (or callable)."""
    vals: list[float] = []
    group_names: set[str] | None = None
    for ev in events:
        if hasattr(ev, "mass") and callable(ev.mass):
            solved = ev
        elif isinstance(ev, Mapping):
            solved = tree.analyze(**ev)
        elif isinstance(ev, (tuple, list)) and len(ev) == 3:
            solved = tree.analyze(visible=ev[0], combinatoric=ev[1], invisible_met=ev[2])
        elif isinstance(ev, (tuple, list)) and len(ev) == 2:
            first, second = ev
            if group_names is None and hasattr(tree, "group_names"):
                group_names = set(tree.group_names())
            is_comb = (
                isinstance(first, Mapping)
                and bool(first)
                and group_names is not None
                and all(isinstance(k, str) and k in group_names for k in first)
            )
            if is_comb:
                solved = tree.analyze(combinatoric=first, invisible_met=second)
            else:
                solved = tree.analyze(visible=first, invisible_met=second)
        else:
            raise TypeError(
                "Each event in (LabTree, events, frame) must be a kwargs dict, "
                "(visible, invisible_met), (visible, combinatoric, invisible_met), "
                "or a pre-solved SolvedTree"
            )
        if callable(frame):
            vals.append(float(frame(solved)))
        else:
            vals.append(float(solved.mass(frame)))
    return np.asarray(vals, dtype=np.float64)


# ---------------------------------------------------------------------------
# Internal reusable panel builders (shared between single figures and overview)
# ---------------------------------------------------------------------------


def _populate_isr_plateau(
    panel: Any,
    pt_isr: np.ndarray,
    r_isr: np.ndarray,
    *,
    pt_range: tuple[float, float] | None = None,
    risr_range: tuple[float, float] = (0.45, 1.15),
    bins: int | tuple[int, int] = (36, 36),
    reference_ratio: float | None = None,
    reference_label: str | None = None,
    show_profile: bool = True,
    show_iqr: bool = True,
    palette: str = "viridis",
    compact: bool = False,
) -> None:
    if isinstance(bins, int):
        nx = ny = max(1, int(bins))
    else:
        nx, ny = max(1, int(bins[0])), max(1, int(bins[1]))

    if pt_range is None:
        eff_pt_range = _auto_range(
            pt_isr,
            lo_pct=1.0,
            hi_pct=99.0,
            pad_frac=0.05,
            clamp_min=0.0,
            fallback=(0.0, 1000.0),
        )
    else:
        eff_pt_range = (float(pt_range[0]), float(pt_range[1]))

    eff_risr_range = (float(risr_range[0]), float(risr_range[1]))
    panel.set_x_axis(title="p_{T}^{ISR} [GeV]", range=eff_pt_range)
    panel.set_y_axis(title="R_{ISR}", range=eff_risr_range)
    panel.set_grid(x=True, y=True, style="dotted", over_heatmap=False)

    h2d, x_edges, y_edges = np.histogram2d(
        pt_isr,
        r_isr,
        bins=(nx, ny),
        range=[eff_pt_range, eff_risr_range],
    )
    z_max = float(np.max(h2d)) if h2d.size > 0 else 0.0
    hm_kwargs: dict[str, Any] = {
        "x_edges": x_edges.tolist(),
        "y_edges": y_edges.tolist(),
        "mask_zeros": True,
        "colorbar": True,
        "palette": palette,
        "z_title": "Events" if compact else "Events / bin",
        "zorder": 1.0,
    }
    if z_max <= 0.0:
        hm_kwargs["z_range"] = (0.0, 1.0)
    panel.add_heatmap(h2d.T.tolist(), **hm_kwargs)

    # Compute binned median and IQR (25-75%) profile along pT^ISR.
    if (show_profile or show_iqr) and len(pt_isr) > 0:
        n_prof = min(nx, 14 if compact else 18)
        prof_edges = np.linspace(eff_pt_range[0], eff_pt_range[1], n_prof + 1)
        in_win = (
            (pt_isr >= eff_pt_range[0])
            & (pt_isr <= eff_pt_range[1])
            & (r_isr >= eff_risr_range[0])
            & (r_isr <= eff_risr_range[1])
        )
        pt_in = pt_isr[in_win]
        r_in = r_isr[in_win]

        min_bin = 3 if len(pt_in) >= 20 else 1
        px: list[float] = []
        q25: list[float] = []
        q50: list[float] = []
        q75: list[float] = []
        for i in range(n_prof):
            lo, hi = prof_edges[i], prof_edges[i + 1]
            sel = (pt_in >= lo) & (pt_in <= hi if i == n_prof - 1 else pt_in < hi)
            vals = r_in[sel]
            if len(vals) >= min_bin:
                px.append(float(0.5 * (lo + hi)))
                p25, p50, p75 = np.percentile(vals, [25.0, 50.0, 75.0])
                q25.append(float(p25))
                q50.append(float(p50))
                q75.append(float(p75))

        if show_iqr and len(px) >= 2:
            panel.add_band(
                px,
                q25,
                q75,
                label="IQR (25#minus75%)",
                color="#FFFFFF",
                alpha=0.38,
                edge_color="#111111",
                edge_style="solid",
                edge_width=1.0,
                zorder=6.0,
            )
        if show_profile and len(px) >= 1:
            panel.add_curve(
                px,
                q50,
                label="Bin median",
                color="#111111",
                width=2.1,
                marker="circle",
                marker_size=0.85 if compact else 1.1,
                marker_edge="#FFFFFF",
                glow=True,
                glow_alpha=0.55,
                zorder=8.0,
            )

    if reference_ratio is not None and math.isfinite(float(reference_ratio)):
        ref_val = float(reference_ratio)
        ref_lbl = (
            str(reference_label)
            if reference_label is not None
            else f"Reference ({ref_val:.3f})"
        )
        # Draw a thin dashed curve spanning the frame so it enters the legend cleanly,
        # paired with an HLine for full-width crispness.
        panel.add_curve(
            [eff_pt_range[0], eff_pt_range[1]],
            [ref_val, ref_val],
            label=ref_lbl,
            color="#D62728",
            width=2.0,
            style="dashed",
            glow=True,
            glow_alpha=0.40,
            zorder=9.0,
        )

    if z_max <= 0.0:
        panel.add_annotation(
            "No valid events in range",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )

    panel.legend(
        pos="bottom-right",
        ncol=1,
        frame=True,
        bg="#FFFFFF",
        alpha=0.88,
        size=0.024 if compact else 0.028,
    )


def _populate_combinatoric_margin(
    panel: Any,
    traces: Sequence[Any] | None,
    *,
    groups: Mapping[str, Sequence[Any]] | None = None,
    bins: int = 30,
    x_range: tuple[float, float] = (-4.0, 2.0),
    ambiguous_threshold: float = 0.03,
    compact: bool = False,
) -> None:
    x_lo, x_hi = float(x_range[0]), float(x_range[1])
    n_bins = max(1, int(bins))
    edges = np.linspace(x_lo, x_hi, n_bins + 1)

    panel.set_x_axis(
        title="log_{10}(#Delta M_{T}^{2} / M_{T,winner}^{2})",
        range=(x_lo, x_hi),
    )
    panel.set_y_axis(title="Fraction of events / bin")
    panel.set_grid(x=True, y=True, style="dotted")

    # Build grouped margin arrays.
    grouped_rel: list[tuple[str, np.ndarray]] = []
    if groups is not None:
        for grp_label, grp_traces in groups.items():
            rels = [r for t in grp_traces if (r := _trace_margin_rel(t)) is not None]
            if rels:
                grouped_rel.append((str(grp_label), np.asarray(rels, dtype=np.float64)))
    else:
        buckets: dict[str, list[float]] = {
            "N_{jet} = 2": [],
            "N_{jet} = 3": [],
            "N_{jet} #geq 4": [],
        }
        for t in (traces or ()):
            rel = _trace_margin_rel(t)
            if rel is None:
                continue
            nj = _trace_n_jets(t)
            if nj == 2:
                buckets["N_{jet} = 2"].append(rel)
            elif nj == 3:
                buckets["N_{jet} = 3"].append(rel)
            elif nj >= 4:
                buckets["N_{jet} #geq 4"].append(rel)
        for lbl, vals in buckets.items():
            if vals:
                grouped_rel.append((lbl, np.asarray(vals, dtype=np.float64)))

    # Shaded ambiguous region below threshold.
    thresh_log: float | None = None
    if ambiguous_threshold is not None and float(ambiguous_threshold) > 0.0:
        thresh_log = math.log10(float(ambiguous_threshold))
        if thresh_log > x_lo:
            panel.add_vspan(
                x_lo,
                min(thresh_log, x_hi),
                color="#BD1F01",
                alpha=0.12,
                label=f"Ambiguous (<{float(ambiguous_threshold) * 100.0:g}%)",
                zorder=1.0,
            )
            if thresh_log < x_hi:
                panel.add_vline(
                    thresh_log,
                    color="#BD1F01",
                    style="dashed",
                    width=1.6,
                    zorder=7.0,
                )

    floor_val = 10.0 ** (x_lo + 1e-6)
    all_rels: list[np.ndarray] = []
    max_y = 0.0
    for idx, (grp_label, rels) in enumerate(grouped_rel):
        all_rels.append(rels)
        log_vals = np.log10(np.maximum(rels, floor_val))
        counts, _ = np.histogram(log_vals, bins=edges)
        tot = float(counts.sum())
        frac = counts / tot if tot > 0.0 else counts.astype(np.float64)
        if frac.size > 0:
            max_y = max(max_y, float(np.max(frac)))
        med = float(np.median(log_vals))
        lbl = f"{grp_label} (med {med:+.2f})" if compact else f"{grp_label} (med {med:+.2f}, n={len(rels)})"
        _add_step_overlay(
            panel,
            frac,
            edges,
            label=lbl,
            color=_PALETTE[idx % len(_PALETTE)],
            style=_LINE_STYLES[idx % len(_LINE_STYLES)],
            fill_alpha=0.16,
            line_width=2.1,
            zorder=4.0 + 0.2 * idx,
        )

    if all_rels:
        pooled = np.concatenate(all_rels)
        if max_y > 0.0:
            headroom = 2.08 if compact else 1.68
            panel.set_y_axis(range=(0.0, max_y * headroom))
        if ambiguous_threshold is not None and float(ambiguous_threshold) > 0.0:
            n_amb = int(np.sum(pooled < float(ambiguous_threshold)))
            frac_amb = 100.0 * n_amb / len(pooled)
            amb_text = (
                f"Amb: {frac_amb:.1f}%"
                if compact
                else f"Ambiguous: {frac_amb:.1f}% ({n_amb}/{len(pooled)})"
            )
            panel.add_annotation(
                amb_text,
                0.03,
                0.94,
                coords="axes",
                align="top-left",
                color="#8B1A00",
                size=0.025 if compact else 0.029,
                bg="#FFFFFF",
                bg_alpha=0.86,
                border="#E2B4AC",
                rx=3.0,
                zorder=15.0,
            )
    else:
        panel.set_y_axis(range=(0.0, 1.0))
        panel.add_annotation(
            "No events with #geq 2 ISR candidates",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )

    panel.legend(
        pos="top-right",
        ncol=1,
        frame=True,
        bg="#FFFFFF",
        alpha=0.88,
        size=0.026 if compact else 0.029,
    )


def _edge_display_label(frame: str, sample_obj: Any | None) -> str:
    if frame in _CANONICAL_EDGE_LABELS:
        return _CANONICAL_EDGE_LABELS[frame]
    if sample_obj is not None and hasattr(sample_obj, "frame_info") and callable(sample_obj.frame_info):
        try:
            info = sample_obj.frame_info(frame)
            parent_id = info.get("parent")
            if parent_id is not None and hasattr(sample_obj, "frame_names"):
                names = sample_obj.frame_names()
                if 0 <= int(parent_id) < len(names):
                    return f"{names[int(parent_id)]} #rightarrow {frame}"
        except Exception:
            pass
    return str(frame)


def _populate_boost_ladder(
    panel: Any,
    traces: Sequence[Any],
    *,
    frames: Sequence[str] = ("CM", "S", "X2a", "X2b"),
    quantity: str = "gamma",
    bins: int = 36,
    x_range: tuple[float, float] | None = None,
    log_x: bool | None = None,
    log_y: bool | None = None,
    warn_gamma: float | None = 20.0,
    compact: bool = False,
) -> None:
    qty = quantity.strip().lower()
    if qty not in ("gamma", "beta"):
        raise ValueError(f"quantity must be 'gamma' or 'beta' (got {quantity!r})")

    eff_log_x = (qty == "gamma") if log_x is None else bool(log_x)
    eff_log_y = (qty == "gamma") if log_y is None else bool(log_y)
    n_bins = max(1, int(bins))

    sample_obj = traces[0] if len(traces) > 0 else None
    per_frame: list[tuple[str, np.ndarray]] = []
    for frame in frames:
        vals: list[float] = []
        found_any = False
        for obj in traces:
            try:
                beta_vec, gamma = obj.edge_boost(frame)
                found_any = True
            except ValueError:
                continue
            val = float(gamma) if qty == "gamma" else float(beta_vec.mag)
            if math.isfinite(val):
                vals.append(val)
        if len(traces) > 0 and not found_any:
            raise ValueError(f"Frame {frame!r} was not found in any provided trace/SolvedTree")
        lbl = _edge_display_label(str(frame), sample_obj)
        per_frame.append((lbl, np.asarray(vals, dtype=np.float64)))

    non_empty = [arr for _, arr in per_frame if len(arr) > 0]
    pooled = np.concatenate(non_empty) if non_empty else np.empty(0, dtype=np.float64)

    if x_range is not None:
        x_lo, x_hi = float(x_range[0]), float(x_range[1])
    elif qty == "gamma":
        x_lo = 1.0
        hi_data = float(np.percentile(pooled, 99.5)) * 1.4 if len(pooled) > 0 else 30.0
        hi_warn = float(warn_gamma) * 2.0 if warn_gamma is not None else 10.0
        x_hi = max(hi_data, hi_warn, 5.0)
    else:
        x_lo, x_hi = (1e-3, 1.0) if eff_log_x else (0.0, 1.0)

    if eff_log_x:
        x_lo = max(x_lo, 1e-3 if qty == "beta" else 1.0)
        if x_hi <= x_lo:
            x_hi = x_lo * 10.0
        edges = np.geomspace(x_lo, x_hi, n_bins + 1)
    else:
        if x_hi <= x_lo:
            x_hi = x_lo + 1.0
        edges = np.linspace(x_lo, x_hi, n_bins + 1)

    x_title = "Edge Lorentz factor #gamma" if qty == "gamma" else "Edge boost |#beta|"
    panel.set_x_axis(title=x_title, range=(x_lo, x_hi), log=eff_log_x)
    panel.set_y_axis(title="Fraction of events / bin", log=eff_log_y)
    panel.set_grid(x=True, y=True, style="dotted")

    if qty == "gamma" and warn_gamma is not None and float(warn_gamma) < x_hi:
        wg = float(warn_gamma)
        panel.add_vspan(
            max(wg, x_lo),
            x_hi,
            color="#BD1F01",
            alpha=0.12,
            label=f"#gamma > {wg:g}",
            zorder=1.0,
        )
        if wg > x_lo:
            panel.add_vline(wg, color="#BD1F01", style="dashed", width=1.6, zorder=7.0)

    max_y = 0.0
    min_pos = math.inf
    any_plotted = False
    for idx, (edge_lbl, arr) in enumerate(per_frame):
        if len(arr) == 0:
            continue
        any_plotted = True
        counts, _ = np.histogram(arr, bins=edges)
        tot = float(len(arr))
        frac = counts / tot if tot > 0.0 else counts.astype(np.float64)
        if frac.size > 0:
            max_y = max(max_y, float(np.max(frac)))
            pos_bins = frac[frac > 0.0]
            if pos_bins.size > 0:
                min_pos = min(min_pos, float(np.min(pos_bins)))
        med = float(np.median(arr))
        p99 = float(np.percentile(arr, 99.0))
        if qty == "gamma":
            lbl = (
                f"{edge_lbl} ({med:.2f} / {p99:.1f})"
                if compact
                else f"{edge_lbl} (med {med:.2f}, p99 {p99:.1f})"
            )
        else:
            lbl = (
                f"{edge_lbl} ({med:.2f} / {p99:.2f})"
                if compact
                else f"{edge_lbl} (med {med:.2f}, p99 {p99:.2f})"
            )
        _add_step_overlay(
            panel,
            frac,
            edges,
            label=lbl,
            color=_PALETTE[idx % len(_PALETTE)],
            style=_LINE_STYLES[idx % len(_LINE_STYLES)],
            fill_alpha=0.15,
            line_width=2.1,
            zorder=4.0 + 0.2 * idx,
        )

    if any_plotted and max_y > 0.0:
        if eff_log_y:
            y_lo = max(1e-4, min_pos * 0.4) if math.isfinite(min_pos) else 1e-4
            y_hi = max(2.0, max_y * (25.0 if compact else 18.0))
            if y_hi <= y_lo * 10.0:
                y_hi = y_lo * 100.0
            panel.set_y_axis(range=(y_lo, y_hi), log=True)
        else:
            panel.set_y_axis(range=(0.0, max_y * (1.68 if compact else 1.48)), log=False)
    else:
        if eff_log_y:
            panel.set_y_axis(range=(1e-3, 1.0), log=True)
        else:
            panel.set_y_axis(range=(0.0, 1.0), log=False)
        panel.add_annotation(
            "No boost samples available",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )

    leg_pos = "top-right" if qty == "gamma" else "top-left"
    panel.legend(
        pos=leg_pos,
        ncol=1,
        frame=True,
        bg="#FFFFFF",
        alpha=0.88,
        size=0.025 if compact else 0.028,
    )


# ---------------------------------------------------------------------------
# Public Diagnostic Plot Builders (7 functions)
# ---------------------------------------------------------------------------


def isr_plateau(
    result: Any,
    *,
    pt_range: tuple[float, float] | None = None,
    risr_range: tuple[float, float] = (0.45, 1.15),
    bins: int | tuple[int, int] = (36, 36),
    reference_ratio: float | None = None,
    reference_label: str | None = None,
    show_profile: bool = True,
    show_iqr: bool = True,
    palette: str = "viridis",
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Plot the ``R_ISR`` vs ``pT^ISR`` recoil plateau with IQR band and bin-median profile.

    Parameters
    ----------
    result:
        Output from :func:`hep_rjr.jets_leps_isr` or :func:`hep_rjr.leps_isr`
        (NumPy, Awkward, or PyArrow fields), a mapping with ``pt_isr``/``r_isr``
        keys, or a sequence of single-event outputs / ``EventTrace`` objects.
    pt_range:
        Optional ``(min, max)`` range in GeV for ``pT^ISR`` (auto-derived if omitted).
    risr_range:
        Vertical range for ``R_ISR`` (default ``(0.45, 1.15)``).
    bins:
        ``(nx, ny)`` bin counts (or single integer for square binning).
    reference_ratio:
        Optional horizontal reference value (e.g. compressed mass ratio ``m_{X1}/m_{X2}``).
    reference_label:
        Optional legend label for ``reference_ratio``.
    show_profile:
        Overlay binned median ``R_ISR`` curve with markers.
    show_iqr:
        Overlay 25–75% interquartile shaded band along ``pT^ISR``.
    palette:
        ``hep-fig`` colormap name (default ``"viridis"``).
    experiment, status, lumi, title:
        Optional figure metadata and title.
    out, dpi:
        Optional output path (``.png``, ``.pdf``, ``.svg``) and raster DPI.
    """
    hf = _import_hep_fig()
    pt_isr, r_isr = _extract_valid_pair(result, "pt_isr", "r_isr")

    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        width=840.0,
        height=600.0,
    )
    panel = fig.panel(id="isr_plateau", title=title)
    _populate_isr_plateau(
        panel,
        pt_isr,
        r_isr,
        pt_range=pt_range,
        risr_range=risr_range,
        bins=bins,
        reference_ratio=reference_ratio,
        reference_label=reference_label,
        show_profile=show_profile,
        show_iqr=show_iqr,
        palette=palette,
        compact=False,
    )
    return _maybe_save(fig, out, dpi)


def combinatoric_margin(
    traces: Sequence[Any] | None = None,
    *,
    groups: Mapping[str, Sequence[Any]] | None = None,
    bins: int = 30,
    x_range: tuple[float, float] = (-4.0, 2.0),
    ambiguous_threshold: float = 0.03,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Plot the combinatoric decision margin ``log10(Delta M_T^2 / M_{T,winner}^2)``.

    Evaluates the separation between rank-1 and rank-0 outer ISR/S partition candidates
    from :class:`hep_rjr.EventTrace` objects (skipping single-jet events with fewer than
    two candidates).  Automatically stratifies by jet multiplicity (``N_jet = 2``,
    ``N_jet = 3``, ``N_jet >= 4``) unless explicit ``groups`` are supplied.
    """
    hf = _import_hep_fig()
    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        width=820.0,
        height=580.0,
    )
    panel = fig.panel(id="combinatoric_margin", title=title)
    _populate_combinatoric_margin(
        panel,
        traces,
        groups=groups,
        bins=bins,
        x_range=x_range,
        ambiguous_threshold=ambiguous_threshold,
        compact=False,
    )
    return _maybe_save(fig, out, dpi)


def jigsaw_comparison(
    series: Mapping[str, Any],
    *,
    bins: int | Sequence[float] = 36,
    x_range: tuple[float, float] | None = None,
    x_title: str = "Reconstructed mass scale [GeV]",
    y_title: str | None = None,
    normalize: bool = True,
    ratio: bool = True,
    ratio_range: tuple[float, float] = (0.0, 2.2),
    reference_lines: Mapping[str, float] | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Overlay observable distributions across jigsaw rules with optional ``Rule / Baseline`` pad.

    Each value in *series* may be either:
      - a 1D observable array (NumPy, Awkward, PyArrow, or Python sequence), OR
      - a 3-tuple ``(LabTree, events, frame)`` which automatically runs ``tree.analyze``
        across *events* and extracts ``solved.mass(frame)`` (or ``frame(solved)`` if
        *frame* is callable).
    """
    hf = _import_hep_fig()
    if not series:
        raise ValueError("jigsaw_comparison requires at least one entry in series")

    resolved: list[tuple[str, np.ndarray]] = []
    for label, raw in series.items():
        if (
            isinstance(raw, tuple)
            and len(raw) == 3
            and hasattr(raw[0], "analyze")
            and callable(raw[0].analyze)
        ):
            arr = _solve_tree_series(raw[0], raw[1], raw[2])
        else:
            arr = _to_1d_float(raw)
        resolved.append((str(label), arr[np.isfinite(arr)]))

    non_empty = [arr for _, arr in resolved if len(arr) > 0]
    pooled = np.concatenate(non_empty) if non_empty else np.empty(0, dtype=np.float64)

    if isinstance(bins, Sequence) and not isinstance(bins, (str, bytes)):
        edges = np.asarray(bins, dtype=np.float64)
        if edges.ndim != 1 or len(edges) < 2:
            raise ValueError("Explicit bins sequence must contain at least 2 bin edges")
        eff_x_range = (float(x_range[0]), float(x_range[1])) if x_range is not None else (float(edges[0]), float(edges[-1]))
    else:
        n_bins = max(1, int(bins))
        if x_range is not None:
            eff_x_range = (float(x_range[0]), float(x_range[1]))
        else:
            eff_x_range = _auto_range(
                pooled,
                lo_pct=1.0,
                hi_pct=99.0,
                pad_frac=0.08,
                fallback=(0.0, 1.0),
            )
            if reference_lines:
                ref_vals = [float(v) for v in reference_lines.values() if math.isfinite(float(v))]
                if ref_vals:
                    lo = min(eff_x_range[0], min(ref_vals) - 0.05 * max(eff_x_range[1] - eff_x_range[0], 1.0))
                    hi = max(eff_x_range[1], max(ref_vals) + 0.05 * max(eff_x_range[1] - eff_x_range[0], 1.0))
                    eff_x_range = (lo, hi)
        edges = np.linspace(eff_x_range[0], eff_x_range[1], n_bins + 1)

    show_ratio = bool(ratio) and len(resolved) >= 2
    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        suptitle=title if show_ratio else None,
        width=840.0,
        height=700.0 if show_ratio else 580.0,
    )

    eff_y_title = y_title if y_title is not None else (
        "Normalized events / bin" if normalize else "Events / bin"
    )
    main = fig.panel(
        id="main",
        title=None if show_ratio else title,
        x_title=x_title,
        y_title=eff_y_title,
        x_range=eff_x_range,
        edges=edges.tolist(),
        grid=True,
        grid_style="dotted",
        height=3.0,
    )

    hists: list[tuple[str, np.ndarray, str, str]] = []
    max_y = 0.0
    for idx, (label, arr) in enumerate(resolved):
        counts, _ = np.histogram(arr, bins=edges)
        tot = float(counts.sum())
        vals = (counts / tot) if (normalize and tot > 0.0) else counts.astype(np.float64)
        if vals.size > 0:
            max_y = max(max_y, float(np.max(vals)))
        col = _PALETTE[idx % len(_PALETTE)]
        sty = _LINE_STYLES[idx % len(_LINE_STYLES)]
        _add_step_overlay(
            main,
            vals,
            edges,
            label=label,
            color=col,
            style=sty,
            fill_alpha=0.14,
            line_width=2.2,
            zorder=4.0 + 0.2 * idx,
        )
        hists.append((label, vals, col, sty))

    if max_y > 0.0:
        main.set_y_axis(range=(0.0, max_y * 1.38))
    else:
        main.set_y_axis(range=(0.0, 1.0))
        main.add_annotation(
            "No finite events in range",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )

    if reference_lines:
        x_span = max(eff_x_range[1] - eff_x_range[0], 1e-12)
        for r_idx, (ref_lbl, x_val) in enumerate(reference_lines.items()):
            xv = float(x_val)
            if not math.isfinite(xv):
                continue
            main.add_vline(
                xv,
                color="#222222",
                style="dashed",
                width=1.6,
                zorder=9.0,
            )
            fx = (xv - eff_x_range[0]) / x_span
            if 0.0 <= fx <= 1.0:
                place_left = fx > 0.62
                tx = max(0.04, fx - 0.02) if place_left else min(0.96, fx + 0.02)
                ty = max(0.25, 0.56 - 0.09 * r_idx)
                main.add_annotation(
                    str(ref_lbl),
                    tx,
                    ty,
                    coords="axes",
                    align="right" if place_left else "left",
                    color="#222222",
                    size=0.030,
                    bg="#FFFFFF",
                    bg_alpha=0.88,
                    border="#CCCCCC",
                    rx=3.0,
                    zorder=15.0,
                )

    main.legend(
        pos="top-right",
        ncol=1,
        frame=True,
        bg="#FFFFFF",
        alpha=0.88,
        size=0.029,
    )

    if show_ratio:
        base_vals = hists[0][1]
        pad = fig.panel(
            id="ratio",
            x_title=x_title,
            y_title="Rule / Baseline",
            x_range=eff_x_range,
            y_range=(float(ratio_range[0]), float(ratio_range[1])),
            edges=edges.tolist(),
            grid_y=True,
            grid_style="dotted",
            header=False,
            height=1.0,
        )
        pad.legend(pos="none")
        pad.add_hline(1.0, color="#444444", style="dashed", width=1.3, zorder=1.0)
        if reference_lines:
            for x_val in reference_lines.values():
                xv = float(x_val)
                if math.isfinite(xv):
                    pad.add_vline(xv, color="#222222", style="dashed", width=1.1, zorder=1.5)

        for idx in range(1, len(hists)):
            _, vals, col, sty = hists[idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                rat = np.where(base_vals > 0.0, vals / base_vals, np.nan)
            xs, ys = _step_curve_points(edges, rat)
            if xs:
                pad.add_curve(
                    xs,
                    ys,
                    color=col,
                    style=sty,
                    width=2.0,
                    round=False,
                    zorder=4.0 + 0.2 * idx,
                )

    return _maybe_save(fig, out, dpi)


def correlation_matrix(
    result: Any,
    *,
    traces: Sequence[Any] | None = None,
    observables: Mapping[str, Any] | Sequence[tuple[str, str]] | None = None,
    method: str = "pearson",
    palette: str = "coolwarm",
    dividers: Sequence[int] | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Compute and render an RJR observable correlation matrix via ``hep_fig.table2d``.

    Default blocks span Mass/ISR (``p_T^{ISR}``, ``R_{ISR}``, ``M_perp``,
    ``gamma_perp``), Angular (``cos theta_{CM}``, ``cos theta_S``,
    ``Delta phi_{CM,I}``), and — when *traces* is provided — Jigsaw (``M_I``,
    ``log10 margin``) with thick block dividers.  Supports both ``"pearson"``
    and ``"spearman"`` rank correlations using pure NumPy.
    """
    hf = _import_hep_fig()
    meth = method.strip().lower()
    if meth not in ("pearson", "spearman"):
        raise ValueError(f"method must be 'pearson' or 'spearman' (got {method!r})")

    labels: list[str] = []
    columns: list[np.ndarray] = []
    auto_dividers: list[int] = []

    if observables is not None:
        if isinstance(observables, Mapping):
            for lbl, raw in observables.items():
                labels.append(str(lbl))
                columns.append(_to_1d_float(raw))
            if columns:
                n_len = len(columns[0])
                for lbl, col in zip(labels, columns):
                    if len(col) != n_len:
                        raise ValueError(
                            f"Observable {lbl!r} length ({len(col)}) != first observable length ({n_len})"
                        )
                if result is not None and _has_field(result, "valid"):
                    raw_valid = (
                        _to_1d_bool(result["valid"])
                        if isinstance(result, Mapping)
                        else _to_1d_bool(result.valid)
                    )
                    if len(raw_valid) == n_len:
                        columns = [c[raw_valid] for c in columns]
        else:
            for field_name, lbl in observables:
                raw = _extract_raw_field(result, field_name)
                vmask = _extract_valid_mask(result, len(raw))
                labels.append(str(lbl))
                columns.append(raw[vmask])
    else:
        mass_block = [
            ("pt_isr", "p_{T}^{ISR}"),
            ("r_isr", "R_{ISR}"),
            ("m_perp", "M_{#perp}"),
            ("gamma_t", "#gamma_{#perp}"),
        ]
        angular_candidates = [
            ("cos_cm", "cos#theta_{CM}"),
            ("cos_s", "cos#theta_{S}"),
            ("dphi_cm_i", "#Delta#phi_{CM,I}"),
        ]
        angular_block = [(f, l) for f, l in angular_candidates if _has_field(result, f)]
        if not angular_block and _has_field(result, "dphi_met_v"):
            angular_block = [("dphi_met_v", "#Delta#phi_{MET,V}")]

        first_raw = _extract_raw_field(result, mass_block[0][0])
        n_total = len(first_raw)
        vmask = _extract_valid_mask(result, n_total)

        for field_name, lbl in mass_block:
            arr = _extract_raw_field(result, field_name)
            labels.append(lbl)
            columns.append(arr[vmask])

        if angular_block:
            auto_dividers.append(len(labels))
            for field_name, lbl in angular_block:
                arr = _extract_raw_field(result, field_name)
                labels.append(lbl)
                columns.append(arr[vmask])

        if traces is not None:
            n_valid = int(vmask.sum())
            if len(traces) == n_total:
                aligned_traces = [t for t, ok in zip(traces, vmask) if bool(ok)]
            elif len(traces) == n_valid:
                aligned_traces = list(traces)
            else:
                raise ValueError(
                    f"traces length ({len(traces)}) must match either total events ({n_total}) "
                    f"or valid events ({n_valid})"
                )
            m_i_vals = np.asarray([_trace_m_i(t) for t in aligned_traces], dtype=np.float64)
            margin_vals = np.asarray(
                [
                    math.log10(max(r, 1e-6)) if (r := _trace_margin_rel(t)) is not None else math.nan
                    for t in aligned_traces
                ],
                dtype=np.float64,
            )
            auto_dividers.append(len(labels))
            labels.extend(["M_{I}", "log_{10} margin"])
            columns.extend([m_i_vals, margin_vals])

    n_obs = len(labels)
    if n_obs == 0:
        raise ValueError("correlation_matrix requires at least one observable")

    matrix: list[list[float | None]] = []
    for i in range(n_obs):
        row: list[float | None] = []
        for j in range(n_obs):
            if i == j:
                has_data = bool(np.any(np.isfinite(columns[i])))
                row.append(1.0 if has_data else None)
            else:
                row.append(_pairwise_corr(columns[i], columns[j], meth))
        matrix.append(row)

    eff_dividers = (
        [int(d) for d in dividers if 0 < int(d) < n_obs]
        if dividers is not None
        else [d for d in auto_dividers if 0 < d < n_obs]
    )

    spec: dict[str, Any] = {
        "experiment": experiment,
        "x_labels": labels,
        "y_labels": labels,
        "values": matrix,
        "palette": palette,
        "z_range": [-1.0, 1.0],
        "z_levels": [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "z_title": "Pearson r" if meth == "pearson" else "Spearman #rho",
        "annotate": True,
        "fmt": ".2f",
        "x_label_angle": -45.0,
    }
    if eff_dividers:
        spec["dividers_x"] = eff_dividers
        spec["dividers_y"] = eff_dividers
    if status is not None:
        spec["status"] = status
    elif experiment == "none":
        spec["status"] = ""
    if lumi is not None:
        spec["lumi_label"] = lumi
    if title is not None:
        spec["title"] = title

    return hf.table2d(spec, out=out, dpi=float(dpi))


def boost_ladder(
    traces: Sequence[Any],
    *,
    frames: Sequence[str] = ("CM", "S", "X2a", "X2b"),
    quantity: str = "gamma",
    bins: int = 36,
    x_range: tuple[float, float] | None = None,
    log_x: bool | None = None,
    log_y: bool | None = None,
    warn_gamma: float | None = 20.0,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Plot per-edge Lorentz boost ``gamma`` (or ``|beta|``) distributions across tree edges.

    Accepts a sequence of :class:`hep_rjr.EventTrace` or :class:`hep_rjr.SolvedTree`
    objects and queries ``edge_boost(frame)`` for each requested tree frame.
    """
    hf = _import_hep_fig()
    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        width=820.0,
        height=580.0,
    )
    panel = fig.panel(id="boost_ladder", title=title)
    _populate_boost_ladder(
        panel,
        traces,
        frames=frames,
        quantity=quantity,
        bins=bins,
        x_range=x_range,
        log_x=log_x,
        log_y=log_y,
        warn_gamma=warn_gamma,
        compact=False,
    )
    return _maybe_save(fig, out, dpi)


def candidate_sensitivity(
    traces: Sequence[Any],
    *,
    rank: int = 1,
    bins: int = 32,
    risr_range: tuple[float, float] = (-0.4, 0.4),
    mperp_rel_range: tuple[float, float] = (-1.0, 1.0),
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Measure sensitivity of ``R_ISR`` and ``M_perp`` to flipping from winner to *rank*.

    Calls ``trace.select_candidate(rank)`` across all traced events having more than
    *rank* recorded outer ISR/S candidates, displaying a 2-panel side-by-side summary
    of ``Delta R_ISR`` and relative ``Delta M_perp / M_perp^(win)``.
    """
    hf = _import_hep_fig()
    if int(rank) < 1:
        raise ValueError(f"rank must be >= 1 (got {rank})")

    d_risr_list: list[float] = []
    rel_mperp_list: list[float] = []
    for trace in traces:
        if getattr(trace, "n_outer_candidates", 0) <= rank:
            continue
        if len(trace.candidates()) <= rank:
            continue
        win = trace.observables()
        alt = trace.select_candidate(rank).observables()
        if math.isfinite(win.r_isr) and math.isfinite(alt.r_isr):
            d_risr_list.append(float(alt.r_isr - win.r_isr))
        if (
            math.isfinite(win.m_perp)
            and win.m_perp > 0.0
            and math.isfinite(alt.m_perp)
        ):
            rel_mperp_list.append(float((alt.m_perp - win.m_perp) / win.m_perp))

    d_risr = np.asarray(d_risr_list, dtype=np.float64)
    rel_mperp = np.asarray(rel_mperp_list, dtype=np.float64)

    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        suptitle=title,
        width=1180.0,
        height=490.0,
        grid_header=True,
    )
    p_risr, p_mperp = fig.grid(1, 2, col_gap=26.0)
    n_bins = max(1, int(bins))

    # Left panel: Delta R_ISR
    r_edges = np.linspace(float(risr_range[0]), float(risr_range[1]), n_bins + 1)
    p_risr.set_title(f"R_{{ISR}} shift (rank {rank} vs winner)")
    p_risr.set_x_axis(
        title=f"#Delta R_{{ISR}} = R_{{ISR}}^{{({rank})}} #minus R_{{ISR}}^{{(win)}}",
        range=(float(risr_range[0]), float(risr_range[1])),
    )
    p_risr.set_y_axis(title="Fraction of events / bin")
    p_risr.set_grid(x=True, y=True, style="dotted")
    p_risr.add_vline(0.0, color="#BD1F01", style="dashed", width=1.6, zorder=7.0)
    p_risr.legend(pos="none")

    if len(d_risr) > 0:
        counts, _ = np.histogram(d_risr, bins=r_edges)
        tot = float(counts.sum())
        frac = counts / tot if tot > 0.0 else counts.astype(np.float64)
        _add_step_overlay(
            p_risr,
            frac,
            r_edges,
            label="",
            color=_PALETTE[0],
            style="solid",
            fill_alpha=0.22,
            line_width=2.1,
            zorder=4.0,
        )
        max_y = float(np.max(frac)) if frac.size > 0 else 0.0
        p_risr.set_y_axis(range=(0.0, max(max_y * 1.38, 0.1)))
        q25, q50, q75 = np.percentile(d_risr, [25.0, 50.0, 75.0])
        p_risr.add_annotation(
            f"n = {len(d_risr)}\nmed = {q50:+.3f}\nIQR = {q75 - q25:.3f}",
            0.96,
            0.94,
            coords="axes",
            align="top-right",
            color="#222222",
            size=0.030,
            bg="#FFFFFF",
            bg_alpha=0.88,
            border="#CCCCCC",
            rx=4.0,
            zorder=15.0,
        )
    else:
        p_risr.set_y_axis(range=(0.0, 1.0))
        p_risr.add_annotation(
            f"No events with > {rank} candidates",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )

    # Right panel: Relative Delta M_perp / M_perp^(win)
    m_edges = np.linspace(float(mperp_rel_range[0]), float(mperp_rel_range[1]), n_bins + 1)
    p_mperp.set_title(f"Relative M_{{#perp}} shift (rank {rank} vs winner)")
    p_mperp.set_x_axis(
        title="#Delta M_{#perp} / M_{#perp}^{(win)}",
        range=(float(mperp_rel_range[0]), float(mperp_rel_range[1])),
    )
    p_mperp.set_y_axis(title="Fraction of events / bin")
    p_mperp.set_grid(x=True, y=True, style="dotted")
    p_mperp.add_vline(0.0, color="#BD1F01", style="dashed", width=1.6, zorder=7.0)
    p_mperp.legend(pos="none")

    if len(rel_mperp) > 0:
        counts, _ = np.histogram(rel_mperp, bins=m_edges)
        tot = float(counts.sum())
        frac = counts / tot if tot > 0.0 else counts.astype(np.float64)
        _add_step_overlay(
            p_mperp,
            frac,
            m_edges,
            label="",
            color=_PALETTE[2],
            style="solid",
            fill_alpha=0.22,
            line_width=2.1,
            zorder=4.0,
        )
        max_y = float(np.max(frac)) if frac.size > 0 else 0.0
        p_mperp.set_y_axis(range=(0.0, max(max_y * 1.38, 0.1)))
        q25, q50, q75 = np.percentile(rel_mperp, [25.0, 50.0, 75.0])
        p_mperp.add_annotation(
            f"n = {len(rel_mperp)}\nmed = {q50:+.3f}\nIQR = {q75 - q25:.3f}",
            0.96,
            0.94,
            coords="axes",
            align="top-right",
            color="#222222",
            size=0.030,
            bg="#FFFFFF",
            bg_alpha=0.88,
            border="#CCCCCC",
            rx=4.0,
            zorder=15.0,
        )
    else:
        p_mperp.set_y_axis(range=(0.0, 1.0))
        p_mperp.add_annotation(
            f"No events with > {rank} candidates",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )

    return _maybe_save(fig, out, dpi)


def overview(
    result: Any,
    *,
    traces: Sequence[Any] | None = None,
    reference_ratio: float | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Render a 2x2 RJR diagnostic overview dashboard in one call.

    Panels:
      - ``(0, 0)``: ``R_ISR`` vs ``pT^ISR`` plateau heatmap + IQR band + median profile.
      - ``(0, 1)``: Combinatoric decision margin (when *traces* is supplied) OR
        ``M_perp`` distribution stratified by ``gamma_perp`` (when *traces* is ``None``).
      - ``(1, 0)``: Angular distributions (``cos theta_{CM}``, ``cos theta_S``,
        ``Delta phi_{CM,I} / pi``) checking uniformity/decorrelation.
      - ``(1, 1)``: Per-edge boost ``gamma`` ladder (when *traces* is supplied) OR
        hemisphere mass asymmetry ``(M_{X2a} - M_{X2b}) / (M_{X2a} + M_{X2b})``
        (when *traces* is ``None``).
    """
    hf = _import_hep_fig()
    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        suptitle=title,
        width=1260.0,
        height=940.0,
        grid_header=True,
    )
    p00, p01, p10, p11 = fig.grid(2, 2, col_gap=26.0, row_gap=38.0)

    # Panel (0, 0): ISR recoil plateau
    pt_isr, r_isr = _extract_valid_pair(result, "pt_isr", "r_isr")
    p00.set_title("ISR Recoil Plateau")
    _populate_isr_plateau(
        p00,
        pt_isr,
        r_isr,
        bins=(28, 28),
        reference_ratio=reference_ratio,
        compact=True,
    )

    # Panel (0, 1): Combinatoric margin (with traces) OR M_perp & gamma_perp (without traces)
    if traces is not None:
        p01.set_title("Combinatoric Decision Margin")
        _populate_combinatoric_margin(p01, traces, bins=26, compact=True)
    else:
        p01.set_title("Transverse Mass & Boost Scale")
        m_perp, gamma_t = _extract_valid_pair(result, "m_perp", "gamma_t")
        m_range = _auto_range(
            m_perp,
            lo_pct=1.0,
            hi_pct=98.0,
            pad_frac=0.05,
            clamp_min=0.0,
            fallback=(0.0, 500.0),
        )
        m_edges = np.linspace(m_range[0], m_range[1], 29)
        p01.set_x_axis(title="M_{#perp} [GeV]", range=m_range)
        p01.set_y_axis(title="Fraction of events / bin")
        p01.set_grid(x=True, y=True, style="dotted")

        if len(m_perp) > 0:
            g_med = float(np.median(gamma_t))
            slices = [
                (f"All (med #gamma_{{#perp}} = {g_med:.2f})", m_perp, _PALETTE[0], "solid"),
                ("#gamma_{#perp} < 0.75", m_perp[gamma_t < 0.75], _PALETTE[1], "dashed"),
                ("#gamma_{#perp} #geq 0.75", m_perp[gamma_t >= 0.75], _PALETTE[2], "dashdot"),
            ]
            max_y = 0.0
            for idx, (lbl, arr, col, sty) in enumerate(slices):
                if len(arr) == 0:
                    continue
                counts, _ = np.histogram(arr, bins=m_edges)
                tot = float(counts.sum())
                frac = counts / tot if tot > 0.0 else counts.astype(np.float64)
                if frac.size > 0:
                    max_y = max(max_y, float(np.max(frac)))
                _add_step_overlay(
                    p01,
                    frac,
                    m_edges,
                    label=lbl,
                    color=col,
                    style=sty,
                    fill_alpha=0.14 if idx == 0 else 0.10,
                    line_width=2.1,
                    zorder=4.0 + 0.2 * idx,
                )
            p01.set_y_axis(range=(0.0, max(max_y * 1.75, 0.1)))
        else:
            p01.set_y_axis(range=(0.0, 1.0))
            p01.add_annotation(
                "No valid events",
                0.5,
                0.5,
                coords="axes",
                align="center",
                color="#555555",
                bg="#FFFFFF",
                bg_alpha=0.85,
            )
        p01.legend(pos="top-right", ncol=1, frame=True, bg="#FFFFFF", alpha=0.88, size=0.026)

    # Panel (1, 0): Angular distributions
    p10.set_title("Angular Decorrelation")
    has_cos = _has_field(result, "cos_cm") and _has_field(result, "cos_s")
    ang_range = (-1.0, 1.0) if has_cos else (0.0, 1.0)
    ang_edges = np.linspace(ang_range[0], ang_range[1], 25)
    p10.set_x_axis(title="cos#theta  or  #Delta#phi / #pi", range=ang_range, label_size=0.028)
    p10.set_y_axis(title="Probability density")
    p10.set_grid(x=True, y=True, style="dotted")

    ang_series: list[tuple[str, np.ndarray]] = []
    if has_cos:
        ang_series.append(("cos#theta_{CM}", _extract_valid_1d(result, "cos_cm")))
        ang_series.append(("cos#theta_{S}", _extract_valid_1d(result, "cos_s")))
    if _has_field(result, "dphi_cm_i"):
        dphi = _extract_valid_1d(result, "dphi_cm_i") / math.pi
        dphi_lbl = "#Delta#phi_{CM,I} / #pi (0.5#times)" if has_cos else "#Delta#phi_{CM,I} / #pi"
        ang_series.append((dphi_lbl, dphi))
    elif _has_field(result, "dphi_met_v"):
        dphi = _extract_valid_1d(result, "dphi_met_v") / math.pi
        dphi_lbl = "#Delta#phi_{MET,V} / #pi (0.5#times)" if has_cos else "#Delta#phi_{MET,V} / #pi"
        ang_series.append((dphi_lbl, dphi))

    max_ang_y = 0.0
    any_ang = False
    for idx, (lbl, arr) in enumerate(ang_series):
        if len(arr) == 0:
            continue
        any_ang = True
        if lbl.startswith("#Delta#phi") and has_cos:
            # Plot Delta phi / pi on its native [0, 1] support inside [-1, 1]
            sub_edges = np.linspace(0.0, 1.0, 13)
            dens, _ = np.histogram(arr, bins=sub_edges, density=True)
            # Scale by 0.5 so uniform on [0, 1] aligns visually with uniform on [-1, 1] (0.5)
            dens = 0.5 * dens
            edges_use = sub_edges
        else:
            dens, _ = np.histogram(arr, bins=ang_edges, density=True)
            edges_use = ang_edges
        if dens.size > 0:
            max_ang_y = max(max_ang_y, float(np.max(dens)))
        _add_step_overlay(
            p10,
            dens,
            edges_use,
            label=lbl,
            color=_PALETTE[idx % len(_PALETTE)],
            style=_LINE_STYLES[idx % len(_LINE_STYLES)],
            fill_alpha=0.14,
            line_width=2.1,
            zorder=4.0 + 0.2 * idx,
        )

    if any_ang:
        ref_uniform = 0.5 if has_cos else 1.0
        p10.add_hline(ref_uniform, color="#666666", style="dashed", width=1.2, zorder=2.0)
        p10.set_y_axis(range=(0.0, max(max_ang_y * 1.55, ref_uniform * 1.8)))
    else:
        p10.set_y_axis(range=(0.0, 1.0))
        p10.add_annotation(
            "No valid angular samples",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )
    p10.legend(pos="top-left", ncol=1, frame=True, bg="#FFFFFF", alpha=0.88, size=0.025)

    # Panel (1, 1): Boost gamma ladder (with traces) OR hemisphere mass asymmetry (without traces)
    if traces is not None:
        p11.set_title("Frame Boost Ladder")
        _populate_boost_ladder(p11, traces, bins=28, compact=True)
    else:
        if _has_field(result, "m_x2a") and _has_field(result, "m_x2b"):
            ma, mb = _extract_valid_pair(result, "m_x2a", "m_x2b")
            asym_x_title = "(M_{X2a} #minus M_{X2b}) / (M_{X2a} + M_{X2b})"
        elif _has_field(result, "m_pa") and _has_field(result, "m_pb"):
            ma, mb = _extract_valid_pair(result, "m_pa", "m_pb")
            asym_x_title = "(M_{Pa} #minus M_{Pb}) / (M_{Pa} + M_{Pb})"
        else:
            ma = np.empty(0, dtype=np.float64)
            mb = np.empty(0, dtype=np.float64)
            asym_x_title = "Hemisphere mass asymmetry"

        denom = ma + mb
        pos = denom > 0.0
        asym = (ma[pos] - mb[pos]) / denom[pos] if np.any(pos) else np.empty(0, dtype=np.float64)

        p11.set_title("Hemisphere Mass Asymmetry")
        a_edges = np.linspace(-1.0, 1.0, 29)
        p11.set_x_axis(title=asym_x_title, range=(-1.0, 1.0), label_size=0.028)
        p11.set_y_axis(title="Fraction of events / bin")
        p11.set_grid(x=True, y=True, style="dotted")
        p11.add_vline(0.0, color="#BD1F01", style="dashed", width=1.5, zorder=7.0)
        p11.legend(pos="none")

        if len(asym) > 0:
            counts, _ = np.histogram(asym, bins=a_edges)
            tot = float(counts.sum())
            frac = counts / tot if tot > 0.0 else counts.astype(np.float64)
            _add_step_overlay(
                p11,
                frac,
                a_edges,
                label="",
                color=_PALETTE[3],
                style="solid",
                fill_alpha=0.22,
                line_width=2.1,
                zorder=4.0,
            )
            max_y = float(np.max(frac)) if frac.size > 0 else 0.0
            p11.set_y_axis(range=(0.0, max(max_y * 1.38, 0.1)))
            q25, q50, q75 = np.percentile(asym, [25.0, 50.0, 75.0])
            p11.add_annotation(
                f"med = {q50:+.3f}\nIQR = {q75 - q25:.3f}",
                0.96,
                0.94,
                coords="axes",
                align="top-right",
                color="#222222",
                size=0.028,
                bg="#FFFFFF",
                bg_alpha=0.88,
                border="#CCCCCC",
                rx=4.0,
                zorder=15.0,
            )
        else:
            p11.set_y_axis(range=(0.0, 1.0))
            p11.add_annotation(
                "No valid hemisphere masses",
                0.5,
                0.5,
                coords="axes",
                align="center",
                color="#555555",
                bg="#FFFFFF",
                bg_alpha=0.85,
            )

    return _maybe_save(fig, out, dpi)
