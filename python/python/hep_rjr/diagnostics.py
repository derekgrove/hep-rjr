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
import re
import sys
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
    "tree_diagram",
    "resolution_profile",
    "combinatoric_efficiency",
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


def _parse_version_tuple(ver: str) -> tuple[int, int] | None:
    m = re.match(r"^\s*(\d+)(?:\.(\d+))?", str(ver))
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2) or 0))


def _import_hep_fig() -> Any:
    """Lazily import ``hep_fig`` (>= 1.0) only when a diagnostic plot is built."""
    try:
        import hep_fig  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            'hep_rjr.diagnostics requires hep-fig>=1.0: pip install "hep-rjr[plots]"'
        ) from exc

    ver_str = getattr(hep_fig, "__version__", None)
    if ver_str is None:
        try:
            from importlib import metadata as _il_metadata

            ver_str = _il_metadata.version("hep-fig")
        except Exception:
            ver_str = None

    if ver_str is not None:
        parsed = _parse_version_tuple(str(ver_str))
        if parsed is not None and parsed < (1, 0):
            raise ImportError(
                f'hep_rjr.diagnostics requires hep-fig>=1.0 (found {ver_str!r}): '
                'pip install -U "hep-rjr[plots]"'
            )
    elif not (hasattr(hep_fig, "Figure") and hasattr(hep_fig, "table2d")):
        raise ImportError(
            'hep_rjr.diagnostics requires hep-fig>=1.0 (incompatible hep_fig installation): '
            'pip install -U "hep-rjr[plots]"'
        )
    return hep_fig


_EXPERIMENT_DISPLAY: dict[str, str] = {
    "cms": "CMS",
    "atlas": "ATLAS",
    "lhcb": "LHCb",
    "alice": "ALICE",
    "dune": "DUNE",
}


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
    if grid_header:
        header_left: str | None = None
        exp_key = experiment.strip().lower()
        if exp_key != "none":
            exp_disp = _EXPERIMENT_DISPLAY.get(exp_key, experiment.upper())
            st_txt = eff_status if eff_status is not None else "Preliminary"
            header_left = f"#bf{{{exp_disp}}} #it{{{st_txt}}}" if st_txt else f"#bf{{{exp_disp}}}"
        if header_left is not None or lumi is not None:
            return hf.Figure(
                experiment=experiment,
                status=eff_status,
                header_left=header_left,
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


def _validate_range(
    name: str,
    bounds: tuple[float, float],
    *,
    strictly_positive: bool = False,
) -> tuple[float, float]:
    """Validate an explicit ``(lo, hi)`` axis range."""
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a 2-tuple (lo, hi)")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{name} bounds must be finite (got {bounds!r})")
    if hi <= lo:
        raise ValueError(f"{name} must satisfy lo < hi (got {bounds!r})")
    if strictly_positive and lo <= 0.0:
        raise ValueError(f"{name} must satisfy lo > 0 for log scale (got {bounds!r})")
    return (lo, hi)


def _strip_dangling_tlatex(prefix: str, *, full_source: str | None = None, cut_pos: int | None = None) -> str:
    """Strip dangling TLatex modifiers (partial ``#cmd``, bare ``#``, trailing ``_``/``^``)."""
    out = prefix.rstrip()
    while out:
        # Remove trailing bare '#' or a '#command' cut mid-word.
        m_cmd = re.search(r"#[A-Za-z]*$", out)
        if m_cmd is not None:
            cmd_txt = m_cmd.group(0)
            cut_mid_cmd = (
                full_source is not None
                and cut_pos is not None
                and cut_pos < len(full_source)
                and full_source[cut_pos].isalpha()
            )
            if cmd_txt == "#" or cut_mid_cmd:
                out = out[: m_cmd.start()].rstrip()
                full_source = None
                continue
        if out.endswith(("_", "^")):
            out = out[:-1].rstrip()
            full_source = None
            continue
        break
    return out


def _unmatched_open_brace_positions(text: str) -> list[int]:
    """Return stack of indices of unclosed ``{`` braces in *text*."""
    stack: list[int] = []
    for i, ch in enumerate(text):
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            stack.pop()
    return stack


def _truncate_label(text: str, max_chars: int = 44) -> str:
    """Truncate excessively long user labels gracefully without breaking TLatex tokens or braces."""
    s = str(text)
    if len(s) <= max_chars:
        return s

    target = max(4, max_chars - 3)
    cut = s[:target]
    cut = _strip_dangling_tlatex(cut, full_source=s, cut_pos=target)

    # Resolve any unclosed '{...}' groups so output braces are always balanced.
    while True:
        open_stack = _unmatched_open_brace_positions(cut)
        if not open_stack:
            return cut + "..."

        # Check whether the outermost unclosed '{' starts a wrapper around the entire label
        # (e.g. "#bf{VeryLongName}" or "{VeryLongName}"), vs a trailing/mid-string group.
        first_open = open_stack[0]
        outer_prefix = re.sub(r"(?:#[A-Za-z]+|[_^])+$", "", cut[:first_open]).rstrip()
        if outer_prefix:
            # Cut cleanly before the earliest unclosed '{' and strip its attached #cmd / _ / ^.
            cleaned = _strip_dangling_tlatex(outer_prefix)
            if cleaned:
                cut = cleaned
                continue

        # Outermost open brace(s) wrap from the start of the string.
        # Drop any inner unclosed group first if doing so leaves content inside the wrapper.
        if len(open_stack) > 1:
            inner_open = open_stack[-1]
            inner_prefix = re.sub(r"(?:#[A-Za-z]+|[_^])+$", "", cut[:inner_open]).rstrip()
            if len(inner_prefix) > open_stack[-2] + 1:
                cut = inner_prefix
                continue

        # Close all remaining full-string wrapper braces after the ellipsis.
        n_close = len(open_stack)
        # Keep the wrapper opening intact while trimming inner text to fit closing braces.
        inner_start = open_stack[-1] + 1
        max_cut_len = max(inner_start, target - n_close)
        if len(cut) > max_cut_len:
            cut = cut[:max_cut_len]
            cut = _strip_dangling_tlatex(cut, full_source=s, cut_pos=max_cut_len)
            # Re-verify open_stack after trimming.
            open_stack = _unmatched_open_brace_positions(cut)
            n_close = len(open_stack)
        return cut + "..." + ("}" * n_close)


def _truncate_edge_label(edge_lbl: str, max_chars: int) -> str:
    """Truncate ``parent #rightarrow child`` preserving the arrow and both sides cleanly."""
    sep = " #rightarrow "
    if sep not in edge_lbl:
        return _truncate_label(edge_lbl, max_chars=max_chars)
    parent, child = edge_lbl.split(sep, 1)
    # Visible character budget (arrow renders as 1 glyph, so allow space for both halves).
    budget = max(10, max_chars)
    if len(parent) + len(child) + 3 <= budget:
        return edge_lbl
    child_budget = max(6, (budget - 3) * 3 // 5)
    parent_budget = max(5, (budget - 3) - child_budget)
    return f"{_truncate_label(parent, max_chars=parent_budget)}{sep}{_truncate_label(child, max_chars=child_budget)}"


def _should_use_sidebar_legend(
    labels: Sequence[str],
    *,
    compact: bool = False,
    max_in_frame: int = 5,
    max_label_chars: int = 38,
) -> bool:
    """Decide whether a standalone figure's legend should move to a right sidebar."""
    if compact:
        return False
    n = len(labels)
    if n > max_in_frame:
        return True
    if n >= 4 and any(len(s) > max_label_chars for s in labels):
        return True
    return False


def _dynamic_headroom(
    n_legend_rows: int,
    *,
    compact: bool = False,
    has_left_badge: bool = False,
) -> float:
    """Compute a vertical headroom multiplier that keeps histogram peaks below the legend."""
    rows = max(1, int(n_legend_rows))
    if compact:
        base = 1.48 if has_left_badge else 1.34
        return min(2.65, base + 0.15 * rows)
    base = 1.24 if has_left_badge else 1.18
    return min(2.35, base + 0.12 * rows)


def _validate_bin_count(bins: Any, *, name: str = "bins") -> int:
    """Validate a positive integer bin count, rejecting booleans, floats, and non-positives."""
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)):
        raise ValueError(
            f"{name} must be a positive int or 1D sequence of bin edges (got {bins!r})"
        )
    n_bins = int(bins)
    if n_bins < 1:
        raise ValueError(f"{name} must be >= 1 (got {bins!r})")
    return n_bins


def _is_edge_sequence(obj: Any) -> bool:
    """Return True if *obj* is a non-string 1D sequence / ndarray of bin edges."""
    if isinstance(obj, (str, bytes, Mapping)):
        return False
    if isinstance(obj, np.ndarray):
        return obj.ndim == 1
    return isinstance(obj, Sequence)


def _validate_edges(edges_like: Any, *, name: str = "bins", strictly_positive: bool = False) -> np.ndarray:
    edges = np.asarray(edges_like, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError(f"{name} edge sequence must be 1D with at least 2 bin edges")
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
        raise ValueError(f"{name} edge sequence must be finite and strictly increasing")
    if strictly_positive and float(edges[0]) <= 0.0:
        raise ValueError(f"{name} edges must be strictly positive for log scale (got min={edges[0]})")
    return edges


def _validate_1d_bin_spec(spec: Any, *, name: str = "bins", strictly_positive: bool = False) -> int | np.ndarray:
    """Validate a single-axis bin spec: either a positive int count or 1D explicit bin edges."""
    if _is_edge_sequence(spec):
        return _validate_edges(spec, name=name, strictly_positive=strictly_positive)
    return _validate_bin_count(spec, name=name)


def _resolve_1d_edges(
    bins: int | Sequence[float],
    axis_range: tuple[float, float] | None,
    *,
    default_range: tuple[float, float],
    log: bool = False,
    bins_name: str = "bins",
    range_name: str = "x_range",
) -> tuple[np.ndarray, tuple[float, float]]:
    """Resolve an integer count or explicit edge sequence into ``(edges, (lo, hi))``."""
    if _is_edge_sequence(bins):
        edges = _validate_edges(bins, name=bins_name, strictly_positive=log)
        eff_range = (
            _validate_range(range_name, axis_range, strictly_positive=log)
            if axis_range is not None
            else (float(edges[0]), float(edges[-1]))
        )
        return edges, eff_range

    n_bins = _validate_bin_count(bins, name=bins_name)
    eff_range = (
        _validate_range(range_name, axis_range, strictly_positive=log)
        if axis_range is not None
        else default_range
    )
    lo, hi = eff_range
    if log:
        if lo <= 0.0 or hi <= lo:
            raise ValueError(f"{range_name} must satisfy 0 < lo < hi for log scale (got {eff_range!r})")
        edges = np.geomspace(lo, hi, n_bins + 1)
    else:
        edges = np.linspace(lo, hi, n_bins + 1)
    return edges, eff_range


def _resolve_pair_bins_spec(
    bins: int | Sequence[float] | tuple[Any, Any],
    *,
    names: tuple[str, str] = ("bins[0]", "bins[1]"),
) -> tuple[int | np.ndarray, int | np.ndarray]:
    """Unified 2-axis / pair bin-spec parser.

    Rules (applied uniformly across 2D and paired-panel builders):
      - A positive ``int`` ``n`` applies ``n`` bins to both axes/panels.
      - A ``tuple`` of length 2 ``(bx, by)`` specifies independent per-axis/panel
        bin specs (each an ``int`` count or a 1D edge sequence).
      - A ``list`` or 1D ``np.ndarray`` (or any non-2-tuple edge sequence) of
        length >= 2 specifies explicit shared bin edges applied to both axes/panels.
    """
    if isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
        n = _validate_bin_count(bins, name="bins")
        return n, n
    if isinstance(bins, tuple) and len(bins) == 2:
        rx = _validate_1d_bin_spec(bins[0], name=names[0])
        ry = _validate_1d_bin_spec(bins[1], name=names[1])
        return rx, ry
    if _is_edge_sequence(bins):
        edges = _validate_edges(bins, name="bins")
        return edges, edges
    raise ValueError(
        "bins must be a positive int, a 2-tuple (bx, by) of per-axis counts/edges, "
        f"or a list/ndarray of >= 2 explicit bin edges (got {bins!r})"
    )


def _fraction_hist(
    values: Any,
    edges: np.ndarray,
    *,
    clip: bool = True,
) -> tuple[np.ndarray, int, int]:
    """Histogram as a fraction of all finite values. Returns ``(frac, n_under, n_over)``.

    Denominator is always the total number of finite values in *values* (never the
    in-window subset).  When *clip* is True (default), underflow and overflow values
    are folded into the first and last bins while still being counted in
    ``(n_under, n_over)``.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    n_under = int(np.count_nonzero(v < edges[0]))
    n_over = int(np.count_nonzero(v > edges[-1]))
    if len(v) == 0:
        return np.zeros(len(edges) - 1, dtype=np.float64), 0, 0
    hist_input = np.clip(v, edges[0], edges[-1]) if clip else v
    counts, _ = np.histogram(hist_input, bins=edges)
    return counts.astype(np.float64) / float(len(v)), n_under, n_over


def _format_under_over_note(
    n_under: int,
    n_over: int,
    *,
    compact: bool = False,
) -> str | None:
    """Format non-zero underflow/overflow counts for panel annotations."""
    if n_under <= 0 and n_over <= 0:
        return None
    if n_under > 0 and n_over > 0:
        return (
            f"Under/over: {n_under}/{n_over}"
            if compact
            else f"Underflow: {n_under}, Overflow: {n_over}"
        )
    if n_under > 0:
        return f"Under: {n_under}" if compact else f"Underflow: {n_under}"
    return f"Over: {n_over}" if compact else f"Overflow: {n_over}"


def _choose_quiet_corner(values: np.ndarray, edges: np.ndarray) -> str:
    """Return ``'top-left'`` or ``'top-right'`` preferring whichever side has lower bin heights."""
    if values.size < 2:
        return "top-right"
    mid = values.size // 2
    left_peak = float(np.max(values[:mid])) if mid > 0 else 0.0
    right_peak = float(np.max(values[mid:])) if mid < values.size else 0.0
    return "top-left" if left_peak < right_peak * 0.92 else "top-right"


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


def _is_awkward_array(obj: Any) -> bool:
    ak_mod = sys.modules.get("awkward")
    if ak_mod is not None:
        ak_arr = getattr(ak_mod, "Array", None)
        if ak_arr is not None and isinstance(obj, ak_arr):
            return True
    return type(obj).__module__.startswith("awkward")


def _is_arrow_array(obj: Any) -> bool:
    pa_mod = sys.modules.get("pyarrow")
    if pa_mod is not None:
        pa_types = tuple(
            t for t in (getattr(pa_mod, "Array", None), getattr(pa_mod, "ChunkedArray", None)) if t is not None
        )
        if pa_types and isinstance(obj, pa_types):
            return True
    return type(obj).__module__.startswith("pyarrow")


def _to_1d_float(arr: Any) -> np.ndarray:
    """Convert a NumPy, Awkward, PyArrow, or Python sequence to 1D float64."""
    if _is_arrow_array(arr):
        raw = arr.to_numpy(zero_copy_only=False)
        return np.asarray(raw, dtype=np.float64).ravel()
    if _is_awkward_array(arr):
        try:
            import awkward as ak  # type: ignore[import-not-found]

            raw = ak.to_numpy(arr, allow_missing=True)
            if np.ma.isMaskedArray(raw):
                raw = np.ma.filled(raw.astype(np.float64), np.nan)
            return np.asarray(raw, dtype=np.float64).ravel()
        except Exception:
            pass
    if np.ma.isMaskedArray(arr):
        return np.ma.filled(arr.astype(np.float64), np.nan).ravel()
    return np.asarray(arr, dtype=np.float64).ravel()


def _to_1d_bool(arr: Any) -> np.ndarray:
    """Convert a NumPy, Awkward, PyArrow, or Python sequence to 1D bool."""
    if _is_arrow_array(arr):
        raw = arr.to_numpy(zero_copy_only=False)
        return np.asarray(raw, dtype=np.bool_).ravel()
    if _is_awkward_array(arr):
        try:
            import awkward as ak  # type: ignore[import-not-found]

            raw = ak.to_numpy(arr, allow_missing=False)
            return np.asarray(raw, dtype=np.bool_).ravel()
        except Exception:
            pass
    return np.asarray(arr, dtype=np.bool_).ravel()


def _normalize_result_source(obj: Any) -> Any:
    """Materialize ``trace.observables()`` once per event for sequences of ``EventTrace`` objects.

    Avoids calling ``trace.observables()`` repeatedly for every field extracted by
    multi-field builders such as :func:`overview` and :func:`correlation_matrix`.
    """
    if (
        isinstance(obj, Sequence)
        and not isinstance(obj, (str, bytes, Mapping))
        and len(obj) > 0
        and not hasattr(obj, "pt_isr")
        and not hasattr(obj, "valid")
    ):
        first = obj[0]
        if hasattr(first, "observables") and callable(first.observables):
            return [
                item.observables() if (hasattr(item, "observables") and callable(item.observables)) else item
                for item in obj
            ]
    return obj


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
    src = _normalize_result_source(result)
    x = _extract_raw_field(src, x_field)
    y = _extract_raw_field(src, y_field)
    if len(x) != len(y):
        raise ValueError(
            f"Field lengths do not match: {x_field!r} ({len(x)}) vs {y_field!r} ({len(y)})"
        )
    if len(x) == 0:
        return x, y
    mask = _extract_valid_mask(src, len(x)) & np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _trace_margin_rel(trace: Any) -> float | None:
    """Return relative outer combinatoric margin ``delta_M_T^2 / M_{T,winner}^2`` or ``None``."""
    # O(1) native path on EventTrace (avoids serializing thousands of candidates to JSON).
    fast_margin = getattr(trace, "runner_up_margin", None)
    if fast_margin is not None:
        val = float(fast_margin)
        return val if math.isfinite(val) else None
    if hasattr(trace, "runner_up_margin"):
        # Explicitly present property returned None -> fewer than 2 candidates.
        return None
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


def _trace_n_recorded_candidates(trace: Any) -> int:
    """Return number of recorded outer candidates in O(1) when available."""
    n_rec = getattr(trace, "n_recorded_candidates", None)
    if n_rec is not None:
        return int(n_rec)
    return len(trace.candidates())


def _trace_n_jets(trace: Any) -> int:
    """Return total jet multiplicity of a traced ``JetsLeps_ISR`` event."""
    obs = trace.observables()
    return int(obs.n_jet_isr) + int(obs.n_jet_s)


def _trace_m_i(trace: Any) -> float:
    """Extract invisible system invariant mass ``M_I`` from an ``EventTrace``."""
    fast_mi = getattr(trace, "m_i", None)
    if fast_mi is not None and not callable(fast_mi):
        val = float(fast_mi)
        return val if math.isfinite(val) else math.nan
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
    """Compute average ranks (1-based) in vectorized pure NumPy, matching ``scipy.stats.rankdata``."""
    n = len(a)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(a, kind="quicksort")
    sorted_a = a[order]
    diff = np.empty(n + 1, dtype=np.bool_)
    diff[0] = True
    diff[1:n] = sorted_a[1:] != sorted_a[:-1]
    diff[n] = True
    run_starts = np.flatnonzero(diff)
    run_avg = 0.5 * (run_starts[:-1] + run_starts[1:] + 1)
    run_lens = np.diff(run_starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(run_avg, run_lens)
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


def _compute_correlation_matrix(
    columns: Sequence[np.ndarray],
    method: str,
) -> list[list[float | None]]:
    """Compute a symmetric ``K x K`` Pearson or Spearman correlation matrix.

    For all-finite columns, ranks each column once in Spearman mode and evaluates
    all pairwise Pearson correlations via a single vectorized matrix multiply.
    Columns containing non-finite entries fall back to pairwise-complete masking
    over the upper triangle only.
    """
    n_obs = len(columns)
    matrix: list[list[float | None]] = [[None] * n_obs for _ in range(n_obs)]
    if n_obs == 0:
        return matrix

    n_rows = len(columns[0])
    all_finite_idx: list[int] = []
    has_any_finite: list[bool] = []
    for idx, col in enumerate(columns):
        fin = np.isfinite(col)
        any_fin = bool(np.any(fin))
        has_any_finite.append(any_fin)
        matrix[idx][idx] = 1.0 if any_fin else None
        if n_rows >= 2 and bool(np.all(fin)):
            all_finite_idx.append(idx)

    # Fast vectorized path for all-finite columns (rank once for Spearman, then Pearson matmul).
    all_finite_set = set(all_finite_idx)
    if len(all_finite_idx) >= 2:
        work = np.vstack(
            [
                _rankdata_avg(columns[idx]) if method == "spearman" else columns[idx]
                for idx in all_finite_idx
            ]
        )
        centered = work - np.mean(work, axis=1, keepdims=True)
        norms = np.sqrt(np.einsum("ij,ij->i", centered, centered))
        gram = centered @ centered.T
        for a_pos, i in enumerate(all_finite_idx):
            ni = float(norms[a_pos])
            for b_pos in range(a_pos + 1, len(all_finite_idx)):
                j = all_finite_idx[b_pos]
                nj = float(norms[b_pos])
                if ni > 0.0 and nj > 0.0:
                    r = float(gram[a_pos, b_pos] / (ni * nj))
                    val = max(-1.0, min(1.0, r)) if math.isfinite(r) else None
                else:
                    val = None
                matrix[i][j] = val
                matrix[j][i] = val

    # Pairwise-complete path for any pair involving a column with non-finite entries.
    for i in range(n_obs):
        for j in range(i + 1, n_obs):
            if i in all_finite_set and j in all_finite_set:
                continue
            val = _pairwise_corr(columns[i], columns[j], method)
            matrix[i][j] = val
            matrix[j][i] = val

    return matrix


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
    risr_range: tuple[float, float] | None = None,
    bins: int | Sequence[float] | tuple[Any, Any] = (36, 36),
    profile_bins: int | Sequence[float] | None = None,
    reference_ratio: float | None = None,
    reference_label: str | None = None,
    show_profile: bool = True,
    show_iqr: bool = True,
    palette: str = "viridis",
    compact: bool = False,
) -> None:
    bx, by = _resolve_pair_bins_spec(bins, names=("bins[0]", "bins[1]"))

    if pt_range is None:
        if isinstance(bx, np.ndarray):
            eff_pt_range = (float(bx[0]), float(bx[-1]))
        else:
            eff_pt_range = _auto_range(
                pt_isr,
                lo_pct=1.0,
                hi_pct=99.0,
                pad_frac=0.05,
                clamp_min=0.0,
                fallback=(0.0, 1000.0),
            )
    else:
        eff_pt_range = _validate_range("pt_range", pt_range)

    if risr_range is not None:
        eff_risr_range = _validate_range("risr_range", risr_range)
    elif isinstance(by, np.ndarray):
        eff_risr_range = (float(by[0]), float(by[-1]))
    else:
        default_r = (0.45, 1.15)
        ref_ok = (
            reference_ratio is None
            or not math.isfinite(float(reference_ratio))
            or (default_r[0] + 0.03 <= float(reference_ratio) <= default_r[1] - 0.03)
        )
        if len(r_isr) == 0:
            eff_risr_range = default_r
        else:
            in_default = float(np.mean((r_isr >= default_r[0]) & (r_isr <= default_r[1])))
            if in_default >= 0.45 and ref_ok:
                eff_risr_range = default_r
            else:
                lo_r, hi_r = _auto_range(
                    r_isr,
                    lo_pct=1.0,
                    hi_pct=99.0,
                    pad_frac=0.08,
                    fallback=default_r,
                )
                if reference_ratio is not None and math.isfinite(float(reference_ratio)):
                    rv = float(reference_ratio)
                    pad = max(0.05 * (hi_r - lo_r), 0.05)
                    lo_r = min(lo_r, rv - pad)
                    hi_r = max(hi_r, rv + pad)
                eff_risr_range = (lo_r, hi_r)

    x_edges = bx if isinstance(bx, np.ndarray) else np.linspace(eff_pt_range[0], eff_pt_range[1], bx + 1)
    y_edges = by if isinstance(by, np.ndarray) else np.linspace(eff_risr_range[0], eff_risr_range[1], by + 1)
    nx = len(x_edges) - 1

    panel.set_x_axis(
        title="p_{T}^{ISR} [GeV]",
        range=eff_pt_range,
        label_size=0.028 if compact else None,
    )
    panel.set_y_axis(title="R_{ISR}", range=eff_risr_range)
    panel.set_grid(x=True, y=True, style="dotted", over_heatmap=False)

    h2d, _, _ = np.histogram2d(
        pt_isr,
        r_isr,
        bins=(x_edges, y_edges),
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

    legend_count = 0
    # Compute binned median and IQR (25-75%) profile along pT^ISR.
    if (show_profile or show_iqr) and len(pt_isr) > 0:
        if profile_bins is not None:
            prof_edges, _ = _resolve_1d_edges(
                profile_bins,
                eff_pt_range,
                default_range=eff_pt_range,
                bins_name="profile_bins",
                range_name="pt_range",
            )
            n_prof = len(prof_edges) - 1
        else:
            n_prof = min(nx, 14 if compact else 18)
            prof_edges = np.linspace(eff_pt_range[0], eff_pt_range[1], n_prof + 1)
        # Select ONLY on pT^ISR (do NOT truncate r_isr to eff_risr_range before computing percentiles!).
        in_win = (pt_isr >= eff_pt_range[0]) & (pt_isr <= eff_pt_range[1])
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
            legend_count += 1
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
                clip_markers=True,
                glow=True,
                glow_alpha=0.55,
                zorder=8.0,
            )
            legend_count += 1

    if reference_ratio is not None and math.isfinite(float(reference_ratio)):
        ref_val = float(reference_ratio)
        ref_lbl = _truncate_label(
            str(reference_label) if reference_label is not None else f"Reference ({ref_val:.3f})",
            max_chars=30 if compact else 42,
        )
        # Draw a thin dashed curve spanning the frame so it enters the legend cleanly.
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
        legend_count += 1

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

    if legend_count > 0:
        panel.legend(
            pos="bottom-right",
            ncol=1,
            frame=True,
            bg="#FFFFFF",
            alpha=0.88,
            size=0.024 if compact else 0.028,
        )
    else:
        panel.legend(pos="none")


def _collect_combinatoric_margin_groups(
    traces: Sequence[Any] | None,
    groups: Mapping[str, Sequence[Any]] | None,
) -> list[tuple[str, np.ndarray]]:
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
    return grouped_rel


def _populate_combinatoric_margin(
    panel: Any,
    traces: Sequence[Any] | None,
    *,
    groups: Mapping[str, Sequence[Any]] | None = None,
    grouped_rel: list[tuple[str, np.ndarray]] | None = None,
    bins: int | Sequence[float] = 30,
    x_range: tuple[float, float] | None = None,
    ambiguous_threshold: float | None = 0.03,
    compact: bool = False,
    external_legend: bool = False,
) -> list[str]:
    edges, (x_lo, x_hi) = _resolve_1d_edges(
        bins,
        x_range,
        default_range=(-4.0, 2.0),
        log=False,
        bins_name="bins",
        range_name="x_range",
    )

    panel.set_x_axis(
        title="log_{10}(#Delta M_{T}^{2} / M_{T,winner}^{2})",
        range=(x_lo, x_hi),
    )
    panel.set_y_axis(title="Fraction of events / bin")
    panel.set_grid(x=True, y=True, style="dotted")

    if grouped_rel is None:
        grouped_rel = _collect_combinatoric_margin_groups(traces, groups)

    # Shaded ambiguous region below threshold.
    legend_labels: list[str] = []
    if ambiguous_threshold is not None and math.isfinite(float(ambiguous_threshold)) and float(ambiguous_threshold) > 0.0:
        thresh_log = math.log10(float(ambiguous_threshold))
        if thresh_log > x_lo:
            amb_lbl = f"Ambiguous (<{float(ambiguous_threshold) * 100.0:g}%)"
            panel.add_vspan(
                x_lo,
                min(thresh_log, x_hi),
                color="#BD1F01",
                alpha=0.12,
                label=amb_lbl,
                zorder=1.0,
            )
            legend_labels.append(amb_lbl)
            if thresh_log < x_hi:
                panel.add_vline(
                    thresh_log,
                    color="#BD1F01",
                    style="dashed",
                    width=1.6,
                    zorder=7.0,
                )

    # Map exact ties (rels == 0) strictly below edges[0] so they stay finite in _fraction_hist
    # and are accurately counted as underflow while remaining in the total-sample denominator.
    under_eps = min(1e-300, 10.0 ** (float(edges[0]) - 2.0))
    all_rels: list[np.ndarray] = []
    max_y = 0.0
    total_under = 0
    total_over = 0
    max_grp_chars = 24 if compact else (30 if external_legend else 26)
    for idx, (grp_label, rels) in enumerate(grouped_rel):
        fin_rels = rels[np.isfinite(rels)]
        if len(fin_rels) == 0:
            continue
        all_rels.append(fin_rels)
        log_vals = np.log10(np.maximum(fin_rels, under_eps))
        frac, n_u, n_o = _fraction_hist(log_vals, edges, clip=True)
        total_under += n_u
        total_over += n_o
        if frac.size > 0:
            max_y = max(max_y, float(np.max(frac)))
        med_rel = float(np.median(fin_rels))
        med_str = f"{math.log10(med_rel):+.2f}" if med_rel > 0.0 else f"<{x_lo:.1f}"
        short_grp = _truncate_label(grp_label, max_chars=max_grp_chars)
        lbl = f"{short_grp} (med {med_str})" if compact else f"{short_grp} (med {med_str}, n={len(fin_rels)})"
        legend_labels.append(lbl)
        _add_step_overlay(
            panel,
            frac,
            edges,
            label=lbl,
            color=_PALETTE[idx % len(_PALETTE)],
            style=_LINE_STYLES[idx % len(_LINE_STYLES)],
            fill_alpha=0.16 if len(grouped_rel) <= 5 else 0.08,
            line_width=2.1 if len(grouped_rel) <= 6 else 1.8,
            zorder=4.0 + 0.2 * idx,
        )

    if all_rels:
        pooled = np.concatenate(all_rels)
        has_amb_badge = (
            ambiguous_threshold is not None
            and math.isfinite(float(ambiguous_threshold))
            and float(ambiguous_threshold) > 0.0
        )
        uo_note = _format_under_over_note(total_under, total_over, compact=compact)
        badge_lines: list[str] = []
        if has_amb_badge:
            assert ambiguous_threshold is not None
            n_amb = int(np.sum(pooled < float(ambiguous_threshold)))
            frac_amb = 100.0 * n_amb / len(pooled)
            badge_lines.append(
                f"Amb: {frac_amb:.1f}%"
                if compact
                else f"Ambiguous: {frac_amb:.1f}% ({n_amb}/{len(pooled)})"
            )
        if uo_note is not None:
            badge_lines.append(uo_note)

        has_left_badge = bool(badge_lines)
        if max_y > 0.0:
            if external_legend:
                headroom = 1.28 if has_left_badge else 1.18
            else:
                headroom = _dynamic_headroom(
                    len(legend_labels),
                    compact=compact,
                    has_left_badge=has_left_badge,
                )
            panel.set_y_axis(range=(0.0, max_y * headroom))
        else:
            panel.set_y_axis(range=(0.0, 1.0))
            panel.add_annotation(
                "All margins outside x_range",
                0.5,
                0.5,
                coords="axes",
                align="center",
                color="#555555",
                bg="#FFFFFF",
                bg_alpha=0.85,
            )
        if badge_lines:
            panel.add_annotation(
                "\n".join(badge_lines),
                0.03,
                0.94,
                coords="axes",
                align="top-left",
                color="#8B1A00" if has_amb_badge else "#333333",
                size=0.024 if compact else 0.027,
                bg="#FFFFFF",
                bg_alpha=0.86,
                border="#E2B4AC" if has_amb_badge else "#CCCCCC",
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

    if external_legend or not all_rels:
        panel.legend(pos="none")
    else:
        max_len = max((len(s) for s in legend_labels), default=0)
        leg_sz = 0.024 if compact else (0.025 if max_len > 36 or len(legend_labels) >= 5 else 0.028)
        panel.legend(
            pos="top-right",
            ncol=1,
            frame=True,
            bg="#FFFFFF",
            alpha=0.88,
            size=leg_sz,
        )
    return legend_labels


def _edge_display_label(frame: str, sample_obj: Any | None) -> str:
    if sample_obj is not None and hasattr(sample_obj, "frame_info") and callable(sample_obj.frame_info):
        try:
            info = sample_obj.frame_info(frame)
            parent_id = info.get("parent")
            if parent_id is not None and hasattr(sample_obj, "frame_names"):
                names = sample_obj.frame_names()
                if 0 <= int(parent_id) < len(names):
                    p_fmt = _format_frame_tlatex(names[int(parent_id)], max_chars=24)
                    c_fmt = _format_frame_tlatex(str(frame), max_chars=24)
                    return f"{p_fmt} #rightarrow {c_fmt}"
            elif parent_id is None:
                return _format_frame_tlatex(str(frame), max_chars=24)
        except Exception:
            pass
    if frame in _CANONICAL_EDGE_LABELS:
        return _CANONICAL_EDGE_LABELS[frame]
    return str(frame)


def _normalize_frames_arg(frames: str | Sequence[str]) -> tuple[str, ...]:
    """Normalize ``frames`` so a bare string is treated as a single frame name, not characters."""
    if isinstance(frames, bytes):
        raise TypeError("frames must be a frame name string or a sequence of frame name strings (not bytes)")
    if isinstance(frames, str):
        return (frames,)
    return tuple(str(f) for f in frames)


def _collect_boost_ladder_data(
    traces: Sequence[Any],
    frames: str | Sequence[str],
    qty: str,
) -> tuple[list[tuple[str, np.ndarray]], int]:
    norm_frames = _normalize_frames_arg(frames)
    sample_obj = traces[0] if len(traces) > 0 else None
    per_frame: list[tuple[str, np.ndarray]] = []
    n_dropped = 0
    for frame in norm_frames:
        vals: list[float] = []
        found_any = False
        for obj in traces:
            try:
                beta_vec, gamma = obj.edge_boost(frame)
                found_any = True
            except ValueError:
                continue
            beta_mag = float(beta_vec.mag) if hasattr(beta_vec, "mag") else float(beta_vec)
            gamma_f = float(gamma)
            if qty == "gamma":
                if not math.isfinite(gamma_f) or (math.isfinite(beta_mag) and beta_mag >= 1.0):
                    n_dropped += 1
                    continue
                vals.append(gamma_f)
            else:
                if not math.isfinite(beta_mag):
                    n_dropped += 1
                    continue
                vals.append(beta_mag)
        if len(traces) > 0 and not found_any:
            raise ValueError(f"Frame {frame!r} was not found in any provided trace/SolvedTree")
        lbl = _edge_display_label(str(frame), sample_obj)
        per_frame.append((lbl, np.asarray(vals, dtype=np.float64)))
    return per_frame, n_dropped


def _populate_boost_ladder(
    panel: Any,
    traces: Sequence[Any],
    *,
    frames: str | Sequence[str] = ("CM", "S", "X2a", "X2b"),
    per_frame: list[tuple[str, np.ndarray]] | None = None,
    n_dropped: int = 0,
    quantity: str = "gamma",
    bins: int | Sequence[float] = 36,
    x_range: tuple[float, float] | None = None,
    log_x: bool | None = None,
    log_y: bool | None = None,
    warn_gamma: float | None = 20.0,
    compact: bool = False,
    external_legend: bool = False,
) -> list[str]:
    qty = quantity.strip().lower()
    if qty not in ("gamma", "beta"):
        raise ValueError(f"quantity must be 'gamma' or 'beta' (got {quantity!r})")

    eff_log_x = (qty == "gamma") if log_x is None else bool(log_x)
    eff_log_y = (qty == "gamma") if log_y is None else bool(log_y)

    if per_frame is None:
        per_frame, n_dropped = _collect_boost_ladder_data(traces, frames, qty)

    non_empty = [arr for _, arr in per_frame if len(arr) > 0]
    pooled = np.concatenate(non_empty) if non_empty else np.empty(0, dtype=np.float64)

    if _is_edge_sequence(bins):
        edges, (x_lo, x_hi) = _resolve_1d_edges(
            bins,
            x_range,
            default_range=(1.0, 30.0) if qty == "gamma" else (0.0, 1.0),
            log=eff_log_x,
            bins_name="bins",
            range_name="x_range",
        )
    else:
        if x_range is not None:
            # Respect the user's explicit positive x_range verbatim in log-x mode.
            x_lo, x_hi = _validate_range("x_range", x_range, strictly_positive=eff_log_x)
        elif qty == "gamma":
            x_lo = 1.0
            hi_data = float(np.percentile(pooled, 99.5)) * 1.4 if len(pooled) > 0 else 30.0
            hi_warn = float(warn_gamma) * 2.0 if (warn_gamma is not None and math.isfinite(float(warn_gamma))) else 10.0
            x_hi = max(hi_data, hi_warn, 5.0)
            if x_hi <= x_lo:
                x_hi = x_lo * 10.0 if eff_log_x else x_lo + 1.0
        else:
            x_lo, x_hi = (1e-3, 1.0) if eff_log_x else (0.0, 1.0)
        edges, (x_lo, x_hi) = _resolve_1d_edges(
            bins,
            (x_lo, x_hi),
            default_range=(x_lo, x_hi),
            log=eff_log_x,
            bins_name="bins",
            range_name="x_range",
        )

    x_title = "Edge Lorentz factor #gamma" if qty == "gamma" else "Edge boost |#beta|"
    panel.set_x_axis(title=x_title, range=(x_lo, x_hi), log=eff_log_x)
    panel.set_y_axis(title="Fraction of events / bin", log=eff_log_y)
    panel.set_grid(x=True, y=True, style="dotted")

    legend_labels: list[str] = []
    if (
        qty == "gamma"
        and warn_gamma is not None
        and math.isfinite(float(warn_gamma))
        and float(warn_gamma) < x_hi
    ):
        wg = float(warn_gamma)
        w_lbl = f"#gamma > {wg:g}"
        panel.add_vspan(
            max(wg, x_lo),
            x_hi,
            color="#BD1F01",
            alpha=0.12,
            label=w_lbl,
            zorder=1.0,
        )
        legend_labels.append(w_lbl)
        if wg > x_lo:
            panel.add_vline(wg, color="#BD1F01", style="dashed", width=1.6, zorder=7.0)

    max_y = 0.0
    min_pos = math.inf
    any_plotted = False
    total_under = 0
    total_over = 0
    max_edge_chars = 22 if compact else (30 if external_legend else 26)
    for idx, (edge_lbl, arr) in enumerate(per_frame):
        if len(arr) == 0:
            continue
        any_plotted = True
        frac, n_u, n_o = _fraction_hist(arr, edges, clip=True)
        total_under += n_u
        total_over += n_o
        if frac.size > 0:
            max_y = max(max_y, float(np.max(frac)))
            pos_bins = frac[frac > 0.0]
            if pos_bins.size > 0:
                min_pos = min(min_pos, float(np.min(pos_bins)))
        med = float(np.median(arr))
        p99 = float(np.percentile(arr, 99.0))
        short_edge = _truncate_edge_label(edge_lbl, max_chars=max_edge_chars)
        if qty == "gamma":
            lbl = (
                f"{short_edge} ({med:.2f} / {p99:.1f})"
                if compact
                else f"{short_edge} (med {med:.2f}, p99 {p99:.1f})"
            )
        else:
            lbl = (
                f"{short_edge} ({med:.2f} / {p99:.2f})"
                if compact
                else f"{short_edge} (med {med:.2f}, p99 {p99:.2f})"
            )
        legend_labels.append(lbl)
        _add_step_overlay(
            panel,
            frac,
            edges,
            label=lbl,
            color=_PALETTE[idx % len(_PALETTE)],
            style=_LINE_STYLES[idx % len(_LINE_STYLES)],
            fill_alpha=0.15 if len(per_frame) <= 5 else 0.08,
            line_width=2.1 if len(per_frame) <= 6 else 1.8,
            zorder=4.0 + 0.2 * idx,
        )

    note_lines: list[str] = []
    if n_dropped > 0:
        note_lines.append(
            f"Dropped: {n_dropped} (#beta #geq 1)"
            if compact
            else f"Dropped {n_dropped} edge(s) (#beta #geq 1 / non-finite)"
        )
    uo_note = _format_under_over_note(total_under, total_over, compact=compact)
    if uo_note is not None:
        note_lines.append(uo_note)

    if any_plotted and max_y > 0.0:
        if eff_log_y:
            # Do not clamp y_lo at 1e-4 so rare high-gamma tails (< 1e-4) stay visible.
            y_lo = min(0.05, min_pos * 0.4) if math.isfinite(min_pos) else 1e-4
            if external_legend:
                log_mult = 4.5
            else:
                # Extra decades of headroom so multi-row legends sit cleanly above peaks.
                log_mult = (22.0 if compact else 14.0) * (1.55 ** max(0, len(legend_labels) - 4))
            y_hi = max(2.0, max_y * min(log_mult, 250.0))
            if y_hi <= y_lo * 10.0:
                y_hi = y_lo * 100.0
            panel.set_y_axis(range=(y_lo, y_hi), log=True)
        else:
            headroom = (
                1.22
                if external_legend
                else _dynamic_headroom(
                    len(legend_labels),
                    compact=compact,
                    has_left_badge=bool(note_lines),
                )
            )
            panel.set_y_axis(range=(0.0, max_y * headroom), log=False)
    else:
        if eff_log_y:
            panel.set_y_axis(range=(1e-3, 1.0), log=True)
        else:
            panel.set_y_axis(range=(0.0, 1.0), log=False)
        panel.add_annotation(
            "No boost samples in range" if any_plotted else "No boost samples available",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )

    if note_lines:
        note_pos = "top-left" if qty == "gamma" else "top-right"
        note_x = 0.03 if note_pos == "top-left" else 0.97
        panel.add_annotation(
            "\n".join(note_lines),
            note_x,
            0.94,
            coords="axes",
            align=note_pos,
            color="#8B1A00" if n_dropped > 0 else "#333333",
            size=0.023 if compact else 0.026,
            bg="#FFFFFF",
            bg_alpha=0.88,
            border="#E2B4AC" if n_dropped > 0 else "#CCCCCC",
            rx=3.0,
            zorder=15.0,
        )

    if external_legend or not any_plotted:
        panel.legend(pos="none")
    else:
        leg_pos = "top-right" if qty == "gamma" else "top-left"
        max_len = max((len(s) for s in legend_labels), default=0)
        leg_sz = 0.024 if compact else (0.024 if max_len > 36 or len(legend_labels) >= 5 else 0.028)
        panel.legend(
            pos=leg_pos,
            ncol=1,
            frame=True,
            bg="#FFFFFF",
            alpha=0.88,
            size=leg_sz,
        )
    return legend_labels


# ---------------------------------------------------------------------------
# Public Diagnostic Plot Builders (10 functions)
# ---------------------------------------------------------------------------


def isr_plateau(
    result: Any,
    *,
    pt_range: tuple[float, float] | None = None,
    risr_range: tuple[float, float] | None = None,
    bins: int | Sequence[float] | tuple[Any, Any] = (36, 36),
    profile_bins: int | Sequence[float] | None = None,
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

    Binned medians and 25–75% quartiles are computed over all finite valid events whose
    ``pT^ISR`` lies inside ``pt_range`` without truncating ``R_ISR`` to ``risr_range``.

    Parameters
    ----------
    result:
        Output from :func:`hep_rjr.jets_leps_isr` or :func:`hep_rjr.leps_isr`
        (NumPy, Awkward, or PyArrow fields), a mapping with ``pt_isr``/``r_isr``
        keys, or a sequence of single-event outputs / ``EventTrace`` objects.
    pt_range:
        Optional ``(min, max)`` range in GeV for ``pT^ISR`` (auto-derived if omitted).
    risr_range:
        Optional vertical range for ``R_ISR``.  Defaults to ``(0.45, 1.15)`` when
        data overlaps the compressed-spectrum window, automatically expanding if
        most events (or ``reference_ratio``) lie outside that interval.
    bins:
        Bin specification following the unified rule: a positive ``int`` applies to
        both axes; a 2-``tuple`` ``(bx, by)`` sets per-axis counts and/or 1D edge
        sequences; a ``list`` or 1D ``np.ndarray`` of length >= 2 gives explicit
        bin edges applied to both axes.
    profile_bins:
        Optional bin count or explicit ``pT^ISR`` edge sequence for the overlaid
        bin-median and IQR band (defaults to ``min(nx, 18)``).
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
    src = _normalize_result_source(result)
    pt_isr, r_isr = _extract_valid_pair(src, "pt_isr", "r_isr")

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
        profile_bins=profile_bins,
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
    bins: int | Sequence[float] = 30,
    x_range: tuple[float, float] | None = None,
    ambiguous_threshold: float | None = 0.03,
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
    ``N_jet = 3``, ``N_jet >= 4``) unless explicit ``groups`` are supplied.  ``bins``
    accepts either a positive ``int`` bin count or a 1D ``list`` / ``np.ndarray`` of
    at least 2 finite strictly increasing bin edges.  When many groups or
    long group labels are provided, the legend automatically moves into a clean right
    sidebar so histogram peaks are never obscured.
    """
    hf = _import_hep_fig()
    _resolve_1d_edges(bins, x_range, default_range=(-4.0, 2.0), log=False)
    grouped_rel = _collect_combinatoric_margin_groups(traces, groups)
    est_labels = [lbl for lbl, _ in grouped_rel]
    if ambiguous_threshold is not None and math.isfinite(float(ambiguous_threshold)) and float(ambiguous_threshold) > 0.0:
        est_labels.append("Ambiguous")
    use_sidebar = bool(grouped_rel) and _should_use_sidebar_legend(
        est_labels,
        max_in_frame=5,
        max_label_chars=24,
    )
    n_rows = len(est_labels)
    fig_h = max(580.0, 44.0 * n_rows + 140.0) if use_sidebar else 580.0
    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        width=1120.0 if use_sidebar else 820.0,
        height=min(fig_h, 1100.0),
    )
    panel = fig.panel(id="combinatoric_margin", title=title)
    _populate_combinatoric_margin(
        panel,
        traces,
        groups=groups,
        grouped_rel=grouped_rel,
        bins=bins,
        x_range=x_range,
        ambiguous_threshold=ambiguous_threshold,
        compact=False,
        external_legend=use_sidebar,
    )
    if use_sidebar:
        sb = fig.sidebar_right(width_frac=0.33)
        sb.add_legend(
            title="Groups",
            panel=0,
            ncol=1 if n_rows <= 14 else 2,
            frame=True,
            size=0.023 if n_rows <= 10 else 0.019,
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

    ``bins`` accepts either a positive ``int`` bin count or a 1D ``list`` /
    ``np.ndarray`` of at least 2 finite strictly increasing bin edges.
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

    if _is_edge_sequence(bins):
        edges, eff_x_range = _resolve_1d_edges(
            bins,
            x_range,
            default_range=(0.0, 1.0),
            log=False,
            bins_name="bins",
            range_name="x_range",
        )
    else:
        n_bins = _validate_bin_count(bins, name="bins")
        if x_range is not None:
            eff_x_range = _validate_range("x_range", x_range)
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
    if show_ratio:
        eff_ratio_range = _validate_range("ratio_range", ratio_range)
    else:
        eff_ratio_range = (float(ratio_range[0]), float(ratio_range[1]))

    series_labels = [_truncate_label(lbl, max_chars=36) for lbl, _ in resolved]
    use_sidebar = _should_use_sidebar_legend(
        series_labels,
        max_in_frame=5,
        max_label_chars=34,
    )
    base_h = 700.0 if show_ratio else 580.0
    fig_h = max(base_h, 40.0 * len(series_labels) + 180.0) if use_sidebar else base_h
    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        suptitle=title if show_ratio else None,
        width=1120.0 if use_sidebar else 840.0,
        height=min(fig_h, 1100.0),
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
    total_under = 0
    total_over = 0
    for idx, ((_, arr), disp_lbl) in enumerate(zip(resolved, series_labels)):
        frac, n_u, n_o = _fraction_hist(arr, edges, clip=True)
        total_under += n_u
        total_over += n_o
        vals = frac if normalize else (frac * float(len(arr)))
        if vals.size > 0:
            max_y = max(max_y, float(np.max(vals)))
        col = _PALETTE[idx % len(_PALETTE)]
        sty = _LINE_STYLES[idx % len(_LINE_STYLES)]
        _add_step_overlay(
            main,
            vals,
            edges,
            label=disp_lbl,
            color=col,
            style=sty,
            fill_alpha=0.14 if len(resolved) <= 5 else 0.07,
            line_width=2.2 if len(resolved) <= 6 else 1.8,
            zorder=4.0 + 0.2 * idx,
        )
        hists.append((disp_lbl, vals, col, sty))

    uo_note = _format_under_over_note(total_under, total_over, compact=False)
    if max_y > 0.0:
        headroom = (
            1.28 if (use_sidebar and uo_note) else (1.24 if use_sidebar else _dynamic_headroom(len(series_labels), has_left_badge=bool(uo_note)))
        )
        main.set_y_axis(range=(0.0, max_y * headroom))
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

    if uo_note is not None:
        main.add_annotation(
            uo_note,
            0.03,
            0.94,
            coords="axes",
            align="top-left",
            color="#333333",
            size=0.026,
            bg="#FFFFFF",
            bg_alpha=0.86,
            border="#CCCCCC",
            rx=3.0,
            zorder=15.0,
        )

    if reference_lines:
        x_span = max(eff_x_range[1] - eff_x_range[0], 1e-12)
        sorted_refs: list[tuple[float, float, str]] = []
        for ref_lbl, x_val in reference_lines.items():
            xv = float(x_val)
            if math.isfinite(xv):
                fx = (xv - eff_x_range[0]) / x_span
                sorted_refs.append((fx, xv, _truncate_label(str(ref_lbl), max_chars=26)))
        sorted_refs.sort(key=lambda t: t[0])

        # Stagger annotation y-positions cleanly when multiple reference lines sit close in x.
        y_slots = [0.62, 0.50, 0.38, 0.26, 0.74, 0.16]
        placed: list[tuple[float, float]] = []
        ref_font = 0.029 if len(sorted_refs) <= 4 else 0.024
        for fx, xv, ref_lbl in sorted_refs:
            main.add_vline(
                xv,
                color="#222222",
                style="dashed",
                width=1.6,
                zorder=9.0,
            )
            if 0.0 <= fx <= 1.0:
                place_left = fx > 0.62
                tx = max(0.04, fx - 0.02) if place_left else min(0.96, fx + 0.02)
                # Pick first vertical slot that stays clear of nearby placed labels.
                chosen_ty = y_slots[0]
                for cand_ty in y_slots:
                    if all(abs(tx - px) > 0.22 or abs(cand_ty - py) > 0.10 for px, py in placed):
                        chosen_ty = cand_ty
                        break
                else:
                    chosen_ty = y_slots[len(placed) % len(y_slots)]
                placed.append((tx, chosen_ty))
                main.add_annotation(
                    ref_lbl,
                    tx,
                    chosen_ty,
                    coords="axes",
                    align="right" if place_left else "left",
                    color="#222222",
                    size=ref_font,
                    bg="#FFFFFF",
                    bg_alpha=0.88,
                    border="#CCCCCC",
                    rx=3.0,
                    zorder=15.0,
                )

    if use_sidebar:
        main.legend(pos="none")
        sb = fig.sidebar_right(width_frac=0.30)
        sb.add_legend(
            title="Rules",
            panel=0,
            ncol=1 if len(series_labels) <= 14 else 2,
            frame=True,
            size=0.024 if len(series_labels) <= 10 else 0.020,
        )
    else:
        max_len = max((len(s) for s in series_labels), default=0)
        leg_sz = 0.025 if max_len > 28 or len(series_labels) >= 5 else 0.029
        main.legend(
            pos="top-right",
            ncol=1,
            frame=True,
            bg="#FFFFFF",
            alpha=0.88,
            size=leg_sz,
        )

    if show_ratio:
        base_vals = hists[0][1]
        pad = fig.panel(
            id="ratio",
            x_title=x_title,
            y_title="Rule / Baseline",
            x_range=eff_x_range,
            y_range=eff_ratio_range,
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

    src = _normalize_result_source(result) if result is not None else None
    vmask: np.ndarray | None = None
    n_total: int | None = None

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
                if src is not None and _has_field(src, "valid"):
                    raw_valid = (
                        _to_1d_bool(src["valid"])
                        if isinstance(src, Mapping)
                        else _to_1d_bool(src.valid)
                    )
                    n_total = len(raw_valid)
                    n_valid_res = int(raw_valid.sum())
                    vmask = raw_valid
                    if n_len == n_total:
                        columns = [c[raw_valid] for c in columns]
                    elif n_len == n_valid_res:
                        # Caller supplied arrays already filtered to valid events.
                        pass
                    else:
                        raise ValueError(
                            f"Observable length ({n_len}) matches neither total events ({n_total}) "
                            f"nor valid events ({n_valid_res}) in result.valid"
                        )
                else:
                    n_total = n_len
                    vmask = np.ones(n_len, dtype=np.bool_)
        else:
            if src is None:
                raise ValueError(
                    "correlation_matrix requires a result object when observables is a sequence of (field, label) pairs"
                )
            raw_cols: list[np.ndarray] = []
            for field_name, lbl in observables:
                raw = _extract_raw_field(src, field_name)
                if n_total is None:
                    n_total = len(raw)
                elif len(raw) != n_total:
                    raise ValueError(
                        f"Observable field {field_name!r} length ({len(raw)}) != first field length ({n_total})"
                    )
                labels.append(str(lbl))
                raw_cols.append(raw)
            if n_total is not None:
                vmask = _extract_valid_mask(src, n_total)
                columns = [c[vmask] for c in raw_cols]
    else:
        if src is None:
            raise ValueError(
                "correlation_matrix requires result or explicit observables={...}"
            )
        mass_candidates = [
            ("pt_isr", "p_{T}^{ISR}"),
            ("r_isr", "R_{ISR}"),
            ("m_perp", "M_{#perp}"),
            ("gamma_t", "#gamma_{#perp}"),
        ]
        mass_block = [(f, l) for f, l in mass_candidates if _has_field(src, f)]
        angular_candidates = [
            ("cos_cm", "cos#theta_{CM}"),
            ("cos_s", "cos#theta_{S}"),
            ("dphi_cm_i", "#Delta#phi_{CM,I}"),
        ]
        angular_block = [(f, l) for f, l in angular_candidates if _has_field(src, f)]
        if not angular_block and _has_field(src, "dphi_met_v"):
            angular_block = [("dphi_met_v", "#Delta#phi_{MET,V}")]

        first_candidates = mass_block or angular_block
        if not first_candidates:
            raise ValueError(
                "correlation_matrix found none of the default observable fields in result; "
                "pass explicit observables={...} instead"
            )
        extracted_cache: dict[str, np.ndarray] = {}
        first_field = first_candidates[0][0]
        first_raw = _extract_raw_field(src, first_field)
        extracted_cache[first_field] = first_raw
        n_total = len(first_raw)
        vmask = _extract_valid_mask(src, n_total)

        for field_name, lbl in mass_block:
            arr = extracted_cache.get(field_name)
            if arr is None:
                arr = _extract_raw_field(src, field_name)
            if len(arr) != n_total:
                raise ValueError(
                    f"Field {field_name!r} length ({len(arr)}) != {first_field!r} length ({n_total})"
                )
            labels.append(lbl)
            columns.append(arr[vmask])

        if angular_block:
            if labels:
                auto_dividers.append(len(labels))
            for field_name, lbl in angular_block:
                arr = extracted_cache.get(field_name)
                if arr is None:
                    arr = _extract_raw_field(src, field_name)
                if len(arr) != n_total:
                    raise ValueError(
                        f"Field {field_name!r} length ({len(arr)}) != {first_field!r} length ({n_total})"
                    )
                labels.append(lbl)
                columns.append(arr[vmask])

    # Honor traces= in all modes (both default and explicit observables=).
    if traces is not None:
        if columns:
            n_col = len(columns[0])
            if vmask is not None and len(traces) == len(vmask):
                aligned_traces = [t for t, ok in zip(traces, vmask) if bool(ok)]
                if len(aligned_traces) != n_col:
                    raise ValueError(
                        f"Masked traces length ({len(aligned_traces)}) does not match observable length ({n_col})"
                    )
            elif len(traces) == n_col:
                aligned_traces = list(traces)
            else:
                expected_total = len(vmask) if vmask is not None else n_col
                raise ValueError(
                    f"traces length ({len(traces)}) must match either total events ({expected_total}) "
                    f"or valid events ({n_col})"
                )
        else:
            if src is not None and _has_field(src, "valid"):
                raw_valid = (
                    _to_1d_bool(src["valid"])
                    if isinstance(src, Mapping)
                    else _to_1d_bool(src.valid)
                )
                if len(traces) == len(raw_valid):
                    aligned_traces = [t for t, ok in zip(traces, raw_valid) if bool(ok)]
                elif len(traces) == int(raw_valid.sum()):
                    aligned_traces = list(traces)
                else:
                    raise ValueError(
                        f"traces length ({len(traces)}) must match either total events ({len(raw_valid)}) "
                        f"or valid events ({int(raw_valid.sum())})"
                    )
            else:
                aligned_traces = list(traces)

        m_i_vals = np.asarray([_trace_m_i(t) for t in aligned_traces], dtype=np.float64)
        margin_vals = np.asarray(
            [
                math.log10(max(r, 1e-6)) if (r := _trace_margin_rel(t)) is not None else math.nan
                for t in aligned_traces
            ],
            dtype=np.float64,
        )
        if labels:
            auto_dividers.append(len(labels))
        labels.extend(["M_{I}", "log_{10} margin"])
        columns.extend([m_i_vals, margin_vals])

    n_obs = len(labels)
    if n_obs == 0:
        raise ValueError("correlation_matrix requires at least one observable")

    disp_labels = [_truncate_label(lbl, max_chars=26) for lbl in labels]
    matrix = _compute_correlation_matrix(columns, meth)

    eff_dividers = (
        [int(d) for d in dividers if 0 < int(d) < n_obs]
        if dividers is not None
        else [d for d in auto_dividers if 0 < d < n_obs]
    )

    # Scale canvas and cell annotations gracefully from 2x2 up to dense 20x20+ matrices.
    cell_px = 68.0 if n_obs <= 10 else (56.0 if n_obs <= 16 else 44.0)
    max_lbl_len = max(len(s) for s in disp_labels)
    margin_extra = min(140.0, max(0.0, (max_lbl_len - 10) * 6.5))
    mat_w = min(1600.0, max(660.0, cell_px * n_obs + 250.0 + margin_extra))
    mat_h = min(1450.0, max(580.0, cell_px * n_obs + 210.0 + margin_extra * 0.8))

    spec: dict[str, Any] = {
        "experiment": experiment,
        "width": mat_w,
        "height": mat_h,
        "x_labels": disp_labels,
        "y_labels": disp_labels,
        "values": matrix,
        "palette": palette,
        "z_range": [-1.0, 1.0],
        "z_levels": [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "z_title": "Pearson r" if meth == "pearson" else "Spearman #rho",
        "annotate": n_obs <= 16,
        "fmt": ".2f" if n_obs <= 12 else ".1f",
    }
    if n_obs <= 10 and max_lbl_len <= 18:
        spec["x_label_angle"] = -45.0 if n_obs >= 5 else 0.0
    if eff_dividers:
        spec["dividers_x"] = eff_dividers
        spec["dividers_y"] = eff_dividers
    if all(cell is None for row in matrix for cell in row):
        spec["annotations"] = [
            {
                "text": "No finite correlation pairs",
                "x": 0.5,
                "y": 0.5,
                "coords": "axes",
                "align": "center",
                "color": "#555555",
            }
        ]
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
    frames: str | Sequence[str] = ("CM", "S", "X2a", "X2b"),
    quantity: str = "gamma",
    bins: int | Sequence[float] = 36,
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
    objects and queries ``edge_boost(frame)`` for each requested tree frame (a bare
    string such as ``frames="CM"`` is treated as a single frame name).  ``bins``
    accepts either a positive ``int`` bin count or a 1D ``list`` / ``np.ndarray`` of
    explicit bin edges.  Edges with ``beta >= 1`` (non-finite ``gamma``) are counted
    and annotated when present; rare high-``gamma`` bins below ``1e-4`` remain visible
    in log-y mode.
    """
    hf = _import_hep_fig()
    norm_frames = _normalize_frames_arg(frames)
    qty = quantity.strip().lower()
    if qty not in ("gamma", "beta"):
        raise ValueError(f"quantity must be 'gamma' or 'beta' (got {quantity!r})")
    eff_log_x = (qty == "gamma") if log_x is None else bool(log_x)
    if _is_edge_sequence(bins):
        _validate_edges(bins, name="bins", strictly_positive=eff_log_x)
    else:
        _validate_bin_count(bins, name="bins")
    if x_range is not None:
        _validate_range("x_range", x_range, strictly_positive=eff_log_x)

    per_frame, n_dropped = _collect_boost_ladder_data(traces, norm_frames, qty)
    est_labels = [lbl for lbl, arr in per_frame if len(arr) > 0]
    if qty == "gamma" and warn_gamma is not None and math.isfinite(float(warn_gamma)):
        est_labels.append(f"#gamma > {float(warn_gamma):g}")
    use_sidebar = bool([arr for _, arr in per_frame if len(arr) > 0]) and _should_use_sidebar_legend(
        est_labels,
        max_in_frame=5,
        max_label_chars=26,
    )
    fig_h = max(580.0, 42.0 * len(est_labels) + 140.0) if use_sidebar else 580.0
    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        width=1120.0 if use_sidebar else 820.0,
        height=min(fig_h, 1100.0),
    )
    panel = fig.panel(id="boost_ladder", title=title)
    _populate_boost_ladder(
        panel,
        traces,
        frames=norm_frames,
        per_frame=per_frame,
        n_dropped=n_dropped,
        quantity=quantity,
        bins=bins,
        x_range=x_range,
        log_x=log_x,
        log_y=log_y,
        warn_gamma=warn_gamma,
        compact=False,
        external_legend=use_sidebar,
    )
    if use_sidebar:
        sb = fig.sidebar_right(width_frac=0.33)
        sb.add_legend(
            title="Tree Edges",
            panel=0,
            ncol=1 if len(est_labels) <= 14 else 2,
            frame=True,
            size=0.023 if len(est_labels) <= 10 else 0.019,
        )
    return _maybe_save(fig, out, dpi)


def _populate_shift_panel(
    panel: Any,
    values: np.ndarray,
    *,
    panel_title: str,
    x_title: str,
    user_range: tuple[float, float] | None,
    default_range: tuple[float, float],
    bins_spec: int | Sequence[float],
    color: str,
    empty_text: str,
) -> None:
    if _is_edge_sequence(bins_spec):
        edges, (x_lo, x_hi) = _resolve_1d_edges(
            bins_spec,
            user_range,
            default_range=default_range,
            log=False,
            bins_name="bins",
            range_name="range",
        )
    else:
        n_bins = _validate_bin_count(bins_spec, name="bins")
        if user_range is not None:
            x_lo, x_hi = _validate_range("range", user_range)
        else:
            x_lo, x_hi = default_range
            if len(values) > 0:
                in_def = int(np.sum((values >= x_lo) & (values <= x_hi)))
                if in_def == 0:
                    x_lo, x_hi = _auto_range(
                        values,
                        lo_pct=1.0,
                        hi_pct=99.0,
                        pad_frac=0.08,
                        fallback=default_range,
                    )
                    # Keep 0 visible as reference anchor when auto-expanding.
                    x_lo = min(x_lo, -0.05 * max(abs(x_hi), 1.0))
                    x_hi = max(x_hi, 0.05 * max(abs(x_lo), 1.0))
        edges = np.linspace(x_lo, x_hi, n_bins + 1)
    panel.set_title(panel_title)
    panel.set_x_axis(title=x_title, range=(x_lo, x_hi))
    panel.set_y_axis(title="Fraction of events / bin")
    panel.set_grid(x=True, y=True, style="dotted")
    if x_lo <= 0.0 <= x_hi:
        panel.add_vline(0.0, color="#BD1F01", style="dashed", width=1.6, zorder=7.0)
    panel.legend(pos="none")

    fin_values = values[np.isfinite(values)]
    if len(fin_values) > 0:
        frac, n_under, n_over = _fraction_hist(fin_values, edges, clip=True)
        _add_step_overlay(
            panel,
            frac,
            edges,
            label="",
            color=color,
            style="solid",
            fill_alpha=0.22,
            line_width=2.1,
            zorder=4.0,
        )
        max_y = float(np.max(frac)) if frac.size > 0 else 0.0
        if max_y > 0.0:
            corner = _choose_quiet_corner(frac, edges)
            panel.set_y_axis(range=(0.0, max(max_y * 1.48, 0.1)))
        else:
            corner = "top-right"
            panel.set_y_axis(range=(0.0, 1.0))
            panel.add_annotation(
                "All shifts outside range",
                0.5,
                0.5,
                coords="axes",
                align="center",
                color="#555555",
                bg="#FFFFFF",
                bg_alpha=0.85,
            )
        q25, q50, q75 = np.percentile(fin_values, [25.0, 50.0, 75.0])
        stats_lines = [
            f"n = {len(fin_values)}",
            f"med = {q50:+.3f}",
            f"IQR = {q75 - q25:.3f}",
        ]
        uo_note = _format_under_over_note(n_under, n_over, compact=False)
        if uo_note is not None:
            stats_lines.append(uo_note)
        ax_x = 0.04 if corner == "top-left" else 0.96
        panel.add_annotation(
            "\n".join(stats_lines),
            ax_x,
            0.94,
            coords="axes",
            align=corner,
            color="#222222",
            size=0.029,
            bg="#FFFFFF",
            bg_alpha=0.88,
            border="#CCCCCC",
            rx=4.0,
            zorder=15.0,
        )
    else:
        panel.set_y_axis(range=(0.0, 1.0))
        panel.add_annotation(
            empty_text,
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )


def candidate_sensitivity(
    traces: Sequence[Any],
    *,
    rank: int = 1,
    bins: int | Sequence[float] | tuple[Any, Any] = 32,
    risr_range: tuple[float, float] | None = None,
    mperp_rel_range: tuple[float, float] | None = None,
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

    ``bins`` follows the unified rule: a positive ``int`` applies to both panels;
    a 2-``tuple`` ``(risr_bins, mperp_bins)`` sets per-panel counts and/or 1D edge
    sequences; a ``list`` or 1D ``np.ndarray`` of length >= 2 gives explicit bin
    edges shared across both panels.
    """
    hf = _import_hep_fig()
    if isinstance(rank, bool) or int(rank) < 1:
        raise ValueError(f"rank must be >= 1 (got {rank})")
    risr_bins, mperp_bins = _resolve_pair_bins_spec(bins, names=("bins[0]", "bins[1]"))
    if risr_range is not None:
        _validate_range("risr_range", risr_range)
    if mperp_rel_range is not None:
        _validate_range("mperp_rel_range", mperp_rel_range)

    d_risr_list: list[float] = []
    rel_mperp_list: list[float] = []
    for trace in traces:
        if getattr(trace, "n_outer_candidates", 0) <= rank:
            continue
        if _trace_n_recorded_candidates(trace) <= rank:
            continue
        win = trace.observables()
        try:
            alt = trace.select_candidate(rank).observables()
        except ValueError:
            # Skip non-viable runner-up partitions (e.g. 0-lepton all-ISR partition leaving S empty).
            continue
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

    _populate_shift_panel(
        p_risr,
        d_risr,
        panel_title=f"R_{{ISR}} shift (rank {rank} vs winner)",
        x_title=f"#Delta R_{{ISR}} = R_{{ISR}}^{{({rank})}} #minus R_{{ISR}}^{{(win)}}",
        user_range=risr_range,
        default_range=(-0.4, 0.4),
        bins_spec=risr_bins,
        color=_PALETTE[0],
        empty_text=f"No events with > {rank} candidates",
    )
    _populate_shift_panel(
        p_mperp,
        rel_mperp,
        panel_title=f"Relative M_{{#perp}} shift (rank {rank} vs winner)",
        x_title="#Delta M_{#perp} / M_{#perp}^{(win)}",
        user_range=mperp_rel_range,
        default_range=(-1.0, 1.0),
        bins_spec=mperp_bins,
        color=_PALETTE[2],
        empty_text=f"No events with > {rank} candidates",
    )

    return _maybe_save(fig, out, dpi)


def overview(
    result: Any,
    *,
    traces: Sequence[Any] | None = None,
    reference_ratio: float | None = None,
    bins: int | Mapping[str, Any] | None = None,
    profile_bins: int | Sequence[float] | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Render a 2x2 RJR diagnostic overview dashboard in one call.

    Parameters
    ----------
    result:
        Columnar or per-event RJR output.
    traces:
        Optional sequence of :class:`hep_rjr.EventTrace` objects to populate the
        combinatoric margin and boost ladder panels.
    reference_ratio:
        Optional horizontal reference ratio on the ISR plateau panel.
    bins:
        Optional global bin count ``int`` applied to all four panels, OR a dict of
        per-panel overrides keyed by ``"plateau"``, ``"margin"``, ``"m_perp"``,
        ``"angular"``, ``"boost"``, and/or ``"asymmetry"`` (accepting positive
        ``int`` counts, 1D ``list`` / ``np.ndarray`` explicit edges, or for
        ``"plateau"`` a 2-``tuple`` ``(bx, by)`` per the unified binning rule).
    profile_bins:
        Optional bin count or edge sequence for the ISR plateau median/IQR profile.

    Panels:
      - ``(0, 0)``: ``R_ISR`` vs ``pT^ISR`` plateau heatmap + IQR band + median profile.
      - ``(0, 1)``: Combinatoric decision margin (when *traces* is supplied) OR
        ``M_perp`` distribution stratified by ``gamma_perp`` (degrading gracefully
        to available scale observables or an informative note if omitted).
      - ``(1, 0)``: Angular distributions (``cos theta_{CM}``, ``cos theta_S``,
        ``Delta phi_{CM,I} / pi`` or ``|Delta phi_{MET,V}| / pi``) checking
        uniformity/decorrelation.
      - ``(1, 1)``: Per-edge boost ``gamma`` ladder (when *traces* is supplied) OR
        hemisphere mass asymmetry ``(M_{X2a} - M_{X2b}) / (M_{X2a} + M_{X2b})``
        (when *traces* is ``None``).
    """
    hf = _import_hep_fig()
    valid_bin_keys = {"plateau", "margin", "m_perp", "angular", "boost", "asymmetry"}
    if bins is None:
        b_plateau: Any = (28, 28)
        b_margin: Any = 26
        b_mperp: Any = 28
        b_angular: Any = 24
        b_boost: Any = 28
        b_asym: Any = 28
    elif isinstance(bins, (int, np.integer)) and not isinstance(bins, bool):
        n_all = int(bins)
        if n_all < 1:
            raise ValueError(f"bins must be >= 1 (got {bins!r})")
        b_plateau = (n_all, n_all)
        b_margin = n_all
        b_mperp = n_all
        b_angular = n_all
        b_boost = n_all
        b_asym = n_all
    elif isinstance(bins, Mapping):
        unknown = set(bins.keys()) - valid_bin_keys
        if unknown:
            raise ValueError(
                f"Unknown overview bins keys {sorted(unknown)!r}; "
                f"valid keys are {sorted(valid_bin_keys)!r}"
            )
        b_plateau = bins.get("plateau", (28, 28))
        b_margin = bins.get("margin", 26)
        b_mperp = bins.get("m_perp", 28)
        b_angular = bins.get("angular", 24)
        b_boost = bins.get("boost", 28)
        b_asym = bins.get("asymmetry", 28)
    else:
        raise TypeError(
            "overview bins must be None, an int, or a mapping of panel names to bin specs"
        )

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

    # Cache trace.observables() once across all four panels when result is a trace sequence.
    src = _normalize_result_source(result)

    # Panel (0, 0): ISR recoil plateau
    pt_isr, r_isr = _extract_valid_pair(src, "pt_isr", "r_isr")
    p00.set_title("ISR Recoil Plateau")
    _populate_isr_plateau(
        p00,
        pt_isr,
        r_isr,
        bins=b_plateau,
        profile_bins=profile_bins,
        reference_ratio=reference_ratio,
        compact=True,
    )

    # Panel (0, 1): Combinatoric margin (with traces) OR M_perp / gamma_perp / fallback scale (without traces)
    if traces is not None:
        p01.set_title("Combinatoric Decision Margin")
        _populate_combinatoric_margin(p01, traces, bins=b_margin, compact=True)
    else:
        has_mperp = _has_field(src, "m_perp")
        has_gammat = _has_field(src, "gamma_t")
        if has_mperp and has_gammat:
            p01.set_title("Transverse Mass & Boost Scale")
            m_perp, gamma_t = _extract_valid_pair(src, "m_perp", "gamma_t")
            m_range = _auto_range(
                m_perp,
                lo_pct=1.0,
                hi_pct=98.0,
                pad_frac=0.05,
                clamp_min=0.0,
                fallback=(0.0, 500.0),
            )
            m_edges, eff_m_range = _resolve_1d_edges(
                b_mperp,
                None if _is_edge_sequence(b_mperp) else m_range,
                default_range=m_range,
                bins_name="bins['m_perp']",
            )
            p01.set_x_axis(title="M_{#perp} [GeV]", range=eff_m_range)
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
                all_under = 0
                all_over = 0
                for idx, (lbl, arr, col, sty) in enumerate(slices):
                    if len(arr) == 0:
                        continue
                    frac, n_u, n_o = _fraction_hist(arr, m_edges, clip=True)
                    if idx == 0:
                        all_under, all_over = n_u, n_o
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
                uo_note = _format_under_over_note(all_under, all_over, compact=True)
                p01.set_y_axis(range=(0.0, max(max_y * (1.85 if uo_note else 1.75), 0.1)))
                if uo_note is not None:
                    p01.add_annotation(
                        uo_note,
                        0.03,
                        0.94,
                        coords="axes",
                        align="top-left",
                        color="#333333",
                        size=0.024,
                        bg="#FFFFFF",
                        bg_alpha=0.86,
                        border="#CCCCCC",
                        rx=3.0,
                        zorder=15.0,
                    )
                p01.legend(pos="top-right", ncol=1, frame=True, bg="#FFFFFF", alpha=0.88, size=0.026)
            else:
                p01.set_y_axis(range=(0.0, 1.0))
                p01.legend(pos="none")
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
        else:
            # Degrade gracefully when m_perp and/or gamma_t are absent from result.
            fallback_specs = [
                ("m_perp", "M_{#perp} [GeV]", "Transverse Mass Scale", 0.0, (0.0, 500.0)),
                ("gamma_t", "#gamma_{#perp}", "Transverse Boost Scale", 0.0, (0.0, 2.0)),
                ("m_s", "M_{S} [GeV]", "S-Frame Mass Scale", 0.0, (0.0, 500.0)),
                ("m_cm", "M_{CM} [GeV]", "CM Mass Scale", 0.0, (0.0, 1000.0)),
                ("pt_s", "p_{T}^{S} [GeV]", "S-Frame p_{T} Scale", 0.0, (0.0, 500.0)),
                ("pt_cm", "p_{T}^{CM} [GeV]", "CM p_{T} Scale", 0.0, (0.0, 500.0)),
            ]
            chosen_fb = next((spec for spec in fallback_specs if _has_field(src, spec[0])), None)
            if chosen_fb is not None:
                fb_field, fb_xtitle, fb_title, fb_cmin, fb_def = chosen_fb
                p01.set_title(fb_title)
                fb_vals = _extract_valid_1d(src, fb_field)
                fb_range = _auto_range(
                    fb_vals,
                    lo_pct=1.0,
                    hi_pct=98.0,
                    pad_frac=0.05,
                    clamp_min=fb_cmin,
                    fallback=fb_def,
                )
                fb_edges, eff_fb_range = _resolve_1d_edges(
                    b_mperp,
                    None if _is_edge_sequence(b_mperp) else fb_range,
                    default_range=fb_range,
                    bins_name="bins['m_perp']",
                )
                p01.set_x_axis(title=fb_xtitle, range=eff_fb_range)
                p01.set_y_axis(title="Fraction of events / bin")
                p01.set_grid(x=True, y=True, style="dotted")
                p01.legend(pos="none")
                if len(fb_vals) > 0:
                    frac, n_u, n_o = _fraction_hist(fb_vals, fb_edges, clip=True)
                    max_y = float(np.max(frac)) if frac.size > 0 else 0.0
                    _add_step_overlay(
                        p01,
                        frac,
                        fb_edges,
                        label="",
                        color=_PALETTE[0],
                        style="solid",
                        fill_alpha=0.18,
                        line_width=2.1,
                        zorder=4.0,
                    )
                    p01.set_y_axis(range=(0.0, max(max_y * 1.48, 0.1)))
                    q25, q50, q75 = np.percentile(fb_vals, [25.0, 50.0, 75.0])
                    stat_lines = [f"med = {q50:.2f}", f"IQR = {q75 - q25:.2f}"]
                    uo_note = _format_under_over_note(n_u, n_o, compact=True)
                    if uo_note is not None:
                        stat_lines.append(uo_note)
                    corner = _choose_quiet_corner(frac, fb_edges)
                    p01.add_annotation(
                        "\n".join(stat_lines),
                        0.04 if corner == "top-left" else 0.96,
                        0.94,
                        coords="axes",
                        align=corner,
                        color="#222222",
                        size=0.027,
                        bg="#FFFFFF",
                        bg_alpha=0.88,
                        border="#CCCCCC",
                        rx=4.0,
                        zorder=15.0,
                    )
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
            else:
                p01.set_title("Transverse Mass & Boost Scale")
                p01.set_x_axis(title="M_{#perp} [GeV]", range=(0.0, 1.0))
                p01.set_y_axis(title="Fraction of events / bin", range=(0.0, 1.0))
                p01.set_grid(x=True, y=True, style="dotted")
                p01.legend(pos="none")
                p01.add_annotation(
                    "M_{#perp} / #gamma_{#perp} not in result",
                    0.5,
                    0.5,
                    coords="axes",
                    align="center",
                    color="#555555",
                    bg="#FFFFFF",
                    bg_alpha=0.85,
                )

    # Panel (1, 0): Angular distributions
    p10.set_title("Angular Decorrelation")
    has_cos = _has_field(src, "cos_cm") and _has_field(src, "cos_s")
    has_dphi_cm = _has_field(src, "dphi_cm_i")
    has_dphi_met = (not has_dphi_cm) and _has_field(src, "dphi_met_v")
    ang_range = (-1.0, 1.0) if has_cos else (0.0, 1.0)
    ang_edges, eff_ang_range = _resolve_1d_edges(
        b_angular,
        None if _is_edge_sequence(b_angular) else ang_range,
        default_range=ang_range,
        bins_name="bins['angular']",
    )
    if has_cos:
        ang_x_title = "cos#theta  or  |#Delta#phi| / #pi" if has_dphi_met else "cos#theta  or  #Delta#phi / #pi"
    elif has_dphi_cm:
        ang_x_title = "#Delta#phi_{CM,I} / #pi"
    elif has_dphi_met:
        ang_x_title = "|#Delta#phi_{MET,V}| / #pi"
    else:
        ang_x_title = "Angular observable"
    p10.set_x_axis(title=ang_x_title, range=eff_ang_range, label_size=0.028)
    p10.set_y_axis(title="Probability density")
    p10.set_grid(x=True, y=True, style="dotted")

    ang_series: list[tuple[str, np.ndarray, bool]] = []
    if has_cos:
        ang_series.append(("cos#theta_{CM}", _extract_valid_1d(src, "cos_cm"), False))
        ang_series.append(("cos#theta_{S}", _extract_valid_1d(src, "cos_s"), False))
    if has_dphi_cm:
        dphi = _extract_valid_1d(src, "dphi_cm_i") / math.pi
        dphi_lbl = "#Delta#phi_{CM,I} / #pi (0.5#times)" if has_cos else "#Delta#phi_{CM,I} / #pi"
        ang_series.append((dphi_lbl, dphi, True))
    elif has_dphi_met:
        # dphi_met_v is signed in [-pi, pi]; take abs() so negative angles are preserved on [0, 1].
        dphi = np.abs(_extract_valid_1d(src, "dphi_met_v")) / math.pi
        dphi_lbl = "|#Delta#phi_{MET,V}| / #pi (0.5#times)" if has_cos else "|#Delta#phi_{MET,V}| / #pi"
        ang_series.append((dphi_lbl, dphi, True))

    max_ang_y = 0.0
    any_ang = False
    n_ang_sub = max(2, (len(ang_edges) - 1) // 2)
    for idx, (lbl, arr, is_dphi) in enumerate(ang_series):
        if len(arr) == 0:
            continue
        any_ang = True
        if is_dphi and has_cos:
            # Plot |Delta phi| / pi on its native [0, 1] support inside [-1, 1]
            sub_edges = np.linspace(0.0, 1.0, n_ang_sub + 1)
            dens, _ = np.histogram(arr, bins=sub_edges, density=True)
            # Scale by 0.5 so uniform on [0, 1] aligns visually with uniform on [-1, 1] (0.5)
            dens = 0.5 * dens
            edges_use = sub_edges
        else:
            dens, _ = np.histogram(arr, bins=ang_edges, density=True)
            edges_use = ang_edges
        if dens.size > 0 and np.all(np.isfinite(dens)):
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

    if any_ang and max_ang_y > 0.0:
        ref_uniform = 0.5 if has_cos else 1.0
        p10.add_hline(ref_uniform, color="#666666", style="dashed", width=1.2, zorder=2.0)
        p10.set_y_axis(range=(0.0, max(max_ang_y * 1.55, ref_uniform * 1.8)))
        p10.legend(pos="top-left", ncol=1, frame=True, bg="#FFFFFF", alpha=0.88, size=0.025)
    else:
        p10.set_y_axis(range=(0.0, 1.0))
        p10.legend(pos="none")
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

    # Panel (1, 1): Boost gamma ladder (with traces) OR hemisphere mass asymmetry (without traces)
    if traces is not None:
        p11.set_title("Frame Boost Ladder")
        boost_frames: tuple[str, ...] = ("CM", "S", "X2a", "X2b")
        if len(traces) > 0:
            first = traces[0]
            avail_names: list[str] | None = None
            if hasattr(first, "node_names") and callable(first.node_names):
                avail_names = list(first.node_names())
            elif hasattr(first, "frame_names") and callable(first.frame_names):
                avail_names = list(first.frame_names())
            if avail_names is not None:
                present = tuple(f for f in boost_frames if f in avail_names)
                if present:
                    boost_frames = present
                else:
                    non_lab = [f for f in avail_names if f.upper() != "LAB"]
                    boost_frames = tuple(non_lab[:4])
        _populate_boost_ladder(p11, traces, frames=boost_frames, bins=b_boost, compact=True)
    else:
        if _has_field(src, "m_x2a") and _has_field(src, "m_x2b"):
            ma, mb = _extract_valid_pair(src, "m_x2a", "m_x2b")
            asym_x_title = "(M_{X2a} #minus M_{X2b}) / (M_{X2a} + M_{X2b})"
        elif _has_field(src, "m_pa") and _has_field(src, "m_pb"):
            ma, mb = _extract_valid_pair(src, "m_pa", "m_pb")
            asym_x_title = "(M_{Pa} #minus M_{Pb}) / (M_{Pa} + M_{Pb})"
        else:
            ma = np.empty(0, dtype=np.float64)
            mb = np.empty(0, dtype=np.float64)
            asym_x_title = "Hemisphere mass asymmetry"

        denom = ma + mb
        pos = denom > 0.0
        asym = (ma[pos] - mb[pos]) / denom[pos] if np.any(pos) else np.empty(0, dtype=np.float64)

        p11.set_title("Hemisphere Mass Asymmetry")
        a_edges, eff_a_range = _resolve_1d_edges(
            b_asym,
            None if _is_edge_sequence(b_asym) else (-1.0, 1.0),
            default_range=(-1.0, 1.0),
            bins_name="bins['asymmetry']",
        )
        p11.set_x_axis(title=asym_x_title, range=eff_a_range, label_size=0.028)
        p11.set_y_axis(title="Fraction of events / bin")
        p11.set_grid(x=True, y=True, style="dotted")
        p11.add_vline(0.0, color="#BD1F01", style="dashed", width=1.5, zorder=7.0)
        p11.legend(pos="none")

        if len(asym) > 0:
            frac, n_u, n_o = _fraction_hist(asym, a_edges, clip=True)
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
            p11.set_y_axis(range=(0.0, max(max_y * 1.46, 0.1)))
            q25, q50, q75 = np.percentile(asym, [25.0, 50.0, 75.0])
            asym_lines = [f"med = {q50:+.3f}", f"IQR = {q75 - q25:.3f}"]
            uo_note = _format_under_over_note(n_u, n_o, compact=True)
            if uo_note is not None:
                asym_lines.append(uo_note)
            corner = _choose_quiet_corner(frac, a_edges)
            p11.add_annotation(
                "\n".join(asym_lines),
                0.04 if corner == "top-left" else 0.96,
                0.94,
                coords="axes",
                align=corner,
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


# ---------------------------------------------------------------------------
# Static Decay Tree & Jigsaw Schematic (`tree_diagram`)
# ---------------------------------------------------------------------------

_TREE_FRAME_STYLES: dict[str, dict[str, Any]] = {
    "Lab": {
        "label": "Lab frame",
        "fill": "#1E293B",
        "border": "#0F172A",
        "text": "#FFFFFF",
        "edge_style": "solid",
        "edge_width": 2.0,
    },
    "Decay": {
        "label": "Decay frame",
        "fill": "#E8F1FA",
        "border": "#2563EB",
        "text": "#0F294A",
        "edge_style": "solid",
        "edge_width": 1.9,
    },
    "SelfAssembling": {
        "label": "Self-assembling (dashed)",
        "fill": "#FEF3C7",
        "border": "#D97706",
        "text": "#78350F",
        "edge_style": "dashed",
        "edge_width": 1.9,
    },
    "Visible": {
        "label": "Visible leaf",
        "fill": "#DCFCE7",
        "border": "#15803D",
        "text": "#14532D",
        "edge_style": "solid",
        "edge_width": 1.9,
    },
    "Invisible": {
        "label": "Invisible leaf (dashed)",
        "fill": "#F3E8FF",
        "border": "#7E22CE",
        "text": "#4C1D95",
        "edge_style": "dashed",
        "edge_width": 1.9,
    },
}

_COMB_GROUP_PALETTE: tuple[tuple[str, str, str], ...] = (
    ("#CCFBF1", "#0F766E", "#134E4A"),  # teal
    ("#DBEAFE", "#1D4ED8", "#1E3A8A"),  # royal blue
    ("#FFEDD5", "#C2410C", "#7C2D12"),  # burnt orange
    ("#FCE7F3", "#BE185D", "#831843"),  # magenta
    ("#ECFCCB", "#4D7C0F", "#365314"),  # olive
)

_INV_GROUP_PALETTE: tuple[tuple[str, str, str], ...] = (
    ("#F3E8FF", "#7E22CE", "#581C87"),  # purple
    ("#E0E7FF", "#4338CA", "#312E81"),  # indigo
    ("#FAE8FF", "#A21CAF", "#701A75"),  # plum
)

# Only subscript canonical RJR patterns (letter + digits like X2a/D0, or known
# hemisphere prefixes like Va/Vb, Ja/Jb, La/Lb, sJa/sLb, Ia/Ib, Pa/Pb, Xa/Xb, Sa/Sb)
# so ordinary 2-letter particle/frame names like "Mu", "El", "Nu", "CM" stay untouched.
_CANONICAL_DIGIT_SUB_RE = re.compile(r"^(s?[A-Z])(\d+[a-z]?)$")
_CANONICAL_HEMI_SUB_RE = re.compile(r"^(s?[VJL]|[VJLIPXSDWZ])([ab])$")


def _extract_topology_dict(tree: Any) -> dict[str, Any]:
    """Extract a static topology dict from ``LabTree``, ``TreeBuilder``, or a mapping."""
    if isinstance(tree, Mapping):
        if "frames" not in tree or "lab_frame" not in tree:
            raise ValueError("Topology mapping must contain 'lab_frame' and 'frames' keys")
        return dict(tree)
    if hasattr(tree, "topology") and callable(tree.topology):
        return dict(tree.topology())
    if hasattr(tree, "build") and callable(tree.build):
        built = tree.build()
        if hasattr(built, "topology") and callable(built.topology):
            return dict(built.topology())
    raise TypeError(
        "tree_diagram expects a hep_rjr.LabTree, hep_rjr.TreeBuilder, or LabTree.topology() dict "
        f"(got {type(tree).__name__})"
    )


def _format_frame_tlatex(name: str, *, max_chars: int = 16) -> str:
    """Format canonical short RJR frame names with TLatex subscripts, keeping arbitrary names safe."""
    raw = str(name)
    if len(raw) > max_chars:
        return _truncate_label(raw, max_chars=max_chars)
    if any(ch in raw for ch in ("_", "{", "}", "#", "^", " ")):
        return raw
    m = _CANONICAL_DIGIT_SUB_RE.match(raw)
    if m is not None:
        return f"{m.group(1)}_{{{m.group(2)}}}"
    m = _CANONICAL_HEMI_SUB_RE.match(raw)
    if m is not None:
        return f"{m.group(1)}_{{{m.group(2)}}}"
    return raw


def _rounded_rect_polygon(
    cx: float,
    cy: float,
    hw: float,
    hh: float,
    rx: float,
    ry: float,
    *,
    n_arc: int = 6,
) -> list[list[float]]:
    """Generate polygon vertices for an aspect-corrected rounded rectangle in data coordinates."""
    rx_c = min(max(rx, 0.0), hw * 0.48)
    ry_c = min(max(ry, 0.0), hh * 0.48)
    corners = (
        (cx + hw - rx_c, cy + hh - ry_c, 0.0, 0.5 * math.pi),
        (cx - hw + rx_c, cy + hh - ry_c, 0.5 * math.pi, math.pi),
        (cx - hw + rx_c, cy - hh + ry_c, math.pi, 1.5 * math.pi),
        (cx + hw - rx_c, cy - hh + ry_c, 1.5 * math.pi, 2.0 * math.pi),
    )
    pts: list[list[float]] = []
    for ox, oy, a0, a1 in corners:
        for k in range(n_arc + 1):
            ang = a0 + (a1 - a0) * (k / n_arc)
            pts.append([ox + rx_c * math.cos(ang), oy + ry_c * math.sin(ang)])
    return pts


def _layout_topology_tree(
    frames_by_id: dict[int, dict[str, Any]],
    lab_id: int,
) -> tuple[dict[int, int], dict[int, float], int, int]:
    """Compute depth and overlap-free horizontal slot positions for every reachable frame."""
    depths: dict[int, int] = {}
    children_map: dict[int, list[int]] = {}
    order_visited: set[int] = set()

    def _dfs_depth(fid: int, d: int) -> None:
        if fid in order_visited or fid not in frames_by_id:
            return
        order_visited.add(fid)
        depths[fid] = d
        ch = [int(c) for c in frames_by_id[fid].get("children", ()) if int(c) in frames_by_id and int(c) not in order_visited]
        children_map[fid] = ch
        for cid in ch:
            _dfs_depth(cid, d + 1)

    _dfs_depth(lab_id, 0)

    leaf_slots: dict[int, float] = {}
    leaf_counter = [0]

    def _assign_x(fid: int) -> float:
        ch = children_map.get(fid, [])
        if not ch:
            slot = float(leaf_counter[0])
            leaf_counter[0] += 1
            leaf_slots[fid] = slot
            return slot
        xs = [_assign_x(cid) for cid in ch]
        pos = 0.5 * (min(xs) + max(xs))
        leaf_slots[fid] = pos
        return pos

    _assign_x(lab_id)
    n_leaves = max(1, leaf_counter[0])
    max_depth = max(depths.values()) if depths else 0
    return depths, leaf_slots, n_leaves, max_depth


def _format_jigsaw_kind(kind: str, transverse: bool) -> str:
    short_map = {
        "SetMassInv": "SetMassInv",
        "SetRapidityInv": "SetRapidityInv",
        "MinMassesSqInv": "MinMassesSqInv",
        "ContraBoostInv": "ContraBoostInv",
        "CombinedCBInv": "CombinedCBInv",
        "MinMassesSqComb": "MinMassesSqComb",
        "MinMassesComb": "MinMassesComb",
    }
    base = short_map.get(kind, str(kind))
    return f"{base} (T)" if transverse else base


def _format_constraint_short(min_el: int, exclusive: bool) -> str:
    if exclusive:
        return f"= {min_el}"
    return f"#geq {min_el}"


def _build_tree_sidebar_notes(
    topo: Mapping[str, Any],
    frames_by_id: dict[int, dict[str, Any]],
    groups_by_id: dict[int, dict[str, Any]],
    jigsaws_by_id: dict[int, dict[str, Any]],
    *,
    show_groups: bool,
    show_jigsaws: bool,
    show_constraints: bool,
) -> tuple[str | None, str | None, int]:
    """Build formatted TLatex sidebar note strings for Groups and Jigsaw Schedule."""
    groups_note: str | None = None
    jigsaws_note: str | None = None
    est_lines = 0

    groups_list = list(topo.get("groups", ()))
    jigsaws_list = list(topo.get("jigsaws", ()))

    if show_groups and groups_list:
        lines: list[str] = ["#bf{Groups & Constraints}"]
        compact_groups = len(groups_list) > 6
        for g in groups_list:
            gname = _truncate_label(str(g.get("name", f"G{g.get('id', '')}")), max_chars=24)
            gkind = str(g.get("kind", ""))
            tag = "Comb" if gkind == "Combinatoric" else "Inv"
            fids = [int(x) for x in g.get("frames", ())]
            constraints = list(g.get("constraints", ()))
            members: list[str] = []
            for idx, fid in enumerate(fids):
                f = frames_by_id.get(fid)
                if f is None:
                    continue
                fn = _truncate_label(str(f.get("name", fid)), max_chars=14)
                if show_constraints and gkind == "Combinatoric" and idx < len(constraints):
                    c = constraints[idx]
                    c_str = _format_constraint_short(int(c.get("min_elements", 0)), bool(c.get("exclusive", False)))
                    members.append(f"{fn} ({c_str})")
                elif show_constraints and gkind == "Invisible":
                    mm = float(f.get("min_mass", 0.0))
                    if mm > 0.0:
                        members.append(f"{fn} (m#geq{mm:g})")
                    elif mm < 0.0:
                        members.append(f"{fn} (m<0)")
                    else:
                        members.append(fn)
                else:
                    members.append(fn)
            if len(members) > 6:
                member_txt = ", ".join(members[:5]) + f", ... (+{len(members) - 5})"
            else:
                member_txt = ", ".join(members) if members else "(empty)"
            if compact_groups:
                lines.append(f"#bf{{{gname}}} [{tag}]: {member_txt}")
            else:
                lines.append(f"#bf{{{gname}}} [{tag}]")
                lines.append(f"   {member_txt}")
        groups_note = "\n".join(lines)
        est_lines += sum(max(1, math.ceil(len(ln) / 34.0)) for ln in lines) + 2

    if show_jigsaws and jigsaws_list:
        j_lines: list[str] = ["#bf{Jigsaw Execution Schedule}"]
        exec_order = [int(j) for j in topo.get("execution_order", ())]
        if not exec_order:
            exec_order = [int(j["id"]) for j in jigsaws_list]

        compact_j = len(jigsaws_list) > 8
        seen_top: set[int] = set()

        def _fmt_slots(slots: Sequence[Sequence[int]]) -> str:
            parts: list[str] = []
            for slot in slots:
                names = [
                    _truncate_label(str(frames_by_id[int(fid)]["name"]), max_chars=12)
                    for fid in slot
                    if int(fid) in frames_by_id
                ]
                if len(names) > 3:
                    parts.append("{" + ", ".join(names[:2]) + f", +{len(names) - 2}" + "}")
                elif names:
                    parts.append("{" + ", ".join(names) + "}")
            return " | ".join(parts)

        def _emit_jigsaw(jid: int, depth: int, step_num: int | None, path_seen: set[int]) -> None:
            if jid not in jigsaws_by_id or jid in path_seen:
                return
            seen_top.add(jid)
            j = jigsaws_by_id[jid]
            jname = _truncate_label(str(j.get("name", f"J{jid}")), max_chars=22)
            jkind = _format_jigsaw_kind(str(j.get("kind", "")), bool(j.get("transverse", False)))
            g_id = j.get("group")
            g_name = (
                _truncate_label(str(groups_by_id[int(g_id)]["name"]), max_chars=14)
                if g_id is not None and int(g_id) in groups_by_id
                else ""
            )
            indent = "  " * min(depth, 4)
            if step_num is not None:
                j_lines.append(f"#bf{{{step_num}. {jname}}}  [{g_name}]" if g_name else f"#bf{{{step_num}. {jname}}}")
            else:
                j_lines.append(f"{indent}#rightarrow {jname}  [{g_name}]" if g_name else f"{indent}#rightarrow {jname}")

            c_slots = j.get("child_frames", ())
            split_txt = _fmt_slots(c_slots) if len(c_slots) >= 2 else ""
            if not compact_j:
                detail = f"{indent}   {jkind}"
                if split_txt:
                    detail += f": {split_txt}"
                j_lines.append(detail)
            else:
                j_lines[-1] += f" ({jkind})"

            next_seen = path_seen | {jid}
            for nested_id in j.get("execute_jigsaws", ()):
                _emit_jigsaw(int(nested_id), depth + 1, None, next_seen)

        for idx, jid in enumerate(exec_order, start=1):
            _emit_jigsaw(jid, 0, idx, set())

        # Mention any remaining registered jigsaws not reachable via execution_order.
        unscheduled = [int(j["id"]) for j in jigsaws_list if int(j["id"]) not in seen_top]
        if unscheduled:
            j_lines.append(f"Other registered: {len(unscheduled)}")

        if len(j_lines) > 26:
            j_lines = j_lines[:25] + [f"... (+{len(j_lines) - 25} more lines)"]

        jigsaws_note = "\n".join(j_lines)
        est_lines += sum(max(1, math.ceil(len(ln) / 34.0)) for ln in j_lines) + 2

    return groups_note, jigsaws_note, est_lines


def tree_diagram(
    tree: Any,
    *,
    show_groups: bool = True,
    show_jigsaws: bool = True,
    show_constraints: bool = True,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Render a static decay-tree, group-membership, and jigsaw-schedule schematic.

    Inspired by ``RestFrames::TreePlot`` and powered by ``hep-fig`` v1.0+, this
    diagnostic visualizes the frame hierarchy (color-coded by ``Lab``, ``Decay``,
    ``SelfAssembling``, ``Visible``, and ``Invisible``), attaches group-membership
    and multiplicity/mass-constraint badges to terminal frames, and summarizes the
    exact nested jigsaw execution schedule in a clean right sidebar.

    Parameters
    ----------
    tree:
        A :class:`hep_rjr.LabTree` (e.g. ``LabTree.jets_leps_isr()``), an unbuilt
        :class:`hep_rjr.TreeBuilder`, or a dictionary returned by ``tree.topology()``.
    show_groups:
        Attach color-coded group badges beneath grouped frames and include the
        ``Groups & Constraints`` sidebar card.
    show_jigsaws:
        Include the ``Jigsaw Execution Schedule`` sidebar card detailing top-level
        and nested combinatoric/invisible jigsaw execution.
    show_constraints:
        Display combinatoric multiplicity constraints (``>= 1``, ``= 2``) and
        non-zero invisible minimum masses on badges and sidebar entries.
    experiment, status, lumi, title:
        Optional figure metadata and title.
    out, dpi:
        Optional output path (``.png``, ``.pdf``, ``.svg``) and raster DPI.
    """
    hf = _import_hep_fig()
    topo = _extract_topology_dict(tree)
    raw_frames = list(topo.get("frames", ()))
    if not raw_frames:
        raise ValueError("Tree topology contains no frames")

    frames_by_id: dict[int, dict[str, Any]] = {int(f["id"]): dict(f) for f in raw_frames}
    groups_by_id: dict[int, dict[str, Any]] = {int(g["id"]): dict(g) for g in topo.get("groups", ())}
    jigsaws_by_id: dict[int, dict[str, Any]] = {int(j["id"]): dict(j) for j in topo.get("jigsaws", ())}

    lab_id = int(topo["lab_frame"])
    if lab_id not in frames_by_id:
        raise ValueError(f"lab_frame {lab_id} not found in topology frames")

    depths, leaf_slots, n_leaves, max_depth = _layout_topology_tree(frames_by_id, lab_id)
    n_levels = max_depth + 1

    # Assign distinct visual accents per group.
    group_colors: dict[int, tuple[str, str, str]] = {}
    comb_idx = 0
    inv_idx = 0
    for gid, g in sorted(groups_by_id.items()):
        if str(g.get("kind", "")) == "Invisible":
            group_colors[gid] = _INV_GROUP_PALETTE[inv_idx % len(_INV_GROUP_PALETTE)]
            inv_idx += 1
        else:
            group_colors[gid] = _COMB_GROUP_PALETTE[comb_idx % len(_COMB_GROUP_PALETTE)]
            comb_idx += 1

    # Lookup per-frame combinatoric constraints.
    frame_constraints: dict[int, tuple[int, bool]] = {}
    for g in groups_by_id.values():
        if str(g.get("kind", "")) == "Combinatoric":
            for fid, c in zip(g.get("frames", ()), g.get("constraints", ())):
                frame_constraints[int(fid)] = (int(c.get("min_elements", 0)), bool(c.get("exclusive", False)))

    # Build sidebar notes early so figure height accommodates deep trees AND long schedules.
    present_kinds = [
        k for k in ("Lab", "Decay", "SelfAssembling", "Visible", "Invisible")
        if any(str(frames_by_id[fid].get("kind", "")) == k for fid in depths)
    ]
    groups_note, jigsaws_note, est_note_lines = _build_tree_sidebar_notes(
        topo,
        frames_by_id,
        groups_by_id,
        jigsaws_by_id,
        show_groups=show_groups,
        show_jigsaws=show_jigsaws,
        show_constraints=show_constraints,
    )
    summary_note: str | None = None
    if groups_note is None and jigsaws_note is None:
        summary_note = (
            f"#bf{{Topology Summary}}\n"
            f"Frames: {len(depths)} (depth {max_depth})\n"
            f"Groups: {len(groups_by_id)}  |  Jigsaws: {len(jigsaws_by_id)}"
        )
        est_note_lines += 4

    # Dynamic canvas sizing so wide/deep/jigsaw-heavy trees stay crisp and unclipped.
    sidebar_frac = 0.31 if n_leaves <= 8 else (0.28 if n_leaves <= 12 else 0.25)
    tree_w_px = min(1420.0, max(680.0, 122.0 * n_leaves + 90.0))
    total_w = min(1850.0, tree_w_px / (1.0 - sidebar_frac))
    note_size = 0.022 if est_note_lines <= 18 else (0.019 if est_note_lines <= 26 else 0.017)
    est_sidebar_h = (36.0 + 23.0 * len(present_kinds)) + (est_note_lines * (note_size * 680.0 * 1.48) + 84.0)
    tree_h_px = max(560.0, 118.0 * n_levels + 110.0)
    total_h = min(1550.0, max(tree_h_px, est_sidebar_h + 70.0))

    eff_title = title if title is not None else f"RJR Decay Tree ({len(depths)} frames, {len(jigsaws_by_id)} jigsaws)"
    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        suptitle=eff_title,
        width=total_w,
        height=total_h,
        grid_header=True,
    )

    y_cats = ["Lab" if d == 0 else f"Depth {d}" for d in range(max_depth, -1, -1)]
    panel = fig.panel(
        id="tree_diagram",
        x_range=(0.0, 1.0),
        y_range=(0.0, 1.0),
        categories=[""],
        show_x_labels=False,
        y_categories=y_cats,
    )
    panel.set_grid(x=False, y=False)
    panel.legend(pos="none")

    # Subtle alternating depth guide stripes to aid visual reading of wide trees.
    row_h = 1.0 / n_levels
    for d in range(n_levels):
        if d % 2 == 1:
            yb = (max_depth - d) * row_h
            yt = yb + row_h
            panel.add_hspan(yb, yt, color="#F8FAFC", alpha=0.85, zorder=0.2)

    # Convert slots -> data coordinates inside [x_pad, 1 - x_pad].
    x_pad = max(0.045, min(0.14, 0.5 / max(n_leaves, 1)))
    avail_x = max(1.0 - 2.0 * x_pad, 0.2)
    coords: dict[int, tuple[float, float]] = {}
    depth_xs: dict[int, list[float]] = {}
    for fid, d in depths.items():
        if n_leaves == 1:
            cx = 0.5
        else:
            cx = x_pad + ((leaf_slots[fid] + 0.5) / n_leaves) * avail_x
        cy = (max_depth - d) * row_h + 0.58 * row_h
        coords[fid] = (cx, cy)
        depth_xs.setdefault(d, []).append(cx)

    # Compute guaranteed non-overlapping node box dimensions independently per depth level
    # so upper levels with wide spacing aren't artificially squeezed by dense leaf layers.
    est_panel_w = total_w * (1.0 - sidebar_frac) * 0.84
    est_panel_h = total_h * 0.84
    base_min_dx = avail_x / max(n_leaves, 1)
    hw_by_depth: dict[int, float] = {}
    hh_by_depth: dict[int, float] = {}
    min_dx_by_depth: dict[int, float] = {}
    for d in range(n_levels):
        xs = sorted(depth_xs.get(d, []))
        if len(xs) >= 2:
            d_min_dx = min(xs[i + 1] - xs[i] for i in range(len(xs) - 1))
        else:
            d_min_dx = max(base_min_dx, 0.24)
        min_dx_by_depth[d] = d_min_dx
        hw_d = min(0.088, max(0.022, 0.41 * d_min_dx))
        # Cap height relative to pixel width so dense 16-leaf nodes stay tidy rectangles.
        box_w_px_d = 2.0 * hw_d * est_panel_w
        max_hh_from_aspect = (0.78 * box_w_px_d) / max(2.0 * est_panel_h, 100.0)
        hh_d = min(0.050, max(0.020, min(0.22 * row_h, max_hh_from_aspect)))
        hw_by_depth[d] = hw_d
        hh_by_depth[d] = hh_d

    rx_box = 7.0 / max(est_panel_w, 100.0)
    ry_box = 7.0 / max(est_panel_h, 100.0)

    # 1. Orthogonal bus-style parent -> child connectors (zero crossing even at high fan-out).
    edge_col = "#475569"
    arrow_gap = 2.0 / max(est_panel_h, 100.0)
    for fid, d in depths.items():
        ch = [int(c) for c in frames_by_id[fid].get("children", ()) if int(c) in coords]
        if not ch:
            continue
        px, py = coords[fid]
        py_bot = py - hh_by_depth[d]
        if len(ch) == 1:
            cid = ch[0]
            cx, cy = coords[cid]
            panel.add_arrow(
                px,
                py_bot,
                cx,
                cy + hh_by_depth[depths[cid]] + arrow_gap,
                coords="data",
                color=edge_col,
                width=1.6,
                zorder=5.0,
            )
        else:
            c_info = [(cid, coords[cid][0], coords[cid][1], hh_by_depth[depths[cid]]) for cid in ch]
            max_child_top = max(cy + chh for _, _, cy, chh in c_info)
            y_bus = py_bot - 0.42 * max(py_bot - max_child_top, 0.02)
            cxs = [cx for _, cx, _, _ in c_info]
            # Parent stem down to bus
            panel.add_curve(
                [px, px],
                [py_bot, y_bus],
                color=edge_col,
                width=1.6,
                round=False,
                zorder=4.5,
            )
            # Horizontal distribution bar spanning parent & children
            panel.add_curve(
                [min(min(cxs), px), max(max(cxs), px)],
                [y_bus, y_bus],
                color=edge_col,
                width=1.6,
                round=False,
                zorder=4.5,
            )
            # Vertical downward arrows into every child top border
            for _, cx, cy, chh in c_info:
                panel.add_arrow(
                    cx,
                    y_bus,
                    cx,
                    cy + chh + arrow_gap,
                    coords="data",
                    color=edge_col,
                    width=1.6,
                    zorder=5.0,
                )

    # 2. Frame nodes + optional group membership pills.
    pill_hh = min(0.021, 0.10 * row_h)
    pill_gap = 0.030 * row_h
    rx_pill = 5.0 / max(est_panel_w, 100.0)
    ry_pill = 5.0 / max(est_panel_h, 100.0)

    for fid, (cx, cy) in coords.items():
        d = depths[fid]
        hw = hw_by_depth[d]
        hh = hh_by_depth[d]
        d_min_dx = min_dx_by_depth[d]
        box_w_px = 2.0 * hw * est_panel_w
        box_h_px = 2.0 * hh * est_panel_h

        f = frames_by_id[fid]
        kind = str(f.get("kind", "Decay"))
        st = _TREE_FRAME_STYLES.get(kind, _TREE_FRAME_STYLES["Decay"])
        poly = _rounded_rect_polygon(cx, cy, hw, hh, rx_box, ry_box)
        panel.add_band(
            polygon=poly,
            color=st["fill"],
            alpha=0.98,
            edge_color=st["border"],
            edge_style=st["edge_style"],
            edge_width=st["edge_width"],
            zorder=9.0,
        )
        raw_name = str(f.get("name", f"F{fid}"))
        max_node_chars = max(6, int(box_w_px / 5.2))
        disp_name = _format_frame_tlatex(raw_name, max_chars=max_node_chars)
        base_node_font = min(0.031, max(0.015, (box_h_px * 0.44) / max(total_h, 400.0)))
        vis_len = max(2, len(disp_name.replace("_{", "").replace("}", "")))
        width_fit_font = (box_w_px * 0.80) / max(vis_len * 0.56 * total_h, 1.0)
        node_font = max(0.012, min(base_node_font, width_fit_font))
        panel.add_annotation(
            f"#bf{{{disp_name}}}",
            cx,
            cy,
            coords="data",
            align="center",
            color=st["text"],
            size=node_font,
            clip=True,
            zorder=11.0,
        )

        # Group badge pill attached beneath grouped terminal frames.
        gid_raw = f.get("group")
        if show_groups and gid_raw is not None and int(gid_raw) in groups_by_id:
            gid = int(gid_raw)
            g = groups_by_id[gid]
            g_fill, g_border, g_text = group_colors[gid]
            gname = str(g.get("name", f"G{gid}"))
            pill_hw = min(hw * 1.06, 0.44 * d_min_dx)
            pill_w_px = 2.0 * pill_hw * est_panel_w
            badge_txt = gname
            if show_constraints:
                if str(g.get("kind", "")) == "Combinatoric" and fid in frame_constraints:
                    min_el, excl = frame_constraints[fid]
                    c_str = f"={min_el}" if excl else f"#geq{min_el}"
                    badge_txt = f"{gname} ({c_str})" if pill_w_px >= 90.0 else f"{gname}:{c_str}"
                elif str(g.get("kind", "")) == "Invisible":
                    mm = float(f.get("min_mass", 0.0))
                    if mm > 0.0:
                        badge_txt = f"{gname} (m#geq{mm:g})" if pill_w_px >= 100.0 else f"{gname}"
                    elif mm < 0.0:
                        badge_txt = f"{gname} (m<0)" if pill_w_px >= 95.0 else f"{gname}"

            max_pill_chars = max(6, int(pill_w_px / 5.4))
            badge_disp = _truncate_label(badge_txt, max_chars=max_pill_chars)
            pill_cy = (cy - hh) - pill_gap - pill_hh
            pill_poly = _rounded_rect_polygon(cx, pill_cy, pill_hw, pill_hh, rx_pill, ry_pill)
            panel.add_band(
                polygon=pill_poly,
                color=g_fill,
                alpha=0.98,
                edge_color=g_border,
                edge_style="solid",
                edge_width=1.2,
                zorder=9.5,
            )
            pill_plain_len = max(3, len(badge_disp.replace("#geq", ">=")))
            pill_font = max(
                0.010,
                min(
                    0.019,
                    (pill_w_px * 0.86) / max(pill_plain_len * 0.54 * total_h, 1.0),
                    (2.0 * pill_hh * est_panel_h * 0.64) / max(total_h, 400.0),
                ),
            )
            panel.add_annotation(
                badge_disp,
                cx,
                pill_cy,
                coords="data",
                align="center",
                color=g_text,
                size=pill_font,
                clip=True,
                zorder=11.5,
            )

    # 3. Right Sidebar: Frame Key + Groups & Constraints + Jigsaw Execution Schedule.
    sb = fig.sidebar_right(width_frac=sidebar_frac)
    key_entries = [
        {
            "label": _TREE_FRAME_STYLES[k]["label"],
            "fill": _TREE_FRAME_STYLES[k]["fill"],
            "fill_alpha": 1.0,
            "fill_edge": _TREE_FRAME_STYLES[k]["border"],
            "fill_edge_width": 1.6,
        }
        for k in present_kinds
    ]
    sb.add_style_key(
        title="Frame Types",
        entries=key_entries,
        frame=True,
        bg="#F8FAFC",
        alpha=1.0,
        size=0.022 if total_h <= 850.0 else 0.019,
    )
    if groups_note is not None:
        sb.add_note(
            groups_note,
            bg="#F8FAFC",
            border="#CBD5E1",
            rx=6.0,
            size=note_size,
        )
    if jigsaws_note is not None:
        sb.add_note(
            jigsaws_note,
            bg="#F8FAFC",
            border="#CBD5E1",
            rx=6.0,
            size=note_size,
        )
    if summary_note is not None:
        sb.add_note(
            summary_note,
            bg="#F8FAFC",
            border="#CBD5E1",
            rx=6.0,
            size=note_size,
        )

    return _maybe_save(fig, out, dpi)


# ---------------------------------------------------------------------------
# Truth-vs-Reco Diagnostic Plot Builders (`resolution_profile`, `combinatoric_efficiency`)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)`` in pure Python."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(q: float, a: float, b: float) -> float:
    """Inverse of ``I_x(a, b)`` for ``q in [0, 1]`` via monotonic bisection."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15:
            break
    return 0.5 * (lo + hi)


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF ``Phi^{-1}(p)`` for ``p in (0, 1)`` via bisection."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def _cdf(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z * inv_sqrt2))

    lo, hi = -8.0, 8.0
    while _cdf(lo) > p:
        lo *= 2.0
    while _cdf(hi) < p:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15:
            break
    return 0.5 * (lo + hi)


def _binomial_interval(
    k: int,
    n: int,
    *,
    confidence: float = 0.6826894921370859,
    method: str = "clopper-pearson",
) -> tuple[float, float]:
    """Compute exact Clopper-Pearson or Wilson binomial confidence interval ``(lo, hi)``."""
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(int(k), int(n)))
    alpha = 1.0 - confidence
    if method == "clopper-pearson":
        if k == 0:
            lo = 0.0
        elif k == n:
            lo = (0.5 * alpha) ** (1.0 / n)
        else:
            lo = _beta_ppf(0.5 * alpha, float(k), float(n - k + 1))
        if k == n:
            hi = 1.0
        elif k == 0:
            hi = 1.0 - (0.5 * alpha) ** (1.0 / n)
        else:
            hi = _beta_ppf(1.0 - 0.5 * alpha, float(k + 1), float(n - k))
        return (max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi)))
    if method == "wilson":
        z = _norm_ppf(1.0 - 0.5 * alpha)
        z2 = z * z
        p = k / n
        denom = 1.0 + z2 / n
        center = (p + 0.5 * z2 / n) / denom
        half = (z * math.sqrt((p * (1.0 - p) + 0.25 * z2 / n) / n)) / denom
        return (max(0.0, center - half), min(1.0, center + half))
    raise ValueError(f"Unknown binomial interval method {method!r}")


def _to_1d_binary_mask(arr: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert a boolean or 0/1 array to ``(mask_bool, finite_mask)`` validating binary values."""
    if _is_arrow_array(arr):
        raw_np = np.asarray(arr.to_numpy(zero_copy_only=False)).ravel()
    elif _is_awkward_array(arr):
        try:
            import awkward as ak  # type: ignore[import-not-found]

            raw_np = ak.to_numpy(arr, allow_missing=True)
            if np.ma.isMaskedArray(raw_np):
                fin = ~np.ma.getmaskarray(raw_np).ravel()
                vals = np.asarray(raw_np.data).ravel()
                if vals.dtype == np.bool_:
                    return vals.astype(np.bool_), fin
                vals_f = vals.astype(np.float64)
                fin = fin & np.isfinite(vals_f)
                valid_vals = vals_f[fin]
                if not np.all((valid_vals == 0.0) | (valid_vals == 1.0)):
                    raise ValueError("correct_mask must contain boolean or binary (0/1) values")
                return (vals_f != 0.0), fin
            raw_np = np.asarray(raw_np).ravel()
        except ValueError:
            raise
        except Exception:
            raw_np = np.asarray(arr).ravel()
    elif np.ma.isMaskedArray(arr):
        fin = ~np.ma.getmaskarray(arr).ravel()
        vals = np.asarray(arr.data).ravel()
        if vals.dtype == np.bool_:
            return vals.astype(np.bool_), fin
        vals_f = vals.astype(np.float64)
        fin = fin & np.isfinite(vals_f)
        valid_vals = vals_f[fin]
        if not np.all((valid_vals == 0.0) | (valid_vals == 1.0)):
            raise ValueError("correct_mask must contain boolean or binary (0/1) values")
        return (vals_f != 0.0), fin
    else:
        raw_np = np.asarray(arr).ravel()

    if raw_np.dtype == np.bool_:
        return raw_np, np.ones(len(raw_np), dtype=np.bool_)
    vals_f = raw_np.astype(np.float64)
    fin = np.isfinite(vals_f)
    valid_vals = vals_f[fin]
    if not np.all((valid_vals == 0.0) | (valid_vals == 1.0)):
        raise ValueError("correct_mask must contain boolean or binary (0/1) values")
    return (vals_f != 0.0), fin


def resolution_profile(
    reco: Any,
    truth: Any,
    *,
    x: Any | None = None,
    x_label: str = "Truth observable",
    var_label: str = "Observable",
    mode: str = "relative",
    bins: int | Sequence[float] = 20,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    show_iqr: bool = True,
    show_68: bool = True,
    min_bin_count: int = 3,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Plot reconstructed-vs-truth bias (median) and resolution (IQR / 68% interval).

    When ``x`` is ``None``, draws a 1D fraction-of-events histogram of the residual
    ``(reco - truth) / truth`` (``mode="relative"``) or ``reco - truth``
    (``mode="residual"``) with shaded IQR / 68% intervals, median line, and summary
    statistics.  When ``x`` is provided (e.g. truth ``p_T^{ISR}`` or resonance mass),
    profiles the per-bin median (bias), 25–75% IQR band, and 16–84% (68%) resolution
    band as a function of ``x`` without truncating residuals to ``y_range``.

    Parameters
    ----------
    reco, truth:
        Aligned 1D reconstructed and truth observable arrays (NumPy, Awkward,
        PyArrow, or Python sequences).
    x:
        Optional 1D kinematic variable array against which to profile bias and
        resolution.  Omit (``None``) for a 1D residual distribution.
    x_label:
        X-axis label used when profiling against ``x``.
    var_label:
        Display label for the observable (used to construct the residual axis label).
    mode:
        ``"relative"`` for ``(reco - truth) / truth`` (excluding ``truth == 0``) or
        ``"residual"`` for ``reco - truth``.
    bins:
        Positive ``int`` bin count or 1D ``list`` / ``np.ndarray`` of >= 2 finite
        strictly increasing bin edges.
    x_range, y_range:
        Optional explicit ``(lo, hi)`` axis limits.
    show_iqr, show_68:
        Toggle the 25–75% interquartile and 16–84% (68%) resolution bands/spans.
    min_bin_count:
        Minimum events per ``x`` bin required to emit a profile point (default ``3``).
    experiment, status, lumi, title, out, dpi:
        Standard figure metadata and output options.
    """
    hf = _import_hep_fig()
    eff_mode = mode.strip().lower()
    if eff_mode not in ("relative", "residual"):
        raise ValueError(f"mode must be 'relative' or 'residual' (got {mode!r})")
    min_cnt = _validate_bin_count(min_bin_count, name="min_bin_count")

    reco_arr = _to_1d_float(reco)
    truth_arr = _to_1d_float(truth)
    if len(reco_arr) != len(truth_arr):
        raise ValueError(
            f"reco length ({len(reco_arr)}) does not match truth length ({len(truth_arr)})"
        )

    mask = np.isfinite(reco_arr) & np.isfinite(truth_arr)
    x_arr: np.ndarray | None = None
    if x is not None:
        x_arr = _to_1d_float(x)
        if len(x_arr) != len(reco_arr):
            raise ValueError(
                f"x length ({len(x_arr)}) does not match reco length ({len(reco_arr)})"
            )
        mask &= np.isfinite(x_arr)

    n_zero_truth = 0
    if eff_mode == "relative":
        n_zero_truth = int(np.count_nonzero(mask & (truth_arr == 0.0)))
        mask &= truth_arr != 0.0

    r_sel = reco_arr[mask]
    t_sel = truth_arr[mask]
    if eff_mode == "relative":
        with np.errstate(divide="ignore", invalid="ignore"):
            res_raw = (r_sel - t_sel) / t_sel
        res_axis_title = f"({var_label} #minus truth) / truth"
    else:
        res_raw = r_sel - t_sel
        res_axis_title = f"{var_label} #minus truth"

    fin_res = np.isfinite(res_raw)
    res = res_raw[fin_res]
    x_vals = x_arr[mask][fin_res] if x_arr is not None else None

    if y_range is not None:
        eff_y_explicit: tuple[float, float] | None = _validate_range("y_range", y_range)
    else:
        eff_y_explicit = None

    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        width=840.0,
        height=580.0,
    )
    panel = fig.panel(id="resolution_profile", title=title)
    panel.set_grid(x=True, y=True, style="dotted")

    # 1D residual distribution mode (x is None)
    if x_vals is None:
        if x_range is not None or _is_edge_sequence(bins):
            edges, (x_lo, x_hi) = _resolve_1d_edges(
                bins,
                x_range,
                default_range=(-1.0, 1.0),
                log=False,
                bins_name="bins",
                range_name="x_range",
            )
        else:
            def_r = _auto_range(res, lo_pct=1.0, hi_pct=99.0, pad_frac=0.10, fallback=(-1.0, 1.0))
            def_r = (min(def_r[0], -0.05 * max(abs(def_r[1]), 1.0)), max(def_r[1], 0.05 * max(abs(def_r[0]), 1.0)))
            edges, (x_lo, x_hi) = _resolve_1d_edges(
                bins,
                def_r,
                default_range=def_r,
                log=False,
                bins_name="bins",
                range_name="x_range",
            )

        panel.set_x_axis(title=res_axis_title, range=(x_lo, x_hi))
        panel.set_y_axis(title="Fraction of events / bin")

        if len(res) > 0:
            frac, n_under, n_over = _fraction_hist(res, edges, clip=True)
            p16, p25, p50, p75, p84 = np.percentile(
                res,
                [15.865525393145708, 25.0, 50.0, 75.0, 84.1344746068543],
            )
            legend_rows = 1
            if show_68 and len(res) >= 2:
                s_lo = max(x_lo, float(p16))
                s_hi = min(x_hi, float(p84))
                if s_hi > s_lo:
                    panel.add_vspan(
                        s_lo,
                        s_hi,
                        color=_PALETTE[0],
                        alpha=0.12,
                        label="68% interval (16#minus84%)",
                        zorder=1.0,
                    )
                    legend_rows += 1
            if show_iqr and len(res) >= 2:
                s_lo = max(x_lo, float(p25))
                s_hi = min(x_hi, float(p75))
                if s_hi > s_lo:
                    panel.add_vspan(
                        s_lo,
                        s_hi,
                        color=_PALETTE[0],
                        alpha=0.24,
                        label="IQR (25#minus75%)",
                        zorder=1.5,
                    )
                    legend_rows += 1
            if x_lo <= 0.0 <= x_hi:
                panel.add_vline(0.0, color="#444444", style="dashed", width=1.4, zorder=6.0)
            if x_lo <= float(p50) <= x_hi:
                panel.add_vline(float(p50), color="#BD1F01", style="solid", width=2.0, zorder=7.0)

            _add_step_overlay(
                panel,
                frac,
                edges,
                label=f"{_truncate_label(var_label, max_chars=26)} (n={len(res)})",
                color=_PALETTE[0],
                style="solid",
                fill_alpha=0.14,
                line_width=2.1,
                zorder=4.0,
            )

            max_y = float(np.max(frac)) if frac.size > 0 else 0.0
            if eff_y_explicit is not None:
                panel.set_y_axis(range=eff_y_explicit)
            else:
                headroom = _dynamic_headroom(legend_rows, has_left_badge=True)
                panel.set_y_axis(range=(0.0, max(max_y * headroom, 0.1)))

            sigma_68 = 0.5 * float(p84 - p16)
            stats_lines = [
                f"n = {len(res)}",
                f"median = {float(p50):+.4g}",
                f"IQR = {float(p75 - p25):.4g}",
                f"#sigma_{{68}} = {sigma_68:.4g}",
            ]
            if n_zero_truth > 0:
                stats_lines.append(f"Dropped truth=0: {n_zero_truth}")
            uo_note = _format_under_over_note(n_under, n_over, compact=False)
            if uo_note is not None:
                stats_lines.append(uo_note)
            panel.add_annotation(
                "\n".join(stats_lines),
                0.03,
                0.94,
                coords="axes",
                align="top-left",
                color="#222222",
                size=0.026,
                bg="#FFFFFF",
                bg_alpha=0.88,
                border="#CCCCCC",
                rx=4.0,
                zorder=15.0,
            )
            panel.legend(pos="top-right", ncol=1, frame=True, bg="#FFFFFF", alpha=0.88, size=0.026)
        else:
            panel.set_y_axis(range=eff_y_explicit if eff_y_explicit is not None else (0.0, 1.0))
            panel.legend(pos="none")
            panel.add_annotation(
                "No valid reco/truth pairs",
                0.5,
                0.5,
                coords="axes",
                align="center",
                color="#555555",
                bg="#FFFFFF",
                bg_alpha=0.85,
            )
        return _maybe_save(fig, out, dpi)

    # Profiled mode (bias and resolution bands vs kinematic variable x)
    if x_range is not None or _is_edge_sequence(bins):
        x_edges, (x_lo, x_hi) = _resolve_1d_edges(
            bins,
            x_range,
            default_range=(0.0, 1.0),
            log=False,
            bins_name="bins",
            range_name="x_range",
        )
    else:
        def_x = _auto_range(x_vals, lo_pct=0.0, hi_pct=100.0, pad_frac=0.02, fallback=(0.0, 1.0))
        x_edges, (x_lo, x_hi) = _resolve_1d_edges(
            bins,
            def_x,
            default_range=def_x,
            log=False,
            bins_name="bins",
            range_name="x_range",
        )

    panel.set_x_axis(title=x_label, range=(x_lo, x_hi))
    panel.set_y_axis(title=res_axis_title)

    n_x_under = int(np.count_nonzero(x_vals < x_edges[0]))
    n_x_over = int(np.count_nonzero(x_vals > x_edges[-1]))
    n_bins = len(x_edges) - 1

    # Select ONLY on x (do NOT filter on res / y_range before computing percentiles!).
    px: list[float] = []
    q16: list[float] = []
    q25: list[float] = []
    q50: list[float] = []
    q75: list[float] = []
    q84: list[float] = []
    for i in range(n_bins):
        lo, hi = float(x_edges[i]), float(x_edges[i + 1])
        sel = (x_vals >= lo) & (x_vals <= hi if i == n_bins - 1 else x_vals < hi)
        vals = res[sel]
        if len(vals) >= min_cnt:
            p16, p25, p50, p75, p84 = np.percentile(
                vals,
                [15.865525393145708, 25.0, 50.0, 75.0, 84.1344746068543],
            )
            px.append(0.5 * (lo + hi))
            q16.append(float(p16))
            q25.append(float(p25))
            q50.append(float(p50))
            q75.append(float(p75))
            q84.append(float(p84))

    if eff_y_explicit is not None:
        eff_y_range = eff_y_explicit
    elif px:
        lo_vals = list(q50)
        hi_vals = list(q50)
        if show_iqr:
            lo_vals.extend(q25)
            hi_vals.extend(q75)
        if show_68:
            lo_vals.extend(q16)
            hi_vals.extend(q84)
        y_lo_raw = min(min(lo_vals), 0.0)
        y_hi_raw = max(max(hi_vals), 0.0)
        span = max(y_hi_raw - y_lo_raw, 0.1)
        eff_y_range = (y_lo_raw - 0.18 * span, y_hi_raw + 0.45 * span)
    else:
        eff_y_range = (-1.0, 1.0)

    panel.set_y_axis(range=eff_y_range)
    if eff_y_range[0] <= 0.0 <= eff_y_range[1]:
        panel.add_hline(0.0, color="#444444", style="dashed", width=1.4, zorder=2.0)

    legend_count = 0
    if len(px) >= 2:
        if show_68:
            panel.add_band(
                px,
                q16,
                q84,
                label="68% band (16#minus84%)",
                color=_PALETTE[0],
                alpha=0.18,
                edge_color=_PALETTE[0],
                edge_style="dashed",
                edge_width=0.9,
                zorder=3.0,
            )
            legend_count += 1
        if show_iqr:
            panel.add_band(
                px,
                q25,
                q75,
                label="IQR (25#minus75%)",
                color=_PALETTE[0],
                alpha=0.36,
                edge_color="#1D4ED8",
                edge_style="solid",
                edge_width=1.0,
                zorder=4.0,
            )
            legend_count += 1
    elif len(px) == 1:
        if show_68:
            panel.add_data(
                q50,
                x=px,
                errors_lo=[max(0.0, q50[0] - q16[0])],
                errors_hi=[max(0.0, q84[0] - q50[0])],
                label="68% interval (16#minus84%)",
                color=_PALETTE[0],
                marker="circle",
                marker_size=0.9,
                clip_markers=True,
                zorder=5.0,
            )
            legend_count += 1

    if px:
        panel.add_curve(
            px,
            q50,
            label="Bin median (bias)",
            color="#111111",
            width=2.2,
            marker="circle",
            marker_size=1.1,
            marker_edge="#FFFFFF",
            clip_markers=True,
            zorder=8.0,
        )
        legend_count += 1

        gp16, gp50, gp84 = np.percentile(res, [15.865525393145708, 50.0, 84.1344746068543])
        stats_lines = [
            f"n = {len(res)}",
            f"global med = {float(gp50):+.4g}",
            f"global #sigma_{{68}} = {0.5 * float(gp84 - gp16):.4g}",
        ]
        if n_zero_truth > 0:
            stats_lines.append(f"Dropped truth=0: {n_zero_truth}")
        uo_note = _format_under_over_note(n_x_under, n_x_over, compact=False)
        if uo_note is not None:
            stats_lines.append(f"x {uo_note}")
        panel.add_annotation(
            "\n".join(stats_lines),
            0.03,
            0.94,
            coords="axes",
            align="top-left",
            color="#222222",
            size=0.025,
            bg="#FFFFFF",
            bg_alpha=0.88,
            border="#CCCCCC",
            rx=4.0,
            zorder=15.0,
        )
    else:
        panel.add_annotation(
            "No populated profile bins in range",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )

    if legend_count > 0:
        panel.legend(pos="top-right", ncol=1, frame=True, bg="#FFFFFF", alpha=0.88, size=0.026)
    else:
        panel.legend(pos="none")

    return _maybe_save(fig, out, dpi)


def combinatoric_efficiency(
    correct_mask: Any,
    x: Any,
    *,
    bins: int | Sequence[float] = 16,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] = (0.0, 1.08),
    x_label: str = "Kinematic variable",
    y_label: str = "Combinatoric efficiency",
    interval: str = "clopper-pearson",
    confidence: float = 0.6826894921370859,
    show_band: bool = True,
    reference_efficiency: float | None = None,
    reference_label: str | None = None,
    experiment: str = "none",
    status: str | None = None,
    lumi: str | None = None,
    title: str | None = None,
    out: PathLike | None = None,
    dpi: float = 200.0,
) -> Any:
    """Plot binned combinatoric assignment efficiency with binomial uncertainty bands.

    Computes per-bin efficiency ``k / n`` and exact Clopper-Pearson (default, matching
    ``ROOT::TEfficiency``) or Wilson score confidence intervals in pure Python/NumPy.

    Parameters
    ----------
    correct_mask:
        1D boolean (or binary 0/1) array indicating whether each event achieved the
        correct combinatoric assignment.
    x:
        Aligned 1D kinematic variable array (e.g. truth ``p_T^{ISR}``, jet
        multiplicity, or resonance mass).
    bins:
        Positive ``int`` bin count or 1D ``list`` / ``np.ndarray`` of >= 2 finite
        strictly increasing bin edges.
    x_range, y_range:
        Optional explicit ``(lo, hi)`` limits (``y_range`` defaults to ``(0.0, 1.08)``).
    x_label, y_label:
        Axis labels.
    interval:
        Binomial interval method: ``"clopper-pearson"`` (default) or ``"wilson"``.
    confidence:
        Confidence level in ``(0, 1)`` (default ``0.6826894921370859`` = 1-sigma).
    show_band:
        Overlay a shaded confidence band connecting populated bins.
    reference_efficiency, reference_label:
        Optional horizontal reference efficiency (e.g. random-assignment baseline).
    experiment, status, lumi, title, out, dpi:
        Standard figure metadata and output options.
    """
    hf = _import_hep_fig()
    eff_interval = interval.strip().lower().replace("_", "-")
    if eff_interval not in ("clopper-pearson", "wilson"):
        raise ValueError(f"interval must be 'clopper-pearson' or 'wilson' (got {interval!r})")
    conf = float(confidence)
    if not math.isfinite(conf) or not (0.0 < conf < 1.0):
        raise ValueError(f"confidence must lie strictly in (0, 1) (got {confidence!r})")
    eff_y_range = _validate_range("y_range", y_range)

    corr_bool, corr_fin = _to_1d_binary_mask(correct_mask)
    x_arr = _to_1d_float(x)
    if len(corr_bool) != len(x_arr):
        raise ValueError(
            f"correct_mask length ({len(corr_bool)}) does not match x length ({len(x_arr)})"
        )

    fin_mask = corr_fin & np.isfinite(x_arr)
    corr_fin_vals = corr_bool[fin_mask]
    x_fin = x_arr[fin_mask]

    if x_range is not None or _is_edge_sequence(bins):
        edges, (x_lo, x_hi) = _resolve_1d_edges(
            bins,
            x_range,
            default_range=(0.0, 1.0),
            log=False,
            bins_name="bins",
            range_name="x_range",
        )
    else:
        if len(x_fin) > 0:
            lo_raw = float(np.min(x_fin))
            hi_raw = float(np.max(x_fin))
            if hi_raw <= lo_raw:
                half = max(abs(lo_raw) * 0.15, 0.5)
                def_x = (lo_raw - half, hi_raw + half)
            else:
                def_x = (lo_raw, hi_raw)
        else:
            def_x = (0.0, 1.0)
        edges, (x_lo, x_hi) = _resolve_1d_edges(
            bins,
            def_x,
            default_range=def_x,
            log=False,
            bins_name="bins",
            range_name="x_range",
        )

    fig = _make_figure(
        hf,
        experiment=experiment,
        status=status,
        lumi=lumi,
        width=840.0,
        height=580.0,
    )
    panel = fig.panel(id="combinatoric_efficiency", title=title)
    panel.set_x_axis(title=x_label, range=(x_lo, x_hi))
    panel.set_y_axis(title=y_label, range=eff_y_range)
    panel.set_grid(x=True, y=True, style="dotted")

    if eff_y_range[0] <= 1.0 <= eff_y_range[1]:
        panel.add_hline(1.0, color="#888888", style="dotted", width=1.1, zorder=1.5)

    n_under = int(np.count_nonzero(x_fin < edges[0]))
    n_over = int(np.count_nonzero(x_fin > edges[-1]))
    n_bins = len(edges) - 1

    xs: list[float] = []
    x_errs: list[float] = []
    effs: list[float] = []
    y_los: list[float] = []
    y_his: list[float] = []
    err_los: list[float] = []
    err_his: list[float] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        sel = (x_fin >= lo) & (x_fin <= hi if i == n_bins - 1 else x_fin < hi)
        n_i = int(np.count_nonzero(sel))
        if n_i <= 0:
            continue
        k_i = int(np.count_nonzero(corr_fin_vals[sel]))
        p_i = k_i / float(n_i)
        ci_lo, ci_hi = _binomial_interval(k_i, n_i, confidence=conf, method=eff_interval)
        xs.append(0.5 * (lo + hi))
        x_errs.append(0.5 * (hi - lo))
        effs.append(p_i)
        y_los.append(ci_lo)
        y_his.append(ci_hi)
        err_los.append(max(0.0, p_i - ci_lo))
        err_his.append(max(0.0, ci_hi - p_i))

    legend_count = 0
    int_disp = "Clopper#minusPearson" if eff_interval == "clopper-pearson" else "Wilson"
    conf_pct = round(conf * 100.0, 1)
    if show_band and len(xs) >= 2:
        panel.add_band(
            xs,
            y_los,
            y_his,
            label=f"{conf_pct:g}% {int_disp} band",
            color=_PALETTE[0],
            alpha=0.22,
            edge_color=_PALETTE[0],
            edge_style="solid",
            edge_width=0.9,
            zorder=3.0,
        )
        legend_count += 1

    if xs:
        panel.add_data(
            effs,
            x=xs,
            errors_lo=err_los,
            errors_hi=err_his,
            x_err=x_errs,
            label="Binned efficiency",
            color="#111111",
            marker="circle",
            marker_size=1.05,
            clip_markers=True,
            zorder=8.0,
        )
        legend_count += 1

    if reference_efficiency is not None and math.isfinite(float(reference_efficiency)):
        ref_v = float(reference_efficiency)
        ref_lbl = _truncate_label(
            str(reference_label) if reference_label is not None else f"Reference ({ref_v:.3f})",
            max_chars=40,
        )
        panel.add_curve(
            [x_lo, x_hi],
            [ref_v, ref_v],
            label=ref_lbl,
            color="#BD1F01",
            width=1.8,
            style="dashed",
            zorder=7.0,
        )
        legend_count += 1

    if len(x_fin) > 0:
        k_tot = int(np.count_nonzero(corr_fin_vals))
        n_tot = len(x_fin)
        p_tot = k_tot / float(n_tot)
        g_lo, g_hi = _binomial_interval(k_tot, n_tot, confidence=conf, method=eff_interval)
        if effs:
            mid = max(1, len(effs) // 2)
            left_mean = float(np.mean(effs[:mid]))
            right_mean = float(np.mean(effs[mid:])) if mid < len(effs) else left_mean
        else:
            left_mean = p_tot
            right_mean = p_tot
        # Place the left stats card and right legend independently in the quieter half-corner.
        stats_pos = "bottom-left" if left_mean >= 0.55 else "top-left"
        stats_y = 0.06 if left_mean >= 0.55 else 0.94
        leg_pos = "bottom-right" if right_mean >= 0.55 else "top-right"

        stats_lines = [
            f"Overall: {100.0 * p_tot:.1f}% ({k_tot}/{n_tot})",
            f"{conf_pct:g}% CI: [{100.0 * g_lo:.1f}%, {100.0 * g_hi:.1f}%]",
        ]
        uo_note = _format_under_over_note(n_under, n_over, compact=False)
        if uo_note is not None:
            stats_lines.append(f"x {uo_note}")
        panel.add_annotation(
            "\n".join(stats_lines),
            0.03,
            stats_y,
            coords="axes",
            align=stats_pos,
            color="#222222",
            size=0.026,
            bg="#FFFFFF",
            bg_alpha=0.88,
            border="#CCCCCC",
            rx=4.0,
            zorder=15.0,
        )
        if not xs:
            panel.add_annotation(
                "No events in x_range",
                0.5,
                0.5,
                coords="axes",
                align="center",
                color="#555555",
                bg="#FFFFFF",
                bg_alpha=0.85,
            )
    else:
        leg_pos = "bottom-right"
        panel.add_annotation(
            "No valid events",
            0.5,
            0.5,
            coords="axes",
            align="center",
            color="#555555",
            bg="#FFFFFF",
            bg_alpha=0.85,
        )

    if legend_count > 0:
        panel.legend(pos=leg_pos, ncol=1, frame=True, bg="#FFFFFF", alpha=0.88, size=0.026)
    else:
        panel.legend(pos="none")

    return _maybe_save(fig, out, dpi)
