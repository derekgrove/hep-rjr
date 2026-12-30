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

from collections.abc import Callable, Iterator, Mapping, Sequence
import itertools
import math
import os
import re
import sys
from typing import Any, NamedTuple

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

# Styles for annotation boxes: neutral under/overflow notes and warning callouts.
_NOTE_STYLE: dict[str, Any] = {"color": "#333333", "border": "#CCCCCC", "rx": 3.0}
_ALERT_STYLE: dict[str, Any] = {"color": "#8B1A00", "border": "#E2B4AC", "rx": 3.0}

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
# Lazy dependency import & figure creation
# ---------------------------------------------------------------------------


def _import_hep_fig() -> Any:
    """Lazily import ``hep_fig`` (>= 1.0) only when a diagnostic plot is built."""
    try:
        import hep_fig  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError('hep_rjr.diagnostics requires hep-fig>=1.0: pip install "hep-rjr[plots]"') from exc

    version = str(getattr(hep_fig, "__version__", "unknown"))
    major = re.match(r"\s*(\d+)", version)
    if (major is not None and int(major[1]) < 1) or not hasattr(hep_fig, "Figure"):
        raise ImportError(
            f'hep_rjr.diagnostics requires hep-fig>=1.0 (found {version!r}): pip install -U "hep-rjr[plots]"'
        )
    return hep_fig


def _grid_header(experiment: str, status: str | None) -> str | None:
    """Build the TLatex header for a multi-panel grid (e.g. ``#bf{CMS} #it{Preliminary}``), or ``None`` when ``experiment == "none"``."""
    name = experiment.strip().lower()
    if name == "none":
        return None
    header = f"#bf{{{'LHCb' if name == 'lhcb' else name.upper()}}}"
    status_text = "Preliminary" if status is None else status
    return f"{header} #it{{{status_text}}}" if status_text else header


def _make_figure(
    hf: Any,
    experiment: str,
    status: str | None,
    lumi: str | None,
    *,
    width: float,
    height: float,
    suptitle: str | None = None,
    grid_header: bool = False,
) -> Any:
    """Create a ``hep_fig.Figure``; *grid_header* puts one header above all panels instead of one per panel."""
    if experiment == "none" and status is None:
        status = ""
    if grid_header:
        header = {"header_left": _grid_header(experiment, status), "header_right": lumi}
    else:
        header = {"lumi": lumi}
    return hf.Figure(experiment=experiment, status=status, suptitle=suptitle, width=width, height=height, **header)


def _maybe_save(fig: Any, out: PathLike | None, dpi: float) -> Any:
    if out is not None:
        fig.save(out, dpi=float(dpi))
    return fig


# ---------------------------------------------------------------------------
# TLatex labels
# ---------------------------------------------------------------------------


def _strip_dangling_tlatex(prefix: str, next_char: str = "") -> str:
    """Strip trailing ``#``, ``_``, or ``^``, and any ``#command`` truncated mid-word before alphabetic *next_char*."""
    out = prefix.rstrip()
    if next_char.isalpha():
        out = re.sub(r"#[A-Za-z]+$", "", out)
    return re.sub(r"[#_^\s]+$", "", out)


def _open_brace_positions(text: str) -> list[int]:
    """Return the positions of all unclosed ``{`` braces in *text*, outermost first."""
    stack: list[int] = []
    for i, ch in enumerate(text):
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            stack.pop()
    return stack


def _text_before_group(text: str, brace: int) -> str:
    """Return *text* before the group opened at *brace*, without the ``#command``, ``_`` or ``^`` attached to it."""
    return re.sub(r"(?:#[A-Za-z]+|[_^])+$", "", text[:brace]).rstrip()


def _truncate_label(text: str, max_chars: int = 44) -> str:
    """Truncate excessively long user labels gracefully without breaking TLatex tokens or braces."""
    s = str(text)
    if len(s) <= max_chars:
        return s

    target = max(4, max_chars - 3)
    cut = _strip_dangling_tlatex(s[:target], next_char=s[target : target + 1])
    open_braces = _open_brace_positions(cut)
    if not open_braces:
        return cut + "..."

    # Drop a trailing or mid-string group together with everything after its opening brace.
    before_group = _strip_dangling_tlatex(_text_before_group(cut, open_braces[0]))
    if before_group:
        return before_group + "..."

    # The outermost group wraps the whole label (e.g. "#bf{VeryLongName}"): keep it and drop unclosed inner
    # groups as long as that leaves some content inside the wrapper.
    while len(open_braces) > 1:
        before_group = _text_before_group(cut, open_braces[-1])
        if len(before_group) <= open_braces[-2] + 1:
            break
        cut = before_group
        open_braces.pop()

    # Trim the inner text to make room for the closing braces after the ellipsis.
    limit = max(open_braces[-1] + 1, target - len(open_braces))
    if len(cut) > limit:
        cut = _strip_dangling_tlatex(cut[:limit], next_char=s[limit : limit + 1])
        open_braces = _open_brace_positions(cut)
    return cut + "..." + "}" * len(open_braces)


def _truncate_edge_label(edge_label: str, max_chars: int) -> str:
    """Truncate ``parent #rightarrow child`` preserving the arrow and both sides cleanly."""
    arrow = " #rightarrow "
    if arrow not in edge_label:
        return _truncate_label(edge_label, max_chars)
    parent, child = edge_label.split(arrow, 1)
    budget = max(10, max_chars) - 3  # The arrow and its spaces render as about 3 characters.
    if len(parent) + len(child) <= budget:
        return edge_label
    child_budget = max(6, budget * 3 // 5)
    parent_budget = max(5, budget - child_budget)
    return f"{_truncate_label(parent, parent_budget)}{arrow}{_truncate_label(child, child_budget)}"


# Only subscript canonical RJR patterns (letter + digits like X2a/D0, or known
# hemisphere prefixes like Va/Vb, Ja/Jb, La/Lb, sJa/sLb, Ia/Ib, Pa/Pb, Xa/Xb, Sa/Sb)
# so ordinary 2-letter particle/frame names like "Mu", "El", "Nu", "CM" stay untouched.
_CANONICAL_SUBSCRIPT_PATTERNS = (
    re.compile(r"(s?[A-Z])(\d+[a-z]?)"),
    re.compile(r"(s?[VJL]|[VJLIPXSDWZ])([ab])"),
)


def _format_frame_tlatex(name: str, *, max_chars: int = 16) -> str:
    """Format canonical short RJR frame names with TLatex subscripts, keeping arbitrary names safe."""
    if len(name) > max_chars:
        return _truncate_label(name, max_chars)
    for pattern in _CANONICAL_SUBSCRIPT_PATTERNS:
        match = pattern.fullmatch(name)
        if match is not None:
            return f"{match[1]}_{{{match[2]}}}"
    return name


# ---------------------------------------------------------------------------
# Optional numbers, axis ranges and bin edges
# ---------------------------------------------------------------------------


def _finite_or_none(value: Any) -> float | None:
    """Return an optional number as ``float``, or ``None`` if it is missing or not finite."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _validate_range(name: str, bounds: tuple[float, float], *, strictly_positive: bool = False) -> tuple[float, float]:
    """Validate a ``(lo, hi)`` axis range."""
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


def _is_bin_count(obj: Any) -> bool:
    return isinstance(obj, (int, np.integer)) and not isinstance(obj, bool)


def _validate_bin_count(bins: Any, *, name: str = "bins") -> int:
    """Validate a positive integer bin count, rejecting booleans, floats, and non-positives."""
    if not _is_bin_count(bins):
        raise ValueError(f"{name} must be a positive int or 1D sequence of bin edges (got {bins!r})")
    if bins < 1:
        raise ValueError(f"{name} must be >= 1 (got {bins!r})")
    return int(bins)


def _is_edge_sequence(obj: Any) -> bool:
    """Return True if *obj* is a non-string 1D sequence / ndarray of bin edges."""
    if isinstance(obj, np.ndarray):
        return obj.ndim == 1
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes))


def _validate_1d_bin_spec(spec: Any, *, name: str = "bins", strictly_positive: bool = False) -> int | np.ndarray:
    """Validate a single-axis bin spec: either a positive int count or 1D explicit bin edges."""
    if not _is_edge_sequence(spec):
        return _validate_bin_count(spec, name=name)
    edges = np.asarray(spec, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError(f"{name} edge sequence must be 1D with at least 2 bin edges")
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
        raise ValueError(f"{name} edge sequence must be finite and strictly increasing")
    if strictly_positive and edges[0] <= 0.0:
        raise ValueError(f"{name} edges must be strictly positive for log scale (got min={edges[0]})")
    return edges


def _resolve_1d_edges(
    bins: int | Sequence[float],
    axis_range: tuple[float, float] | None,
    default_range: tuple[float, float] = (0.0, 1.0),
    *,
    log: bool = False,
    bins_name: str = "bins",
    range_name: str = "x_range",
) -> tuple[np.ndarray, tuple[float, float]]:
    """Resolve an integer count or explicit edge sequence into ``(edges, (lo, hi))``.

    Without an explicit *axis_range* the axis spans the given edges, or *default_range* for a bin count.
    """
    spec = _validate_1d_bin_spec(bins, name=bins_name, strictly_positive=log)
    has_edges = isinstance(spec, np.ndarray)
    if axis_range is None:
        axis_range = (float(spec[0]), float(spec[-1])) if has_edges else default_range
    lo, hi = _validate_range(range_name, axis_range, strictly_positive=log)
    if has_edges:
        return spec, (lo, hi)
    make_edges = np.geomspace if log else np.linspace
    return make_edges(lo, hi, spec + 1), (lo, hi)


def _resolve_pair_bins_spec(
    bins: int | Sequence[float] | tuple[Any, Any],
) -> tuple[int | np.ndarray, int | np.ndarray]:
    """Unified 2-axis / pair bin-spec parser.

    Rules (applied uniformly across 2D and paired-panel builders):
      - A positive ``int`` ``n`` applies ``n`` bins to both axes/panels.
      - A ``tuple`` of length 2 ``(bx, by)`` specifies independent per-axis/panel
        bin specs (each an ``int`` count or a 1D edge sequence).
      - A ``list`` or 1D ``np.ndarray`` (or any non-2-tuple edge sequence) of
        length >= 2 specifies explicit shared bin edges applied to both axes/panels.
    """
    if isinstance(bins, tuple) and len(bins) == 2:
        return _validate_1d_bin_spec(bins[0], name="bins[0]"), _validate_1d_bin_spec(bins[1], name="bins[1]")
    if _is_bin_count(bins) or _is_edge_sequence(bins):
        shared = _validate_1d_bin_spec(bins)
        return shared, shared
    raise ValueError(
        "bins must be a positive int, a 2-tuple (bx, by) of per-axis counts/edges, "
        f"or a list/ndarray of >= 2 explicit bin edges (got {bins!r})"
    )


def _auto_range(
    values: np.ndarray,
    *,
    percentiles: tuple[float, float] = (1.0, 99.0),
    pad_frac: float,
    min_half_width: float = 1.0,
    clamp_min: float | None = None,
    fallback: tuple[float, float] = (0.0, 1.0),
) -> tuple[float, float]:
    """Compute a robust ``(lo, hi)`` axis range from finite values, or *fallback* if there are none.

    Constant data gets a window of at least *min_half_width* on each side.
    """
    if len(values) == 0:
        return fallback
    if len(values) <= 8:
        lo, hi = float(np.min(values)), float(np.max(values))
    else:
        lo, hi = np.percentile(values, percentiles).tolist()
    padding = pad_frac * (hi - lo) if hi > lo else max(abs(lo) * 0.15, min_half_width)
    lo -= padding
    hi += padding
    if clamp_min is not None:
        lo = max(clamp_min, lo)
        if hi <= lo:
            hi = lo + max(abs(lo) * 0.2, 1.0)
    return (lo, hi)


def _include_zero(lo: float, hi: float) -> tuple[float, float]:
    """Extend an automatic range so that the reference at zero stays visible with a small margin."""
    return min(lo, -0.05 * max(abs(hi), 1.0)), max(hi, 0.05 * max(abs(lo), 1.0))


# ---------------------------------------------------------------------------
# Binned statistics
# ---------------------------------------------------------------------------


def _count_outside(values: np.ndarray, edges: np.ndarray) -> tuple[int, int]:
    """Return the numbers of underflow and overflow values."""
    return int(np.count_nonzero(values < edges[0])), int(np.count_nonzero(values > edges[-1]))


def _fraction_hist(values: Any, edges: np.ndarray, *, clip: bool = True) -> tuple[np.ndarray, int, int]:
    """Histogram as a fraction of all finite values. Returns ``(frac, n_under, n_over)``.

    Denominator is always the total number of finite values in *values* (never the
    in-window subset).  When *clip* is True (default), underflow and overflow values
    are folded into the first and last bins while still being counted in
    ``(n_under, n_over)``.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    counts, _ = np.histogram(np.clip(v, edges[0], edges[-1]) if clip else v, bins=edges)
    n_under, n_over = _count_outside(v, edges)
    return counts / max(len(v), 1), n_under, n_over


def _iter_bins(x: np.ndarray, edges: np.ndarray) -> Iterator[tuple[float, float, np.ndarray]]:
    """Yield ``(lo, hi, in_bin)`` for every bin of *x*; the last bin includes its upper edge."""
    bounds = edges.tolist()
    n_bins = len(bounds) - 1
    for i in range(n_bins):
        lo, hi = bounds[i], bounds[i + 1]
        yield lo, hi, (x >= lo) & (x <= hi if i == n_bins - 1 else x < hi)


def _binned_percentiles(
    x: np.ndarray,
    y: np.ndarray,
    edges: np.ndarray,
    percentiles: Sequence[float],
    min_count: int,
) -> tuple[list[float], list[list[float]]]:
    """Profile *y* over the *x* bins holding at least *min_count* events.

    Returns the bin centers and, for each of the *percentiles*, its value in every such bin.
    """
    centers: list[float] = []
    rows: list[np.ndarray] = []
    for lo, hi, in_bin in _iter_bins(x, edges):
        values = y[in_bin]
        if len(values) >= min_count:
            centers.append(0.5 * (lo + hi))
            rows.append(np.percentile(values, percentiles))
    return centers, np.reshape(rows, (-1, len(percentiles))).T.tolist()


def _under_over_note(n_under: int, n_over: int, *, compact: bool = False, prefix: str = "") -> str:
    """Format non-zero underflow/overflow counts for panel annotations (empty if there are none)."""
    if compact and n_under and n_over:
        return f"Under/over: {n_under}/{n_over}"
    suffix = "" if compact else "flow"
    counts = [(f"Under{suffix}", n_under), (f"Over{suffix}", n_over)]
    note = ", ".join(f"{name}: {count}" for name, count in counts if count)
    return prefix + note if note else ""


# ---------------------------------------------------------------------------
# Shared drawing helpers
# ---------------------------------------------------------------------------


def _set_axes(
    panel: Any,
    x_title: str,
    x_range: tuple[float, float],
    y_title: str = "Fraction of events / bin",
    *,
    x_label_size: float | None = None,
) -> None:
    panel.set_x_axis(title=x_title, range=x_range, label_size=x_label_size)
    panel.set_y_axis(title=y_title)
    panel.set_grid(x=True, y=True, style="dotted")


def _series_look(index: int) -> tuple[str, str]:
    """Return the ``(color, line style)`` of the *index*-th overlaid distribution."""
    return _PALETTE[index % len(_PALETTE)], _LINE_STYLES[index % len(_LINE_STYLES)]


def _add_step_overlay(
    panel: Any,
    values: np.ndarray,
    edges: np.ndarray,
    *,
    label: str = "",
    series: int = 0,
    color: str | None = None,
    fill_alpha: float,
    line_width: float = 2.1,
) -> None:
    """Draw a semi-transparent filled step histogram with a crisp outline styled for *series*."""
    series_color, line_style = _series_look(series)
    color = color or series_color
    zorder = 4.0 + 0.2 * series
    vals, edge_list = values.tolist(), edges.tolist()
    panel.add_hist(
        vals, edges=edge_list, draw="stepfilled", color=color, alpha=fill_alpha, width=0.0, zorder=zorder - 0.5
    )
    panel.add_hist(
        vals, edges=edge_list, label=label, draw="step", color=color, style=line_style, width=line_width, zorder=zorder
    )


def _add_threshold_region(
    panel: Any, x_range: tuple[float, float], threshold: float, label: str, *, above: bool
) -> list[str]:
    """Shade the visible part of *x_range* above or below *threshold* and return the legend labels this adds."""
    lo, hi = x_range
    start, stop = (max(threshold, lo), hi) if above else (lo, min(threshold, hi))
    if start >= stop:
        return []
    panel.add_vspan(start, stop, color="#BD1F01", alpha=0.12, label=label, zorder=1.0)
    if lo < threshold < hi:
        panel.add_vline(threshold, color="#BD1F01", style="dashed", width=1.6, zorder=7.0)
    return [label]


def _add_text_box(
    panel: Any,
    lines: Sequence[str],
    corner: str = "top-left",
    *,
    size: float,
    inset: float = 0.03,
    color: str = "#222222",
    border: str = "#CCCCCC",
    bg_alpha: float = 0.88,
    rx: float = 4.0,
) -> None:
    """Draw the non-empty *lines*, if any, as a framed card in one corner of the panel."""
    text = "\n".join(filter(None, lines))
    if text:
        panel.add_annotation(
            text,
            inset if corner.endswith("left") else 1.0 - inset,
            0.94 if corner.startswith("top") else 0.06,
            coords="axes",
            align=corner,
            color=color,
            size=size,
            bg="#FFFFFF",
            bg_alpha=bg_alpha,
            border=border,
            rx=rx,
            zorder=15.0,
        )


def _add_center_note(panel: Any, text: str) -> None:
    """Place a centered status message inside an empty panel."""
    panel.add_annotation(
        text, 0.5, 0.5, coords="axes", align="center", color="#555555", bg="#FFFFFF", bg_alpha=0.85
    )


def _mark_empty(panel: Any, text: str) -> None:
    """Configure an empty panel with a [0, 1] y-axis, hidden legend, and centered message."""
    panel.set_y_axis(range=(0.0, 1.0))
    panel.legend(pos="none")
    _add_center_note(panel, text)


def _set_legend(panel: Any, pos: str, size: float, *, visible: bool = True) -> None:
    """Place the framed in-panel legend, or hide it."""
    if visible:
        panel.legend(pos=pos, ncol=1, frame=True, bg="#FFFFFF", alpha=0.88, size=size)
    else:
        panel.legend(pos="none")


def _is_crowded_legend(labels: Sequence[str], max_label_chars: int) -> bool:
    """Decide whether an in-panel legend needs a smaller font."""
    return len(labels) >= 5 or any(len(label) > max_label_chars for label in labels)


def _needs_sidebar_legend(labels: Sequence[str], max_label_chars: int) -> bool:
    """Decide whether a standalone figure's legend should move to a right sidebar."""
    return len(labels) > 5 or (len(labels) >= 4 and any(len(label) > max_label_chars for label in labels))


def _add_sidebar_legend(
    fig: Any,
    title: str,
    n_rows: int,
    *,
    width_frac: float = 0.33,
    sizes: tuple[float, float] = (0.023, 0.019),
) -> None:
    """Move panel 0's legend to a right sidebar, using ``sizes[0]`` for <= 10 rows and ``sizes[1]`` for > 10 rows."""
    fig.sidebar_right(width_frac=width_frac).add_legend(
        title=title, panel=0, ncol=1 if n_rows <= 14 else 2, frame=True, size=sizes[0] if n_rows <= 10 else sizes[1]
    )


def _dynamic_headroom(n_legend_rows: int, *, compact: bool = False, has_left_badge: bool = False) -> float:
    """Compute a vertical headroom multiplier that keeps histogram peaks below the legend."""
    rows = max(1, n_legend_rows)
    if compact:
        return min(2.65, (1.48 if has_left_badge else 1.34) + 0.15 * rows)
    return min(2.35, (1.24 if has_left_badge else 1.18) + 0.12 * rows)


def _reference_label(label: str | None, value: float, max_chars: int) -> str:
    return _truncate_label(f"Reference ({value:.3f})" if label is None else label, max_chars)


def _add_summary_histogram(
    panel: Any,
    values: np.ndarray,
    edges: np.ndarray,
    *,
    color: str,
    fill_alpha: float = 0.22,
    headroom: float,
    text_size: float,
    formats: tuple[str, str] = ("+.3f", ".3f"),
    first_line: str = "",
    compact: bool = True,
) -> None:
    """Draw one distribution with its median and IQR (printed in *formats*) in the emptier upper corner."""
    frac, n_under, n_over = _fraction_hist(values, edges)
    _add_step_overlay(panel, frac, edges, color=color, fill_alpha=fill_alpha)
    panel.set_y_axis(range=(0.0, max(float(np.max(frac)) * headroom, 0.1)))

    mid = len(frac) // 2
    left_is_quieter = mid > 0 and np.max(frac[:mid]) < np.max(frac[mid:]) * 0.92
    q25, q50, q75 = np.percentile(values, [25.0, 50.0, 75.0])
    median_format, iqr_format = formats
    lines = [
        first_line,
        f"med = {q50:{median_format}}",
        f"IQR = {q75 - q25:{iqr_format}}",
        _under_over_note(n_under, n_over, compact=compact),
    ]
    _add_text_box(panel, lines, "top-left" if left_is_quieter else "top-right", size=text_size, inset=0.04)


# ---------------------------------------------------------------------------
# NumPy / Awkward / PyArrow / EventTrace data extraction helpers
# ---------------------------------------------------------------------------


def _is_library_object(obj: Any, library: str, *type_names: str) -> bool:
    """Check for an array type of an optional *library* without importing it."""
    module = sys.modules.get(library)
    types = tuple(getattr(module, name) for name in type_names if hasattr(module, name))
    return isinstance(obj, types) or type(obj).__module__.startswith(library)


def _unwrap_column(arr: Any) -> Any:
    """Convert a PyArrow or Awkward column to a (masked) NumPy array; return anything else unchanged."""
    if _is_library_object(arr, "pyarrow", "Array", "ChunkedArray"):
        return arr.to_numpy(zero_copy_only=False)
    if _is_library_object(arr, "awkward", "Array"):
        import awkward as ak  # type: ignore[import-not-found]

        return ak.to_numpy(arr, allow_missing=True)
    return arr


def _to_1d_float(arr: Any) -> np.ndarray:
    """Convert a NumPy, Awkward, PyArrow, or Python sequence to 1D float64, with NaN for missing entries."""
    raw = _unwrap_column(arr)
    if np.ma.isMaskedArray(raw):
        raw = np.ma.filled(raw.astype(np.float64), np.nan)
    return np.asarray(raw, dtype=np.float64).ravel()


def _to_1d_flags(arr: Any, *, binary: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Convert a boolean or numeric column to ``(flags, present)``, where missing and NaN entries are not present.

    With *binary*, any value other than 0 and 1 is an error.
    """
    raw = _unwrap_column(arr)
    present = ~np.ma.getmaskarray(raw).ravel()
    values = np.asarray(np.ma.getdata(raw)).ravel()
    if values.dtype != np.bool_:
        values = values.astype(np.float64)
        present &= np.isfinite(values)
    flags = values != 0
    if binary and np.any(flags & present & (values != 1)):
        raise ValueError("correct_mask must contain boolean or binary (0/1) values")
    return flags, present


def _is_event_sequence(obj: Any) -> bool:
    """Distinguish a sequence of per-event objects from a columnar result, which may be a ``NamedTuple``."""
    return (
        isinstance(obj, Sequence)
        and not isinstance(obj, (str, bytes))
        and not hasattr(obj, "pt_isr")
        and not hasattr(obj, "valid")
    )


def _normalize_result_source(result: Any) -> Any:
    """Evaluate ``trace.observables()`` once per event if *result* is a sequence holding ``EventTrace`` objects."""
    if not _is_event_sequence(result):
        return result
    return [item.observables() if hasattr(item, "observables") else item for item in result]


def _has_field(source: Any, name: str) -> bool:
    if _is_event_sequence(source):
        return len(source) > 0 and _has_field(source[0], name)
    return name in source if isinstance(source, Mapping) else hasattr(source, name)


def _get_field(source: Any, name: str) -> Any:
    """Return the column *name* of a normalized result source."""
    if isinstance(source, Mapping):
        if name not in source:
            raise KeyError(f"Result mapping does not contain required field {name!r}")
        return source[name]
    if hasattr(source, name):
        return getattr(source, name)
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        return [float(event[name] if isinstance(event, Mapping) else getattr(event, name)) for event in source]
    raise TypeError(
        f"Expected a hep_rjr result, mapping, or event sequence containing {name!r} (got {type(source).__name__})"
    )


def _valid_flags(source: Any) -> np.ndarray | None:
    """Return the boolean ``valid`` mask of *source* (treating missing entries as invalid), or ``None`` if absent."""
    if not _has_field(source, "valid"):
        return None
    flags, present = _to_1d_flags(_get_field(source, "valid"))
    return flags & present


def _valid_columns(source: Any, *names: str) -> list[np.ndarray]:
    """Extract aligned float64 columns, keeping valid events in which all of them are finite."""
    columns = [_to_1d_float(_get_field(source, name)) for name in names]
    n_events = len(columns[0])
    for name, column in zip(names, columns):
        if len(column) != n_events:
            raise ValueError(f"Field lengths do not match: {names[0]!r} ({n_events}) vs {name!r} ({len(column)})")
    keep = _valid_flags(source)
    if keep is None:
        keep = np.ones(n_events, dtype=np.bool_)
    if len(keep) != n_events:
        raise ValueError(f"result.valid length ({len(keep)}) does not match field length ({n_events})")
    for column in columns:
        keep = keep & np.isfinite(column)
    return [column[keep] for column in columns]


def _solve_tree_series(tree: Any, events: Sequence[Any], frame: Any) -> np.ndarray:
    """Evaluate a ``LabTree`` across *events* and extract ``solved.mass(frame)`` (or callable)."""
    group_names = set(tree.group_names())
    values: list[float] = []
    for event in events:
        if hasattr(event, "mass"):
            solved = event
        elif isinstance(event, Mapping):
            solved = tree.analyze(**event)
        elif isinstance(event, (tuple, list)) and len(event) == 3:
            solved = tree.analyze(visible=event[0], combinatoric=event[1], invisible_met=event[2])
        elif isinstance(event, (tuple, list)) and len(event) == 2:
            objects, invisible_met = event
            # Objects keyed by group names are combinatoric, objects keyed by frame names are visible.
            is_combinatoric = isinstance(objects, Mapping) and objects and group_names.issuperset(objects)
            kind = "combinatoric" if is_combinatoric else "visible"
            solved = tree.analyze(**{kind: objects}, invisible_met=invisible_met)
        else:
            raise TypeError(
                "Each event in (LabTree, events, frame) must be a kwargs dict, "
                "(visible, invisible_met), (visible, combinatoric, invisible_met), "
                "or a pre-solved SolvedTree"
            )
        values.append(float(frame(solved) if callable(frame) else solved.mass(frame)))
    return np.asarray(values, dtype=np.float64)


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------


def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-based) in vectorized pure NumPy, matching ``scipy.stats.rankdata``."""
    n = len(a)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(a)
    ordered = a[order]
    starts = np.flatnonzero(np.append(True, ordered[1:] != ordered[:-1]))
    stops = np.append(starts[1:], n)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(0.5 * (starts + stops + 1), stops - starts)
    return ranks


def _correlation_or_none(product: float, norm_x: float, norm_y: float) -> float | None:
    """Normalize the dot product of two centred columns; constant columns have no correlation."""
    if norm_x <= 0.0 or norm_y <= 0.0:
        return None
    r = float(product / (norm_x * norm_y))
    return max(-1.0, min(1.0, r)) if math.isfinite(r) else None


def _pairwise_corr(x: np.ndarray, y: np.ndarray, method: str) -> float | None:
    """Compute Pearson or Spearman correlation on finite pairs, returning ``None`` if undefined."""
    mask = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(mask) < 2:
        return None
    x, y = x[mask], y[mask]
    if method == "spearman":
        x, y = _rankdata_avg(x), _rankdata_avg(y)
    dx, dy = x - np.mean(x), y - np.mean(y)
    return _correlation_or_none(np.dot(dx, dy), float(np.sqrt(np.dot(dx, dx))), float(np.sqrt(np.dot(dy, dy))))


def _compute_correlation_matrix(columns: Sequence[np.ndarray], method: str) -> list[list[float | None]]:
    """Compute a symmetric ``K x K`` Pearson or Spearman correlation matrix.

    For all-finite columns, ranks each column once in Spearman mode and evaluates
    all pairwise Pearson correlations via a single vectorized matrix multiply.
    Columns containing non-finite entries fall back to pairwise-complete masking.
    """
    finite = [np.isfinite(column) for column in columns]
    complete = [i for i, mask in enumerate(finite) if len(mask) >= 2 and np.all(mask)]
    row_of = {i: row for row, i in enumerate(complete)}
    if complete:
        work = np.vstack([_rankdata_avg(columns[i]) if method == "spearman" else columns[i] for i in complete])
        centered = work - np.mean(work, axis=1, keepdims=True)
        norms = np.sqrt(np.einsum("ij,ij->i", centered, centered)).tolist()
        products = centered @ centered.T

    n_obs = len(columns)
    matrix: list[list[float | None]] = [[None] * n_obs for _ in range(n_obs)]
    for i in range(n_obs):
        matrix[i][i] = 1.0 if np.any(finite[i]) else None
        for j in range(i + 1, n_obs):
            if i in row_of and j in row_of:
                a, b = row_of[i], row_of[j]
                r = _correlation_or_none(products[a, b], norms[a], norms[b])
            else:
                r = _pairwise_corr(columns[i], columns[j], method)
            matrix[i][j] = matrix[j][i] = r
    return matrix


# ---------------------------------------------------------------------------
# Panel builders shared between single figures and `overview` (which draws them `compact`)
# ---------------------------------------------------------------------------


def _auto_risr_range(r_isr: np.ndarray, reference: float | None) -> tuple[float, float]:
    """Use the compressed-spectrum window, or follow the data if most events or the *reference* lie outside it."""
    default = lo, hi = (0.45, 1.15)
    shows_reference = reference is None or lo + 0.03 <= reference <= hi - 0.03
    if len(r_isr) == 0 or (shows_reference and np.mean((r_isr >= lo) & (r_isr <= hi)) >= 0.45):
        return default
    lo, hi = _auto_range(r_isr, pad_frac=0.08)
    if reference is not None:
        pad = max(0.05 * (hi - lo), 0.05)
        lo, hi = min(lo, reference - pad), max(hi, reference + pad)
    return lo, hi


def _populate_isr_plateau(
    panel: Any,
    pt_isr: np.ndarray,
    r_isr: np.ndarray,
    *,
    pt_range: tuple[float, float] | None = None,
    risr_range: tuple[float, float] | None = None,
    bins: int | Sequence[float] | tuple[Any, Any],
    profile_bins: int | Sequence[float] | None,
    reference_ratio: float | None,
    reference_label: str | None = None,
    show_profile: bool = True,
    show_iqr: bool = True,
    palette: str = "viridis",
    compact: bool,
) -> None:
    x_bins, y_bins = _resolve_pair_bins_spec(bins)
    reference = _finite_or_none(reference_ratio)
    default_pt_range = _auto_range(pt_isr, pad_frac=0.05, clamp_min=0.0, fallback=(0.0, 1000.0))
    x_edges, (pt_lo, pt_hi) = _resolve_1d_edges(x_bins, pt_range, default_pt_range, range_name="pt_range")
    y_edges, eff_risr_range = _resolve_1d_edges(
        y_bins, risr_range, _auto_risr_range(r_isr, reference), range_name="risr_range"
    )

    panel.set_x_axis(title="p_{T}^{ISR} [GeV]", range=(pt_lo, pt_hi), label_size=0.028 if compact else None)
    panel.set_y_axis(title="R_{ISR}", range=eff_risr_range)
    panel.set_grid(x=True, y=True, style="dotted", over_heatmap=False)

    counts, _, _ = np.histogram2d(pt_isr, r_isr, bins=(x_edges, y_edges))
    has_entries = bool(np.any(counts))
    panel.add_heatmap(
        counts.T.tolist(),
        x_edges=x_edges,
        y_edges=y_edges,
        mask_zeros=True,
        colorbar=True,
        palette=palette,
        z_title="Events" if compact else "Events / bin",
        z_range=None if has_entries else (0.0, 1.0),
        zorder=1.0,
    )

    has_legend = False
    # Binned median and IQR (25-75%) profile along pT^ISR.
    if (show_profile or show_iqr) and len(pt_isr) > 0:
        default_profile_bins = min(len(x_edges) - 1, 14 if compact else 18)
        profile_edges, _ = _resolve_1d_edges(
            default_profile_bins if profile_bins is None else profile_bins,
            (pt_lo, pt_hi),
            bins_name="profile_bins",
            range_name="pt_range",
        )
        # Select ONLY on pT^ISR (do NOT truncate r_isr to its axis range before computing percentiles!).
        in_window = (pt_isr >= pt_lo) & (pt_isr <= pt_hi)
        centers, (q25, q50, q75) = _binned_percentiles(
            pt_isr[in_window],
            r_isr[in_window],
            profile_edges,
            [25.0, 50.0, 75.0],
            min_count=3 if np.count_nonzero(in_window) >= 20 else 1,
        )
        if show_iqr and len(centers) >= 2:
            panel.add_band(
                centers,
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
            has_legend = True
        if show_profile and centers:
            panel.add_curve(
                centers,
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
            has_legend = True

    if reference is not None:
        # Draw a thin dashed curve spanning the frame so it enters the legend cleanly.
        panel.add_curve(
            [pt_lo, pt_hi],
            [reference, reference],
            label=_reference_label(reference_label, reference, 30 if compact else 42),
            color="#D62728",
            width=2.0,
            style="dashed",
            glow=True,
            glow_alpha=0.40,
            zorder=9.0,
        )
        has_legend = True

    if not has_entries:
        _add_center_note(panel, "No valid events in range")
    _set_legend(panel, "bottom-right", 0.024 if compact else 0.028, visible=has_legend)


def _collect_margin_groups(
    traces: Sequence[Any] | None,
    groups: Mapping[str, Sequence[Any]] | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Collect the relative margins ``Delta M_T^2 / M_{T,winner}^2`` per non-empty group of traces.

    Events with fewer than two outer candidates have no margin.  Without explicit *groups*,
    events are grouped by jet multiplicity.
    """
    collected: dict[Any, tuple[str, list[float]]] = {}
    if groups is not None:
        for key, members in groups.items():
            margins = [_finite_or_none(trace.runner_up_margin) for trace in members]
            collected[key] = (str(key), [margin for margin in margins if margin is not None])
    else:
        collected = {2: ("N_{jet} = 2", []), 3: ("N_{jet} = 3", []), 4: ("N_{jet} #geq 4", [])}
        for trace in traces or ():
            margin = _finite_or_none(trace.runner_up_margin)
            if margin is None:
                continue
            obs = trace.observables()
            n_jets = min(int(obs.n_jet_isr) + int(obs.n_jet_s), 4)
            if n_jets >= 2:
                collected[n_jets][1].append(margin)
    return [(label, np.asarray(margins, dtype=np.float64)) for label, margins in collected.values() if margins]


def _populate_combinatoric_margin(
    panel: Any,
    grouped_margins: Sequence[tuple[str, np.ndarray]],
    *,
    bins: int | Sequence[float],
    x_range: tuple[float, float] | None = None,
    threshold: float | None = 0.03,
    compact: bool = False,
    external_legend: bool = False,
) -> None:
    """Draw ``log10`` of the relative margins; events below *threshold* count as ambiguous."""
    edges, (x_lo, x_hi) = _resolve_1d_edges(bins, x_range, (-4.0, 2.0))
    _set_axes(panel, "log_{10}(#Delta M_{T}^{2} / M_{T,winner}^{2})", (x_lo, x_hi))

    legend_labels: list[str] = []
    if threshold is not None:
        legend_labels += _add_threshold_region(
            panel, (x_lo, x_hi), math.log10(threshold), f"Ambiguous (<{threshold * 100.0:g}%)", above=False
        )
    if not grouped_margins:
        _mark_empty(panel, "No events with #geq 2 ISR candidates")
        return

    # Exact ties (margin == 0) have no logarithm: place them just below the axis, so that they are
    # counted as underflow while remaining in the total-sample denominator.
    below_axis = np.nextafter(edges[0], -np.inf)
    n_groups = len(grouped_margins)
    max_y = 0.0
    total_under = 0
    total_over = 0
    for idx, (group, margins) in enumerate(grouped_margins):
        log_margins = np.log10(margins, out=np.full(len(margins), below_axis), where=margins > 0.0)
        frac, n_under, n_over = _fraction_hist(log_margins, edges)
        max_y = max(max_y, float(np.max(frac)))
        total_under += n_under
        total_over += n_over
        median = float(np.median(margins))
        stats = "med " + (f"{math.log10(median):+.2f}" if median > 0.0 else f"<{x_lo:.1f}")
        if not compact:
            stats += f", n={len(margins)}"
        label = f"{_truncate_label(group, 24 if compact else 30 if external_legend else 26)} ({stats})"
        legend_labels.append(label)
        _add_step_overlay(
            panel,
            frac,
            edges,
            label=label,
            series=idx,
            fill_alpha=0.16 if n_groups <= 5 else 0.08,
            line_width=2.1 if n_groups <= 6 else 1.8,
        )

    badge: list[str] = []
    if threshold is not None:
        pooled = np.concatenate([margins for _, margins in grouped_margins])
        n_ambiguous = int(np.count_nonzero(pooled < threshold))
        percent = f"{100.0 * n_ambiguous / len(pooled):.1f}%"
        badge.append(f"Amb: {percent}" if compact else f"Ambiguous: {percent} ({n_ambiguous}/{len(pooled)})")
    badge.append(_under_over_note(total_under, total_over, compact=compact))
    _add_text_box(
        panel,
        badge,
        size=0.024 if compact else 0.027,
        bg_alpha=0.86,
        **(_NOTE_STYLE if threshold is None else _ALERT_STYLE),
    )

    has_badge = any(badge)
    if external_legend:
        headroom = 1.28 if has_badge else 1.18
    else:
        headroom = _dynamic_headroom(len(legend_labels), compact=compact, has_left_badge=has_badge)
    panel.set_y_axis(range=(0.0, max_y * headroom))

    legend_size = 0.024 if compact else 0.025 if _is_crowded_legend(legend_labels, 36) else 0.028
    _set_legend(panel, "top-right", legend_size, visible=not external_legend)


def _edge_display_label(frame: str, sample: Any | None) -> str:
    """Label the production edge of *frame*, with its parent read from a ``SolvedTree`` *sample* if possible."""
    if hasattr(sample, "frame_info"):
        try:
            parent = sample.frame_info(frame)["parent"]
        except ValueError:  # The first event does not contain this frame.
            return _CANONICAL_EDGE_LABELS.get(frame, frame)
        child_label = _format_frame_tlatex(frame, max_chars=24)
        if parent is None:
            return child_label
        return f"{_format_frame_tlatex(sample.frame_names()[parent], max_chars=24)} #rightarrow {child_label}"
    return _CANONICAL_EDGE_LABELS.get(frame, frame)


def _collect_edge_boosts(
    traces: Sequence[Any],
    frames: str | Sequence[str],
    quantity: str,
) -> tuple[list[tuple[str, np.ndarray]], int]:
    """Collect ``gamma`` or ``|beta|`` per frame edge as ``(label, values)`` and count the unusable edges."""
    if isinstance(frames, bytes):
        raise TypeError("frames must be a frame name string or a sequence of frame name strings (not bytes)")
    # A bare string is a single frame name, not a sequence of characters.
    frame_names = [frames] if isinstance(frames, str) else [str(frame) for frame in frames]
    sample = traces[0] if len(traces) > 0 else None
    per_frame: list[tuple[str, np.ndarray]] = []
    n_dropped = 0
    for frame in frame_names:
        values: list[float] = []
        found = False
        for trace in traces:
            try:
                beta_vector, gamma = trace.edge_boost(frame)
            except ValueError:  # This event does not contain the frame.
                continue
            found = True
            beta = float(beta_vector.mag)
            if quantity == "beta":
                value, usable = beta, math.isfinite(beta)
            else:
                value, usable = float(gamma), math.isfinite(gamma) and beta < 1.0
            if usable:
                values.append(value)
            else:
                n_dropped += 1
        if sample is not None and not found:
            raise ValueError(f"Frame {frame!r} was not found in any provided trace/SolvedTree")
        per_frame.append((_edge_display_label(frame, sample), np.asarray(values, dtype=np.float64)))
    return per_frame, n_dropped


def _populate_boost_ladder(
    panel: Any,
    per_frame: Sequence[tuple[str, np.ndarray]],
    n_dropped: int,
    *,
    quantity: str = "gamma",
    bins: int | Sequence[float],
    x_range: tuple[float, float] | None = None,
    log_x: bool | None = None,
    log_y: bool | None = None,
    warn_gamma: float | None = 20.0,
    compact: bool = False,
    external_legend: bool = False,
) -> None:
    is_gamma = quantity == "gamma"
    log_x = is_gamma if log_x is None else bool(log_x)
    log_y = is_gamma if log_y is None else bool(log_y)

    if is_gamma:
        non_empty = [values for _, values in per_frame if len(values) > 0]
        pooled = np.concatenate(non_empty) if non_empty else np.empty(0)
        gamma_max = float(np.percentile(pooled, 99.5)) * 1.4 if len(pooled) > 0 else 30.0
        default_range = (1.0, max(gamma_max, 10.0 if warn_gamma is None else warn_gamma * 2.0, 5.0))
    else:
        default_range = (1e-3 if log_x else 0.0, 1.0)
    edges, (x_lo, x_hi) = _resolve_1d_edges(bins, x_range, default_range, log=log_x)

    x_title = "Edge Lorentz factor #gamma" if is_gamma else "Edge boost |#beta|"
    panel.set_x_axis(title=x_title, range=(x_lo, x_hi), log=log_x)
    panel.set_y_axis(title="Fraction of events / bin", log=log_y)
    panel.set_grid(x=True, y=True, style="dotted")

    legend_labels: list[str] = []
    if is_gamma and warn_gamma is not None:
        legend_labels += _add_threshold_region(
            panel, (x_lo, x_hi), warn_gamma, f"#gamma > {warn_gamma:g}", above=True
        )

    n_frames = len(per_frame)
    max_y = 0.0
    min_positive = math.inf
    total_under = 0
    total_over = 0
    for idx, (edge_label, values) in enumerate(per_frame):
        if len(values) == 0:
            continue
        frac, n_under, n_over = _fraction_hist(values, edges)
        max_y = max(max_y, float(np.max(frac)))
        min_positive = min(min_positive, float(np.min(frac[frac > 0.0])))
        total_under += n_under
        total_over += n_over
        median = f"{np.median(values):.2f}"
        p99 = f"{np.percentile(values, 99.0):{'.1f' if is_gamma else '.2f'}}"
        short_edge = _truncate_edge_label(edge_label, 22 if compact else 30 if external_legend else 26)
        stats = f"{median} / {p99}" if compact else f"med {median}, p99 {p99}"
        label = f"{short_edge} ({stats})"
        legend_labels.append(label)
        _add_step_overlay(
            panel,
            frac,
            edges,
            label=label,
            series=idx,
            fill_alpha=0.15 if n_frames <= 5 else 0.08,
            line_width=2.1 if n_frames <= 6 else 1.8,
        )

    note: list[str] = []
    if n_dropped > 0:
        note.append(
            f"Dropped: {n_dropped} (#beta #geq 1)"
            if compact
            else f"Dropped {n_dropped} edge(s) (#beta #geq 1 / non-finite)"
        )
    note.append(_under_over_note(total_under, total_over, compact=compact))

    if max_y == 0.0:
        y_range = (1e-3 if log_y else 0.0, 1.0)
        _add_center_note(panel, "No boost samples available")
    elif log_y:
        # Extra decades of headroom so multi-row legends sit cleanly above peaks.
        headroom = 4.5 if external_legend else (22.0 if compact else 14.0) * 1.55 ** max(0, len(legend_labels) - 4)
        # Follow the smallest filled bin so rare high-gamma tails (< 1e-4) stay visible.
        y_range = (min(0.05, min_positive * 0.4), max(2.0, max_y * min(headroom, 250.0)))
    else:
        headroom = _dynamic_headroom(len(legend_labels), compact=compact, has_left_badge=any(note))
        y_range = (0.0, max_y * (1.22 if external_legend else headroom))
    panel.set_y_axis(range=y_range, log=log_y)

    # The gamma spectrum falls and the beta spectrum rises, so note and legend swap corners.
    _add_text_box(
        panel,
        note,
        "top-left" if is_gamma else "top-right",
        size=0.023 if compact else 0.026,
        **(_ALERT_STYLE if n_dropped > 0 else _NOTE_STYLE),
    )
    _set_legend(
        panel,
        "top-right" if is_gamma else "top-left",
        0.024 if compact or _is_crowded_legend(legend_labels, 36) else 0.028,
        visible=max_y > 0.0 and not external_legend,
    )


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
    pt_isr, r_isr = _valid_columns(_normalize_result_source(result), "pt_isr", "r_isr")
    fig = _make_figure(hf, experiment, status, lumi, width=840.0, height=600.0)
    _populate_isr_plateau(
        fig.panel(id="isr_plateau", title=title),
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
    threshold = _finite_or_none(ambiguous_threshold)
    if threshold is not None and threshold <= 0.0:
        threshold = None
    grouped_margins = _collect_margin_groups(traces, groups)

    legend_labels = [group for group, _ in grouped_margins]
    if threshold is not None:
        legend_labels.append("Ambiguous")
    n_rows = len(legend_labels)
    use_sidebar = _needs_sidebar_legend(legend_labels, 24)
    fig = _make_figure(
        hf,
        experiment,
        status,
        lumi,
        width=1120.0 if use_sidebar else 820.0,
        height=min(max(580.0, 44.0 * n_rows + 140.0), 1100.0) if use_sidebar else 580.0,
    )
    _populate_combinatoric_margin(
        fig.panel(id="combinatoric_margin", title=title),
        grouped_margins,
        bins=bins,
        x_range=x_range,
        threshold=threshold,
        external_legend=use_sidebar,
    )
    if use_sidebar:
        _add_sidebar_legend(fig, "Groups", n_rows)
    return _maybe_save(fig, out, dpi)


def _add_reference_lines(panel: Any, references: Sequence[tuple[str, float]], x_range: tuple[float, float]) -> None:
    """Draw labelled vertical lines, staggering the labels of lines that sit close to each other in x."""
    x_lo, x_hi = x_range
    y_slots = (0.62, 0.50, 0.38, 0.26, 0.74, 0.16)
    placed: list[tuple[float, float]] = []
    for label, value in sorted(references, key=lambda reference: reference[1]):
        panel.add_vline(value, color="#222222", style="dashed", width=1.6, zorder=9.0)
        x_frac = (value - x_lo) / (x_hi - x_lo)
        if not 0.0 <= x_frac <= 1.0:
            continue
        label_on_left = x_frac > 0.62
        x = max(0.04, x_frac - 0.02) if label_on_left else min(0.96, x_frac + 0.02)
        # Pick the first vertical slot that stays clear of nearby placed labels.
        for y in y_slots:
            if all(abs(x - other_x) > 0.22 or abs(y - other_y) > 0.10 for other_x, other_y in placed):
                break
        else:
            y = y_slots[len(placed) % len(y_slots)]
        placed.append((x, y))
        panel.add_annotation(
            _truncate_label(label, 26),
            x,
            y,
            coords="axes",
            align="right" if label_on_left else "left",
            color="#222222",
            size=0.029 if len(references) <= 4 else 0.024,
            bg="#FFFFFF",
            bg_alpha=0.88,
            border="#CCCCCC",
            rx=3.0,
            zorder=15.0,
        )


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

    labels: list[str] = []
    samples: list[np.ndarray] = []
    for label, raw in series.items():
        if isinstance(raw, tuple) and len(raw) == 3 and hasattr(raw[0], "analyze"):
            tree, events, frame = raw
            values = _solve_tree_series(tree, events, frame)
        else:
            values = _to_1d_float(raw)
        labels.append(_truncate_label(label, 36))
        samples.append(values[np.isfinite(values)])
    references = [(str(label), float(value)) for label, value in (reference_lines or {}).items()]
    references = [(label, value) for label, value in references if math.isfinite(value)]

    default_lo, default_hi = _auto_range(np.concatenate(samples), pad_frac=0.08)
    if references:
        reference_values = [value for _, value in references]
        margin = 0.05 * max(default_hi - default_lo, 1.0)
        default_lo = min(default_lo, min(reference_values) - margin)
        default_hi = max(default_hi, max(reference_values) + margin)
    edges, eff_x_range = _resolve_1d_edges(bins, x_range, (default_lo, default_hi))

    n_series = len(samples)
    show_ratio = bool(ratio) and n_series >= 2
    use_sidebar = _needs_sidebar_legend(labels, 34)
    height = 700.0 if show_ratio else 580.0
    fig = _make_figure(
        hf,
        experiment,
        status,
        lumi,
        width=1120.0 if use_sidebar else 840.0,
        height=min(max(height, 40.0 * n_series + 180.0), 1100.0) if use_sidebar else height,
        suptitle=title if show_ratio else None,
    )
    if y_title is None:
        y_title = "Normalized events / bin" if normalize else "Events / bin"
    main = fig.panel(
        id="main",
        title=None if show_ratio else title,
        x_title=x_title,
        y_title=y_title,
        x_range=eff_x_range,
        edges=edges,
        grid=True,
        grid_style="dotted",
        height=3.0,
    )

    histograms: list[np.ndarray] = []
    total_under = 0
    total_over = 0
    for idx, (label, values) in enumerate(zip(labels, samples)):
        frac, n_under, n_over = _fraction_hist(values, edges)
        total_under += n_under
        total_over += n_over
        histograms.append(frac if normalize else frac * len(values))
        _add_step_overlay(
            main,
            histograms[-1],
            edges,
            label=label,
            series=idx,
            fill_alpha=0.14 if n_series <= 5 else 0.07,
            line_width=2.2 if n_series <= 6 else 1.8,
        )

    note = _under_over_note(total_under, total_over)
    max_y = float(np.max(histograms))
    if max_y > 0.0:
        if use_sidebar:
            headroom = 1.28 if note else 1.24
        else:
            headroom = _dynamic_headroom(n_series, has_left_badge=bool(note))
        main.set_y_axis(range=(0.0, max_y * headroom))
    else:
        main.set_y_axis(range=(0.0, 1.0))
        _add_center_note(main, "No finite events in range")
    _add_text_box(main, [note], size=0.026, bg_alpha=0.86, **_NOTE_STYLE)
    _add_reference_lines(main, references, eff_x_range)

    legend_size = 0.025 if _is_crowded_legend(labels, 28) else 0.029
    _set_legend(main, "top-right", legend_size, visible=not use_sidebar)
    if use_sidebar:
        _add_sidebar_legend(fig, "Rules", n_series, width_frac=0.30, sizes=(0.024, 0.020))

    if show_ratio:
        pad = fig.panel(
            id="ratio",
            x_title=x_title,
            y_title="Rule / Baseline",
            x_range=eff_x_range,
            y_range=_validate_range("ratio_range", ratio_range),
            edges=edges,
            grid_y=True,
            grid_style="dotted",
            header=False,
            height=1.0,
        )
        pad.legend(pos="none")
        pad.add_hline(1.0, color="#444444", style="dashed", width=1.3, zorder=1.0)
        for _, value in references:
            pad.add_vline(value, color="#222222", style="dashed", width=1.1, zorder=1.5)

        baseline = histograms[0]
        has_baseline = baseline > 0.0  # The ratio line breaks where the baseline is empty.
        for idx in range(1, n_series):
            relative = np.divide(histograms[idx], baseline, out=np.full(len(baseline), np.nan), where=has_baseline)
            if np.any(has_baseline):
                color, line_style = _series_look(idx)
                pad.add_curve(
                    np.repeat(edges, 2)[1:-1],
                    np.repeat(relative, 2),
                    color=color,
                    style=line_style,
                    width=2.0,
                    round=False,
                    zorder=4.0 + 0.2 * idx,
                )

    return _maybe_save(fig, out, dpi)


def _default_correlation_fields(source: Any) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return the available ``(field, label)`` pairs of the Mass/ISR block and of the angular block."""
    mass_fields = [
        ("pt_isr", "p_{T}^{ISR}"),
        ("r_isr", "R_{ISR}"),
        ("m_perp", "M_{#perp}"),
        ("gamma_t", "#gamma_{#perp}"),
    ]
    angular_fields = [
        ("cos_cm", "cos#theta_{CM}"),
        ("cos_s", "cos#theta_{S}"),
        ("dphi_cm_i", "#Delta#phi_{CM,I}"),
    ]
    mass_block = [pair for pair in mass_fields if _has_field(source, pair[0])]
    angular_block = [pair for pair in angular_fields if _has_field(source, pair[0])]
    if not angular_block and _has_field(source, "dphi_met_v"):
        angular_block = [("dphi_met_v", "#Delta#phi_{MET,V}")]
    if not mass_block and not angular_block:
        raise ValueError(
            "correlation_matrix found none of the default observable fields in result; "
            "pass explicit observables={...} instead"
        )
    return mass_block, angular_block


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
    corr_method = method.strip().lower()
    if corr_method not in ("pearson", "spearman"):
        raise ValueError(f"method must be 'pearson' or 'spearman' (got {method!r})")

    source = _normalize_result_source(result)
    block_ends: list[int] = []
    if isinstance(observables, Mapping):
        labels = [str(label) for label in observables]
        columns = [_to_1d_float(raw) for raw in observables.values()]
    else:
        if source is None:
            raise ValueError(
                "correlation_matrix requires result or explicit observables={...}"
                if observables is None
                else "correlation_matrix requires a result object when observables is a sequence of "
                "(field, label) pairs"
            )
        if observables is None:
            mass_block, angular_block = _default_correlation_fields(source)
            block_ends.append(len(mass_block))
            fields = mass_block + angular_block
        else:
            fields = list(observables)
        labels = [str(label) for _, label in fields]
        columns = [_to_1d_float(_get_field(source, name)) for name, _ in fields]

    for label, column in zip(labels, columns):
        if len(column) != len(columns[0]):
            raise ValueError(
                f"Observable {label!r} length ({len(column)}) != first observable length ({len(columns[0])})"
            )

    # Filter columns (and traces below) to valid events.
    valid = _valid_flags(source)
    if valid is None:
        valid = np.ones(len(columns[0]) if columns else len(traces or ()), dtype=np.bool_)
    n_valid = int(np.count_nonzero(valid))
    if columns:
        n_events = len(columns[0])
        if n_events == len(valid):
            columns = [column[valid] for column in columns]
        elif not (isinstance(observables, Mapping) and n_events == n_valid):  # Arrays may be filtered already.
            raise ValueError(
                f"Observable length ({n_events}) matches neither total events ({len(valid)}) "
                f"nor valid events ({n_valid}) in result.valid"
            )

    if traces is not None:
        if len(traces) == len(valid):
            traces = [trace for trace, is_valid in zip(traces, valid) if is_valid]
        elif len(traces) != n_valid:
            raise ValueError(
                f"traces length ({len(traces)}) must match either total events ({len(valid)}) "
                f"or valid events ({n_valid})"
            )
        margins = [_finite_or_none(trace.runner_up_margin) for trace in traces]
        block_ends.append(len(labels))
        labels += ["M_{I}", "log_{10} margin"]
        columns += [
            np.asarray([trace.m_i for trace in traces], dtype=np.float64),
            np.asarray([math.nan if m is None else math.log10(max(m, 1e-6)) for m in margins], dtype=np.float64),
        ]

    n_obs = len(labels)
    if n_obs == 0:
        raise ValueError("correlation_matrix requires at least one observable")
    if dividers is None:
        dividers = sorted(set(block_ends))
    dividers = [int(d) for d in dividers if 0 < int(d) < n_obs]
    disp_labels = [_truncate_label(label, 26) for label in labels]
    matrix = _compute_correlation_matrix(columns, corr_method)

    # Scale canvas and cell annotations gracefully from 2x2 up to dense 20x20+ matrices.
    cell_px = 68.0 if n_obs <= 10 else (56.0 if n_obs <= 16 else 44.0)
    max_label_len = max(len(label) for label in disp_labels)
    label_margin = min(140.0, max(0.0, (max_label_len - 10) * 6.5))
    spec: dict[str, Any] = {
        "experiment": experiment,
        "width": min(1600.0, max(660.0, cell_px * n_obs + 250.0 + label_margin)),
        "height": min(1450.0, max(580.0, cell_px * n_obs + 210.0 + label_margin * 0.8)),
        "x_labels": disp_labels,
        "y_labels": disp_labels,
        "values": matrix,
        "palette": palette,
        "z_range": [-1.0, 1.0],
        "z_levels": [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "z_title": "Pearson r" if corr_method == "pearson" else "Spearman #rho",
        "annotate": n_obs <= 16,
        "fmt": ".2f" if n_obs <= 12 else ".1f",
    }
    if n_obs <= 10 and max_label_len <= 18:
        spec["x_label_angle"] = -45.0 if n_obs >= 5 else 0.0
    if dividers:
        spec["dividers_x"] = spec["dividers_y"] = dividers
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
    if status is None and experiment == "none":
        status = ""
    for key, value in (("status", status), ("lumi_label", lumi), ("title", title)):
        if value is not None:
            spec[key] = value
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
    edge_quantity = quantity.strip().lower()
    if edge_quantity not in ("gamma", "beta"):
        raise ValueError(f"quantity must be 'gamma' or 'beta' (got {quantity!r})")
    warn_level = _finite_or_none(warn_gamma) if edge_quantity == "gamma" else None
    per_frame, n_dropped = _collect_edge_boosts(traces, frames, edge_quantity)

    legend_labels = [label for label, values in per_frame if len(values) > 0]
    if warn_level is not None:
        legend_labels.append(f"#gamma > {warn_level:g}")
    n_rows = len(legend_labels)
    use_sidebar = _needs_sidebar_legend(legend_labels, 26)
    fig = _make_figure(
        hf,
        experiment,
        status,
        lumi,
        width=1120.0 if use_sidebar else 820.0,
        height=min(max(580.0, 42.0 * n_rows + 140.0), 1100.0) if use_sidebar else 580.0,
    )
    _populate_boost_ladder(
        fig.panel(id="boost_ladder", title=title),
        per_frame,
        n_dropped,
        quantity=edge_quantity,
        bins=bins,
        x_range=x_range,
        log_x=log_x,
        log_y=log_y,
        warn_gamma=warn_level,
        external_legend=use_sidebar,
    )
    if use_sidebar:
        _add_sidebar_legend(fig, "Tree Edges", n_rows)
    return _maybe_save(fig, out, dpi)


def _populate_shift_panel(
    panel: Any,
    shifts: Sequence[float],
    *,
    title: str,
    x_title: str,
    x_range: tuple[float, float] | None,
    range_name: str,
    default_range: tuple[float, float],
    bins: int | Sequence[float],
    color: str,
    empty_text: str,
) -> None:
    values = np.asarray(shifts, dtype=np.float64)
    values = values[np.isfinite(values)]
    lo, hi = default_range
    if len(values) > 0 and not np.any((values >= lo) & (values <= hi)):
        auto_lo, auto_hi = _auto_range(values, pad_frac=0.08)
        default_range = _include_zero(auto_lo, auto_hi)
    edges, (x_lo, x_hi) = _resolve_1d_edges(bins, x_range, default_range, range_name=range_name)

    panel.set_title(title)
    _set_axes(panel, x_title, (x_lo, x_hi))
    panel.legend(pos="none")
    if x_lo <= 0.0 <= x_hi:
        panel.add_vline(0.0, color="#BD1F01", style="dashed", width=1.6, zorder=7.0)
    if len(values) == 0:
        _mark_empty(panel, empty_text)
        return
    _add_summary_histogram(
        panel,
        values,
        edges,
        color=color,
        headroom=1.48,
        text_size=0.029,
        first_line=f"n = {len(values)}",
        compact=False,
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
    risr_bins, mperp_bins = _resolve_pair_bins_spec(bins)

    risr_shifts: list[float] = []
    mperp_shifts: list[float] = []
    for trace in traces:
        if getattr(trace, "n_recorded_candidates", 0) <= rank:
            continue
        winner = trace.observables()
        try:
            alternative = trace.select_candidate(rank).observables()
        except ValueError:
            # Skip non-viable runner-up partitions (e.g. 0-lepton all-ISR partition leaving S empty).
            continue
        risr_shifts.append(alternative.r_isr - winner.r_isr)
        if winner.m_perp > 0.0:
            mperp_shifts.append((alternative.m_perp - winner.m_perp) / winner.m_perp)

    fig = _make_figure(
        hf, experiment, status, lumi, width=1180.0, height=490.0, suptitle=title, grid_header=True
    )
    risr_panel, mperp_panel = fig.grid(1, 2, col_gap=26.0)
    _populate_shift_panel(
        risr_panel,
        risr_shifts,
        title=f"R_{{ISR}} shift (rank {rank} vs winner)",
        x_title=f"#Delta R_{{ISR}} = R_{{ISR}}^{{({rank})}} #minus R_{{ISR}}^{{(win)}}",
        x_range=risr_range,
        range_name="risr_range",
        default_range=(-0.4, 0.4),
        bins=risr_bins,
        color=_PALETTE[0],
        empty_text=f"No events with > {rank} candidates",
    )
    _populate_shift_panel(
        mperp_panel,
        mperp_shifts,
        title=f"Relative M_{{#perp}} shift (rank {rank} vs winner)",
        x_title="#Delta M_{#perp} / M_{#perp}^{(win)}",
        x_range=mperp_rel_range,
        range_name="mperp_rel_range",
        default_range=(-1.0, 1.0),
        bins=mperp_bins,
        color=_PALETTE[2],
        empty_text=f"No events with > {rank} candidates",
    )
    return _maybe_save(fig, out, dpi)


_OVERVIEW_BINS: dict[str, Any] = {
    "plateau": (28, 28),
    "margin": 26,
    "m_perp": 28,
    "angular": 24,
    "boost": 28,
    "asymmetry": 28,
}


def _resolve_overview_bins(bins: Any) -> dict[str, Any]:
    """Complete the ``bins`` option of :func:`overview` to one bin spec per panel."""
    if bins is None:
        return _OVERVIEW_BINS
    if _is_bin_count(bins):
        return dict.fromkeys(_OVERVIEW_BINS, _validate_bin_count(bins))
    if not isinstance(bins, Mapping):
        raise TypeError("overview bins must be None, an int, or a mapping of panel names to bin specs")
    unknown = set(bins) - set(_OVERVIEW_BINS)
    if unknown:
        raise ValueError(
            f"Unknown overview bins keys {sorted(unknown, key=str)!r}; valid keys are {sorted(_OVERVIEW_BINS)!r}"
        )
    return {**_OVERVIEW_BINS, **bins}


def _populate_mperp_by_gamma(panel: Any, source: Any, bins: Any) -> None:
    """Draw ``M_perp`` for all events and split at ``gamma_perp = 0.75``."""
    panel.set_title("Transverse Mass & Boost Scale")
    m_perp, gamma_t = _valid_columns(source, "m_perp", "gamma_t")
    default_range = _auto_range(m_perp, percentiles=(1.0, 98.0), pad_frac=0.05, clamp_min=0.0, fallback=(0.0, 500.0))
    edges, x_range = _resolve_1d_edges(bins, None, default_range, bins_name="bins['m_perp']")
    _set_axes(panel, "M_{#perp} [GeV]", x_range)
    if len(m_perp) == 0:
        _mark_empty(panel, "No valid events")
        return

    slices = [
        (f"All (med #gamma_{{#perp}} = {np.median(gamma_t):.2f})", m_perp),
        ("#gamma_{#perp} < 0.75", m_perp[gamma_t < 0.75]),
        ("#gamma_{#perp} #geq 0.75", m_perp[gamma_t >= 0.75]),
    ]
    note = ""
    max_y = 0.0
    for idx, (label, values) in enumerate(slices):
        if len(values) == 0:
            continue
        frac, n_under, n_over = _fraction_hist(values, edges)
        max_y = max(max_y, float(np.max(frac)))
        if idx == 0:
            note = _under_over_note(n_under, n_over, compact=True)
        _add_step_overlay(panel, frac, edges, label=label, series=idx, fill_alpha=0.14 if idx == 0 else 0.10)
    panel.set_y_axis(range=(0.0, max(max_y * (1.85 if note else 1.75), 0.1)))
    _add_text_box(panel, [note], size=0.024, bg_alpha=0.86, **_NOTE_STYLE)
    _set_legend(panel, "top-right", 0.026)


def _populate_scale_fallback(panel: Any, source: Any, bins: Any) -> None:
    """Fallback panel drawing the first available mass, boost, or momentum scale when ``m_perp``/``gamma_t`` are absent."""
    scales = [
        ("m_perp", "M_{#perp} [GeV]", "Transverse Mass Scale", 500.0),
        ("gamma_t", "#gamma_{#perp}", "Transverse Boost Scale", 2.0),
        ("m_s", "M_{S} [GeV]", "S-Frame Mass Scale", 500.0),
        ("m_cm", "M_{CM} [GeV]", "CM Mass Scale", 1000.0),
        ("pt_s", "p_{T}^{S} [GeV]", "S-Frame p_{T} Scale", 500.0),
        ("pt_cm", "p_{T}^{CM} [GeV]", "CM p_{T} Scale", 500.0),
    ]
    available = [scale for scale in scales if _has_field(source, scale[0])]
    if not available:
        panel.set_title("Transverse Mass & Boost Scale")
        _set_axes(panel, "M_{#perp} [GeV]", (0.0, 1.0))
        _mark_empty(panel, "M_{#perp} / #gamma_{#perp} not in result")
        return

    field, x_title, title, empty_max = available[0]
    panel.set_title(title)
    (values,) = _valid_columns(source, field)
    default_range = _auto_range(
        values, percentiles=(1.0, 98.0), pad_frac=0.05, clamp_min=0.0, fallback=(0.0, empty_max)
    )
    edges, x_range = _resolve_1d_edges(bins, None, default_range, bins_name="bins['m_perp']")
    _set_axes(panel, x_title, x_range)
    if len(values) == 0:
        _mark_empty(panel, "No valid events")
        return
    panel.legend(pos="none")
    _add_summary_histogram(
        panel, values, edges, color=_PALETTE[0], fill_alpha=0.18, headroom=1.48, text_size=0.027, formats=(".2f", ".2f")
    )


def _populate_angular_panel(panel: Any, source: Any, bins: Any) -> None:
    """Draw the available decay and azimuthal angles, which are flat for decorrelated events."""
    panel.set_title("Angular Decorrelation")
    distributions: list[tuple[str, np.ndarray]] = []
    has_cos = _has_field(source, "cos_cm") and _has_field(source, "cos_s")
    if has_cos:
        distributions.append(("cos#theta_{CM}", _valid_columns(source, "cos_cm")[0]))
        distributions.append(("cos#theta_{S}", _valid_columns(source, "cos_s")[0]))

    dphi_title = ""
    x_title = "cos#theta  or  #Delta#phi / #pi"
    if _has_field(source, "dphi_cm_i"):
        dphi_title = "#Delta#phi_{CM,I} / #pi"
        dphi = _valid_columns(source, "dphi_cm_i")[0] / math.pi
    elif _has_field(source, "dphi_met_v"):
        # dphi_met_v is signed in [-pi, pi]; take abs() so negative angles are preserved on [0, 1].
        dphi_title, x_title = "|#Delta#phi_{MET,V}| / #pi", "cos#theta  or  |#Delta#phi| / #pi"
        dphi = np.abs(_valid_columns(source, "dphi_met_v")[0]) / math.pi
    if dphi_title:
        distributions.append((dphi_title + " (0.5#times)" if has_cos else dphi_title, dphi))
    if not has_cos:
        x_title = dphi_title or "Angular observable"

    edges, x_range = _resolve_1d_edges(
        bins, None, (-1.0, 1.0) if has_cos else (0.0, 1.0), bins_name="bins['angular']"
    )
    _set_axes(panel, x_title, x_range, "Probability density", x_label_size=0.028)

    max_y = 0.0
    for idx, (label, values) in enumerate(distributions):
        hist_edges, scale = edges, 1.0
        if has_cos and idx == 2:
            # Delta phi / pi fills only [0, 1]: scale by 0.5 so a uniform distribution there aligns with
            # the density 0.5 of a uniform cos(theta) on [-1, 1].
            hist_edges, scale = np.linspace(0.0, 1.0, max(2, (len(edges) - 1) // 2) + 1), 0.5
        counts, _ = np.histogram(values, bins=hist_edges)
        if np.any(counts):
            density = scale * (counts / np.diff(hist_edges) / counts.sum())
            max_y = max(max_y, float(np.max(density)))
            _add_step_overlay(panel, density, hist_edges, label=label, series=idx, fill_alpha=0.14)

    if max_y == 0.0:
        _mark_empty(panel, "No valid angular samples")
        return
    uniform = 0.5 if has_cos else 1.0
    panel.add_hline(uniform, color="#666666", style="dashed", width=1.2, zorder=2.0)
    panel.set_y_axis(range=(0.0, max(max_y * 1.55, uniform * 1.8)))
    _set_legend(panel, "top-left", 0.025)


def _populate_mass_asymmetry(panel: Any, source: Any, bins: Any) -> None:
    """Draw the relative mass difference between the two hemispheres."""
    panel.set_title("Hemisphere Mass Asymmetry")
    x_title = "Hemisphere mass asymmetry"
    m_a = m_b = np.empty(0)
    for a, b in (("X2a", "X2b"), ("Pa", "Pb")):
        if _has_field(source, f"m_{a.lower()}") and _has_field(source, f"m_{b.lower()}"):
            m_a, m_b = _valid_columns(source, f"m_{a.lower()}", f"m_{b.lower()}")
            x_title = f"(M_{{{a}}} #minus M_{{{b}}}) / (M_{{{a}}} + M_{{{b}}})"
            break
    total = m_a + m_b
    has_mass = total > 0.0
    asymmetry = (m_a[has_mass] - m_b[has_mass]) / total[has_mass]

    edges, x_range = _resolve_1d_edges(bins, None, (-1.0, 1.0), bins_name="bins['asymmetry']")
    _set_axes(panel, x_title, x_range, x_label_size=0.028)
    panel.legend(pos="none")
    panel.add_vline(0.0, color="#BD1F01", style="dashed", width=1.5, zorder=7.0)
    if len(asymmetry) == 0:
        _mark_empty(panel, "No valid hemisphere masses")
        return
    _add_summary_histogram(panel, asymmetry, edges, color=_PALETTE[3], headroom=1.46, text_size=0.028)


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
    panel_bins = _resolve_overview_bins(bins)
    source = _normalize_result_source(result)  # Evaluates trace.observables() once for all panels.
    fig = _make_figure(
        hf, experiment, status, lumi, width=1260.0, height=940.0, suptitle=title, grid_header=True
    )
    plateau_panel, top_right, angular_panel, bottom_right = fig.grid(2, 2, col_gap=26.0, row_gap=38.0)

    plateau_panel.set_title("ISR Recoil Plateau")
    pt_isr, r_isr = _valid_columns(source, "pt_isr", "r_isr")
    _populate_isr_plateau(
        plateau_panel,
        pt_isr,
        r_isr,
        bins=panel_bins["plateau"],
        profile_bins=profile_bins,
        reference_ratio=reference_ratio,
        compact=True,
    )
    _populate_angular_panel(angular_panel, source, panel_bins["angular"])

    if traces is not None:
        top_right.set_title("Combinatoric Decision Margin")
        _populate_combinatoric_margin(
            top_right, _collect_margin_groups(traces), bins=panel_bins["margin"], compact=True
        )
        bottom_right.set_title("Frame Boost Ladder")
        per_frame, n_dropped = _collect_edge_boosts(traces, ("CM", "S", "X2a", "X2b"), "gamma")
        _populate_boost_ladder(bottom_right, per_frame, n_dropped, bins=panel_bins["boost"], compact=True)
    else:
        if _has_field(source, "m_perp") and _has_field(source, "gamma_t"):
            _populate_mperp_by_gamma(top_right, source, panel_bins["m_perp"])
        else:
            _populate_scale_fallback(top_right, source, panel_bins["m_perp"])
        _populate_mass_asymmetry(bottom_right, source, panel_bins["asymmetry"])
    return _maybe_save(fig, out, dpi)


# ---------------------------------------------------------------------------
# Static Decay Tree & Jigsaw Schematic (`tree_diagram`)
# ---------------------------------------------------------------------------


class _BoxStyle(NamedTuple):
    """Visual styling for a frame node or group badge; *label* appears in the sidebar frame key."""

    fill: str
    border: str
    text: str
    edge_style: str = "solid"
    edge_width: float = 1.9
    label: str = ""


_TREE_FRAME_STYLES: dict[str, _BoxStyle] = {
    "Lab": _BoxStyle("#1E293B", "#0F172A", "#FFFFFF", edge_width=2.0, label="Lab frame"),
    "Decay": _BoxStyle("#E8F1FA", "#2563EB", "#0F294A", label="Decay frame"),
    "SelfAssembling": _BoxStyle("#FEF3C7", "#D97706", "#78350F", "dashed", label="Self-assembling (dashed)"),
    "Visible": _BoxStyle("#DCFCE7", "#15803D", "#14532D", label="Visible leaf"),
    "Invisible": _BoxStyle("#F3E8FF", "#7E22CE", "#4C1D95", "dashed", label="Invisible leaf (dashed)"),
}

_COMB_GROUP_STYLES = (
    _BoxStyle("#CCFBF1", "#0F766E", "#134E4A", edge_width=1.2),  # teal
    _BoxStyle("#DBEAFE", "#1D4ED8", "#1E3A8A", edge_width=1.2),  # royal blue
    _BoxStyle("#FFEDD5", "#C2410C", "#7C2D12", edge_width=1.2),  # burnt orange
    _BoxStyle("#FCE7F3", "#BE185D", "#831843", edge_width=1.2),  # magenta
    _BoxStyle("#ECFCCB", "#4D7C0F", "#365314", edge_width=1.2),  # olive
)

_INV_GROUP_STYLES = (
    _BoxStyle("#F3E8FF", "#7E22CE", "#581C87", edge_width=1.2),  # purple
    _BoxStyle("#E0E7FF", "#4338CA", "#312E81", edge_width=1.2),  # indigo
    _BoxStyle("#FAE8FF", "#A21CAF", "#701A75", edge_width=1.2),  # plum
)


def _extract_topology(tree: Any) -> Mapping[str, Any]:
    """Extract the static topology mapping of a ``LabTree`` or ``TreeBuilder``, or check a given one."""
    if isinstance(tree, Mapping):
        if "frames" not in tree or "lab_frame" not in tree:
            raise ValueError("Topology mapping must contain 'lab_frame' and 'frames' keys")
        return tree
    built = tree.build() if hasattr(tree, "build") else tree
    if hasattr(built, "topology"):
        return built.topology()
    raise TypeError(
        "tree_diagram expects a hep_rjr.LabTree, hep_rjr.TreeBuilder, or LabTree.topology() dict "
        f"(got {type(tree).__name__})"
    )


def _layout_topology_tree(
    frames_by_id: Mapping[int, Mapping[str, Any]], lab_id: int
) -> tuple[dict[int, int], dict[int, float], int]:
    """Return the depth and the horizontal slot of every reachable frame, and the number of slots.

    Every leaf gets a slot of its own; parents are centered above their children.
    """
    depths: dict[int, int] = {}
    children: dict[int, list[int]] = {}

    def assign_depth(frame_id: int, depth: int) -> None:
        depths[frame_id] = depth
        listed = frames_by_id[frame_id].get("children", ())
        children[frame_id] = [child for child in listed if child in frames_by_id and child not in depths]
        for child in children[frame_id]:
            if child not in depths:
                assign_depth(child, depth + 1)

    slots: dict[int, float] = {}
    n_leaves = 0

    def assign_slot(frame_id: int) -> float:
        nonlocal n_leaves
        if children[frame_id]:
            child_slots = [assign_slot(child) for child in children[frame_id]]
            slots[frame_id] = 0.5 * (min(child_slots) + max(child_slots))
        else:
            slots[frame_id] = float(n_leaves)
            n_leaves += 1
        return slots[frame_id]

    assign_depth(lab_id, 0)
    assign_slot(lab_id)
    return depths, slots, n_leaves


def _frame_conditions(
    groups: Sequence[Mapping[str, Any]], frames_by_id: Mapping[int, Mapping[str, Any]], *, space: str = ""
) -> dict[int, str]:
    """Format per-frame group constraints as multiplicity (``#geq1``, ``=2``) or mass (``m#geq50``) tags.

    *space* is inserted between the relation symbol and the count for multiplicity constraints.
    """
    conditions: dict[int, str] = {}
    for group in groups:
        frame_ids = group.get("frames", ())
        if group.get("kind") == "Combinatoric":
            for frame_id, constraint in zip(frame_ids, group.get("constraints", ())):
                relation = "=" if constraint.get("exclusive") else "#geq"
                conditions[frame_id] = f"{relation}{space}{constraint.get('min_elements', 0)}"
        elif group.get("kind") == "Invisible":
            for frame_id in frame_ids:
                min_mass = frames_by_id.get(frame_id, {}).get("min_mass", 0.0)
                if min_mass > 0.0:
                    conditions[frame_id] = f"m#geq{min_mass:g}"
                elif min_mass < 0.0:
                    conditions[frame_id] = "m<0"
    return conditions


def _group_note_lines(
    groups: Sequence[Mapping[str, Any]], frames_by_id: Mapping[int, Mapping[str, Any]], *, show_constraints: bool
) -> list[str]:
    """List every group with its member frames for the sidebar."""
    conditions = _frame_conditions(groups, frames_by_id, space=" ") if show_constraints else {}
    lines = ["#bf{Groups & Constraints}"]
    for group in groups:
        members: list[str] = []
        for frame_id in group.get("frames", ()):
            if frame_id in frames_by_id:
                member = _truncate_label(frames_by_id[frame_id].get("name", frame_id), 14)
                members.append(f"{member} ({conditions[frame_id]})" if frame_id in conditions else member)
        if len(members) > 6:
            members[5:] = [f"... (+{len(members) - 5})"]
        member_text = ", ".join(members) if members else "(empty)"

        tag = "Comb" if group.get("kind") == "Combinatoric" else "Inv"
        name = _truncate_label(group.get("name", f"G{group['id']}"), 24)
        heading = f"#bf{{{name}}} [{tag}]"
        if len(groups) > 6:
            lines.append(f"{heading}: {member_text}")
        else:
            lines += [heading, f"   {member_text}"]
    return lines


def _jigsaw_note_lines(
    execution_order: Sequence[int],
    jigsaws_by_id: Mapping[int, Mapping[str, Any]],
    groups_by_id: Mapping[int, Mapping[str, Any]],
    frames_by_id: Mapping[int, Mapping[str, Any]],
) -> list[str]:
    """List the jigsaws in execution order, each followed by the nested jigsaws it executes, for the sidebar."""
    lines = ["#bf{Jigsaw Execution Schedule}"]
    shown: set[int] = set()

    def format_slots(slots: Sequence[Sequence[int]]) -> str:
        parts: list[str] = []
        for slot in slots:
            names = [_truncate_label(frames_by_id[fid]["name"], 12) for fid in slot if fid in frames_by_id]
            if len(names) > 3:
                names[2:] = [f"+{len(names) - 2}"]
            if names:
                parts.append("{" + ", ".join(names) + "}")
        return " | ".join(parts)

    def add_jigsaw(jigsaw_id: int, step: int, callers: tuple[int, ...]) -> None:
        if jigsaw_id not in jigsaws_by_id or jigsaw_id in callers:
            return
        shown.add(jigsaw_id)
        jigsaw = jigsaws_by_id[jigsaw_id]
        indent = "  " * min(len(callers), 4)
        name = _truncate_label(jigsaw.get("name", f"J{jigsaw_id}"), 22)
        heading = f"{indent}#rightarrow {name}" if callers else f"#bf{{{step}. {name}}}"
        if jigsaw.get("group") in groups_by_id:
            heading += f"  [{_truncate_label(groups_by_id[jigsaw['group']]['name'], 14)}]"
        kind = jigsaw.get("kind", "") + (" (T)" if jigsaw.get("transverse") else "")

        if len(jigsaws_by_id) > 8:
            lines.append(f"{heading} ({kind})")
        else:
            slots = jigsaw.get("child_frames", ())
            split = format_slots(slots) if len(slots) >= 2 else ""
            lines.extend([heading, f"{indent}   {kind}" + (f": {split}" if split else "")])
        for nested_id in jigsaw.get("execute_jigsaws", ()):
            add_jigsaw(nested_id, step, (*callers, jigsaw_id))

    for step, jigsaw_id in enumerate(execution_order or jigsaws_by_id, start=1):
        add_jigsaw(jigsaw_id, step, ())
    if len(shown) < len(jigsaws_by_id):
        lines.append(f"Other registered: {len(jigsaws_by_id) - len(shown)}")
    if len(lines) > 26:
        lines[25:] = [f"... (+{len(lines) - 25} more lines)"]
    return lines


def _add_labelled_box(
    panel: Any,
    text: str,
    center: tuple[float, float],
    half_size: tuple[float, float],
    corner_radius: tuple[float, float],
    style: _BoxStyle,
    *,
    font_size: float,
    zorder: float,
) -> None:
    """Draw *text* in a rounded box given in data coordinates; the radii keep its corners round on the canvas."""
    (cx, cy), (half_w, half_h) = center, half_size
    rx, ry = min(corner_radius[0], half_w * 0.48), min(corner_radius[1], half_h * 0.48)
    polygon: list[list[float]] = []
    for quarter, (sign_x, sign_y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        start, stop = 0.5 * quarter * math.pi, 0.5 * (quarter + 1) * math.pi
        corner_x = cx + sign_x * half_w - sign_x * rx
        corner_y = cy + sign_y * half_h - sign_y * ry
        for step in range(7):
            angle = start + (stop - start) * (step / 6)
            polygon.append([corner_x + rx * math.cos(angle), corner_y + ry * math.sin(angle)])
    panel.add_band(
        polygon=polygon,
        color=style.fill,
        alpha=0.98,
        edge_color=style.border,
        edge_style=style.edge_style,
        edge_width=style.edge_width,
        zorder=zorder,
    )
    panel.add_annotation(
        text,
        cx,
        cy,
        coords="data",
        align="center",
        color=style.text,
        size=font_size,
        clip=True,
        zorder=zorder + 2.0,
    )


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
    topology = _extract_topology(tree)
    frames_by_id = {frame["id"]: frame for frame in topology["frames"]}
    groups_by_id = {group["id"]: group for group in topology.get("groups", ())}
    jigsaws_by_id = {jigsaw["id"]: jigsaw for jigsaw in topology.get("jigsaws", ())}
    groups = list(groups_by_id.values())
    lab_id = topology["lab_frame"]
    if not frames_by_id:
        raise ValueError("Tree topology contains no frames")
    if lab_id not in frames_by_id:
        raise ValueError(f"lab_frame {lab_id} not found in topology frames")

    depths, slots, n_leaves = _layout_topology_tree(frames_by_id, lab_id)
    max_depth = max(depths.values())
    n_levels = max_depth + 1

    # Build the sidebar notes early so the figure height accommodates deep trees AND long schedules.
    notes: list[list[str]] = []
    if show_groups and groups:
        notes.append(_group_note_lines(groups, frames_by_id, show_constraints=show_constraints))
    if show_jigsaws and jigsaws_by_id:
        order = topology.get("execution_order", ())
        notes.append(_jigsaw_note_lines(order, jigsaws_by_id, groups_by_id, frames_by_id))
    if not notes:
        notes.append(
            [
                "#bf{Topology Summary}",
                f"Frames: {len(depths)} (depth {max_depth})",
                f"Groups: {len(groups)}  |  Jigsaws: {len(jigsaws_by_id)}",
            ]
        )
    n_note_lines = sum(2 + sum(math.ceil(len(line) / 34.0) for line in lines) for lines in notes)
    kinds = {frames_by_id[frame_id].get("kind") for frame_id in depths}
    key_styles = [style for kind, style in _TREE_FRAME_STYLES.items() if kind in kinds]

    # Dynamic canvas sizing so wide/deep/jigsaw-heavy trees stay crisp and unclipped.
    sidebar_frac = 0.31 if n_leaves <= 8 else (0.28 if n_leaves <= 12 else 0.25)
    tree_w = min(1420.0, max(680.0, 122.0 * n_leaves + 90.0))
    total_w = min(1850.0, tree_w / (1.0 - sidebar_frac))
    note_size = 0.022 if n_note_lines <= 18 else (0.019 if n_note_lines <= 26 else 0.017)
    sidebar_h = (36.0 + 23.0 * len(key_styles)) + (n_note_lines * (note_size * 680.0 * 1.48) + 84.0)
    total_h = min(1550.0, max(560.0, 118.0 * n_levels + 110.0, sidebar_h + 70.0))
    # Estimated size of the drawing area, for converting between pixels and data coordinates.
    panel_w = total_w * (1.0 - sidebar_frac) * 0.84
    panel_h = total_h * 0.84

    if title is None:
        title = f"RJR Decay Tree ({len(depths)} frames, {len(jigsaws_by_id)} jigsaws)"
    fig = _make_figure(
        hf, experiment, status, lumi, width=total_w, height=total_h, suptitle=title, grid_header=True
    )
    panel = fig.panel(
        id="tree_diagram",
        x_range=(0.0, 1.0),
        y_range=(0.0, 1.0),
        categories=[""],
        show_x_labels=False,
        y_categories=[f"Depth {depth}" for depth in range(max_depth, 0, -1)] + ["Lab"],
    )
    panel.set_grid(x=False, y=False)
    panel.legend(pos="none")

    # Subtle alternating depth guide stripes to aid visual reading of wide trees.
    row_h = 1.0 / n_levels
    for depth in range(1, n_levels, 2):
        stripe = (max_depth - depth) * row_h
        panel.add_hspan(stripe, stripe + row_h, color="#F8FAFC", alpha=0.85, zorder=0.2)

    x_pad = max(0.045, min(0.14, 0.5 / n_leaves))
    usable_w = 1.0 - 2.0 * x_pad
    coords: dict[int, tuple[float, float]] = {}
    xs_by_depth: list[list[float]] = [[] for _ in range(n_levels)]
    for frame_id, depth in depths.items():
        x = x_pad + ((slots[frame_id] + 0.5) / n_leaves) * usable_w
        coords[frame_id] = (x, (max_depth - depth) * row_h + 0.58 * row_h)
        xs_by_depth[depth].append(x)

    # Size the non-overlapping node boxes independently per depth level so upper levels with wide
    # spacing aren't artificially squeezed by dense leaf layers.
    spacings: list[float] = []
    half_sizes: list[tuple[float, float]] = []
    for xs in xs_by_depth:
        xs.sort()
        spacing = min((right - left for left, right in zip(xs, xs[1:])), default=max(usable_w / n_leaves, 0.24))
        # Even tiny boxes must stay clear of each other and of the panel border.
        available = min(0.47 * spacing, xs[0] - 0.005, 0.995 - xs[-1])
        half_w = min(0.088, max(0.022, 0.41 * spacing), available)
        # Cap height relative to pixel width so dense 16-leaf nodes stay tidy rectangles.
        half_h_from_aspect = (0.78 * (2.0 * half_w * panel_w)) / (2.0 * panel_h)
        half_h = min(0.050, max(0.020, min(0.22 * row_h, half_h_from_aspect)))
        spacings.append(spacing)
        half_sizes.append((half_w, half_h))

    # 1. Orthogonal bus-style parent -> child connectors (zero crossing even at high fan-out).
    line: dict[str, Any] = {"color": "#475569", "width": 1.6}
    arrow_gap = 2.0 / panel_h
    for frame_id, (x, y) in coords.items():
        children = [child for child in frames_by_id[frame_id].get("children", ()) if child in coords]
        if not children:
            continue
        bottom = y - half_sizes[depths[frame_id]][1]
        child_tops = [(coords[child][0], coords[child][1] + half_sizes[depths[child]][1]) for child in children]
        arrow_starts = [(x, bottom)]
        if len(children) > 1:
            y_bus = bottom - 0.42 * max(bottom - max(top for _, top in child_tops), 0.02)
            bus_xs = [x, *(child_x for child_x, _ in child_tops)]
            panel.add_curve([x, x], [bottom, y_bus], round=False, zorder=4.5, **line)
            panel.add_curve([min(bus_xs), max(bus_xs)], [y_bus, y_bus], round=False, zorder=4.5, **line)
            arrow_starts = [(child_x, y_bus) for child_x, _ in child_tops]
        for (start_x, start_y), (child_x, top) in zip(arrow_starts, child_tops):
            panel.add_arrow(start_x, start_y, child_x, top + arrow_gap, coords="data", zorder=5.0, **line)

    # 2. Frame nodes + optional group membership pills in a distinct color per group.
    comb_styles, inv_styles = itertools.cycle(_COMB_GROUP_STYLES), itertools.cycle(_INV_GROUP_STYLES)
    group_styles = {
        group_id: next(inv_styles if group.get("kind") == "Invisible" else comb_styles)
        for group_id, group in sorted(groups_by_id.items())
    }
    conditions = _frame_conditions(groups, frames_by_id) if show_constraints else {}
    pill_half_h = min(0.021, 0.10 * row_h)
    for frame_id, (x, y) in coords.items():
        frame = frames_by_id[frame_id]
        half_w, half_h = half_sizes[depths[frame_id]]
        box_w = 2.0 * half_w * panel_w
        name = _format_frame_tlatex(str(frame.get("name", f"F{frame_id}")), max_chars=max(6, int(box_w / 5.2)))
        n_visible_chars = max(2, len(name.replace("_{", "").replace("}", "")))
        font_from_height = min(0.031, max(0.015, (2.0 * half_h * panel_h * 0.44) / total_h))
        font_from_width = (box_w * 0.80) / (n_visible_chars * 0.56 * total_h)
        _add_labelled_box(
            panel,
            f"#bf{{{name}}}",
            (x, y),
            (half_w, half_h),
            (7.0 / panel_w, 7.0 / panel_h),
            _TREE_FRAME_STYLES.get(frame.get("kind"), _TREE_FRAME_STYLES["Decay"]),
            font_size=max(0.012, min(font_from_height, font_from_width)),
            zorder=9.0,
        )

        group_id = frame.get("group")
        if not show_groups or group_id not in groups_by_id:
            continue
        pill_half_w = min(half_w * 1.06, 0.44 * spacings[depths[frame_id]])
        pill_w = 2.0 * pill_half_w * panel_w
        badge = str(groups_by_id[group_id].get("name", f"G{group_id}"))
        condition = conditions.get(frame_id, "")
        if condition.startswith("m"):  # A minimum mass is only shown if it fits.
            if pill_w >= (95.0 if condition == "m<0" else 100.0):
                badge += f" ({condition})"
        elif condition:
            badge += f" ({condition})" if pill_w >= 90.0 else f":{condition}"
        badge = _truncate_label(badge, max(6, int(pill_w / 5.4)))
        n_visible_chars = max(3, len(badge.replace("#geq", ">=")))
        font_from_width = (pill_w * 0.86) / (n_visible_chars * 0.54 * total_h)
        font_from_height = (2.0 * pill_half_h * panel_h * 0.64) / total_h
        _add_labelled_box(
            panel,
            badge,
            (x, (y - half_h) - 0.030 * row_h - pill_half_h),
            (pill_half_w, pill_half_h),
            (5.0 / panel_w, 5.0 / panel_h),
            group_styles[group_id],
            font_size=max(0.010, min(0.019, font_from_width, font_from_height)),
            zorder=9.5,
        )

    # 3. Right Sidebar: Frame Key + Groups & Constraints + Jigsaw Execution Schedule.
    sidebar = fig.sidebar_right(width_frac=sidebar_frac)
    sidebar.add_style_key(
        title="Frame Types",
        entries=[
            {
                "label": style.label,
                "fill": style.fill,
                "fill_alpha": 1.0,
                "fill_edge": style.border,
                "fill_edge_width": 1.6,
            }
            for style in key_styles
        ],
        frame=True,
        bg="#F8FAFC",
        alpha=1.0,
        size=0.022 if total_h <= 850.0 else 0.019,
    )
    for lines in notes:
        sidebar.add_note("\n".join(lines), bg="#F8FAFC", border="#CBD5E1", rx=6.0, size=note_size)
    return _maybe_save(fig, out, dpi)


# ---------------------------------------------------------------------------
# Truth-vs-Reco Diagnostic Plot Builders (`resolution_profile`, `combinatoric_efficiency`)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction of the regularized incomplete beta function (modified Lentz method)."""
    fpmin = 1.0e-300
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        a_2m = a + 2 * m
        even = m * (b - m) * x / ((a - 1.0 + 2 * m) * a_2m)
        d = 1.0 + even * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + even / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        odd = -(a + m) * (a + b + m) * x / (a_2m * (a + 1.0 + 2 * m))
        d = 1.0 + odd * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + odd / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3.0e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)`` in pure Python."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    prefactor = math.exp(log_beta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return prefactor * _betacf(a, b, x) / a
    return 1.0 - prefactor * _betacf(b, a, 1.0 - x) / b


def _invert_cdf(cdf: Callable[[float], float], probability: float, lo: float, hi: float) -> float:
    """Solve ``cdf(x) = probability`` for ``x`` in ``[lo, hi]`` by bisection."""
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < probability:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15:
            break
    return 0.5 * (lo + hi)


def _beta_ppf(probability: float, a: float, b: float) -> float:
    """Inverse of ``I_x(a, b)`` for ``probability`` in ``[0, 1]``."""
    if probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return 1.0
    return _invert_cdf(lambda x: _betainc(a, b, x), probability, 0.0, 1.0)


def _binomial_interval(
    k: int, n: int, *, confidence: float = 0.6826894921370859, method: str = "clopper-pearson"
) -> tuple[float, float]:
    """Compute the exact Clopper-Pearson or Wilson binomial confidence interval ``(lo, hi)`` for ``k / n``."""
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(int(k), int(n)))
    tail = 0.5 * (1.0 - confidence)
    if method == "wilson":
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        z = _invert_cdf(lambda x: 0.5 * (1.0 + math.erf(x * inv_sqrt2)), 1.0 - tail, -16.0, 16.0)
        z2 = z * z
        p = k / n
        denominator = 1.0 + z2 / n
        center = (p + 0.5 * z2 / n) / denominator
        half = (z * math.sqrt((p * (1.0 - p) + 0.25 * z2 / n) / n)) / denominator
        return (max(0.0, center - half), min(1.0, center + half))
    if method == "clopper-pearson":
        lo = 0.0 if k == 0 else (tail ** (1.0 / n) if k == n else _beta_ppf(tail, float(k), float(n - k + 1)))
        hi = 1.0 if k == n else (1.0 - tail ** (1.0 / n) if k == 0 else _beta_ppf(1.0 - tail, float(k + 1), float(n - k)))
        return (max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi)))
    raise ValueError(f"Unknown binomial interval method {method!r}")


# Percentiles of the 68% interval, the IQR and the median.
_RESOLUTION_PERCENTILES = (15.865525393145708, 25.0, 50.0, 75.0, 84.1344746068543)


def _populate_residual_histogram(
    panel: Any,
    residuals: np.ndarray,
    *,
    label: str,
    edges: np.ndarray,
    x_range: tuple[float, float],
    show_iqr: bool,
    show_68: bool,
) -> tuple[list[str], float]:
    """Draw the residual distribution; returns its summary lines and the automatic y-axis maximum."""
    x_lo, x_hi = x_range
    p16, p25, p50, p75, p84 = np.percentile(residuals, _RESOLUTION_PERCENTILES).tolist()
    n_legend_rows = 1
    for shown, lo, hi, alpha, span_label, zorder in (
        (show_68, p16, p84, 0.12, "68% interval (16#minus84%)", 1.0),
        (show_iqr, p25, p75, 0.24, "IQR (25#minus75%)", 1.5),
    ):
        lo, hi = max(x_lo, lo), min(x_hi, hi)
        if shown and lo < hi:
            panel.add_vspan(lo, hi, color=_PALETTE[0], alpha=alpha, label=span_label, zorder=zorder)
            n_legend_rows += 1
    if x_lo <= 0.0 <= x_hi:
        panel.add_vline(0.0, color="#444444", style="dashed", width=1.4, zorder=6.0)
    if x_lo <= p50 <= x_hi:
        panel.add_vline(p50, color="#BD1F01", style="solid", width=2.0, zorder=7.0)

    frac, n_under, n_over = _fraction_hist(residuals, edges)
    label = f"{_truncate_label(label, 26)} (n={len(residuals)})"
    _add_step_overlay(panel, frac, edges, label=label, fill_alpha=0.14)
    summary = [
        f"median = {p50:+.4g}",
        f"IQR = {p75 - p25:.4g}",
        f"#sigma_{{68}} = {0.5 * (p84 - p16):.4g}",
        _under_over_note(n_under, n_over),
    ]
    return summary, max(float(np.max(frac)) * _dynamic_headroom(n_legend_rows, has_left_badge=True), 0.1)


def _populate_resolution_bands(
    panel: Any,
    centers: list[float],
    profiles: Sequence[list[float]],
    *,
    show_iqr: bool,
    show_68: bool,
) -> None:
    """Draw the per-bin median with its percentile bands (an error bar if there is only one bin)."""
    q16, q25, q50, q75, q84 = profiles
    if show_68 and len(centers) == 1:
        panel.add_data(
            q50,
            x=centers,
            errors_lo=[q50[0] - q16[0]],
            errors_hi=[q84[0] - q50[0]],
            label="68% interval (16#minus84%)",
            color=_PALETTE[0],
            marker="circle",
            marker_size=0.9,
            clip_markers=True,
            zorder=5.0,
        )
    if show_68 and len(centers) >= 2:
        panel.add_band(
            centers,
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
    if show_iqr and len(centers) >= 2:
        panel.add_band(
            centers,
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
    panel.add_curve(
        centers,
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
    residual_mode = mode.strip().lower()
    if residual_mode not in ("relative", "residual"):
        raise ValueError(f"mode must be 'relative' or 'residual' (got {mode!r})")
    min_count = _validate_bin_count(min_bin_count, name="min_bin_count")

    reco_values = _to_1d_float(reco)
    truth_values = _to_1d_float(truth)
    if len(reco_values) != len(truth_values):
        raise ValueError(f"reco length ({len(reco_values)}) does not match truth length ({len(truth_values)})")
    keep = np.isfinite(reco_values) & np.isfinite(truth_values)
    if x is not None:
        x_values = _to_1d_float(x)
        if len(x_values) != len(reco_values):
            raise ValueError(f"x length ({len(x_values)}) does not match reco length ({len(reco_values)})")
        keep &= np.isfinite(x_values)

    dropped_note = ""
    if residual_mode == "relative":
        n_zero_truth = int(np.count_nonzero(keep & (truth_values == 0.0)))
        if n_zero_truth > 0:
            dropped_note = f"Dropped truth=0: {n_zero_truth}"
        keep &= truth_values != 0.0
    residuals = reco_values[keep] - truth_values[keep]
    residual_title = f"{var_label} #minus truth"
    if residual_mode == "relative":
        residuals /= truth_values[keep]
        residual_title = f"({residual_title}) / truth"
    is_finite = np.isfinite(residuals)
    residuals = residuals[is_finite]
    if y_range is not None:
        y_range = _validate_range("y_range", y_range)

    fig = _make_figure(hf, experiment, status, lumi, width=840.0, height=580.0)
    panel = fig.panel(id="resolution_profile", title=title)

    if x is None:
        auto_lo, auto_hi = _auto_range(residuals, pad_frac=0.10, fallback=(-1.0, 1.0))
        default_range = _include_zero(auto_lo, auto_hi)
        edges, eff_x_range = _resolve_1d_edges(bins, x_range, default_range)
        _set_axes(panel, residual_title, eff_x_range)
        if len(residuals) == 0:
            _mark_empty(panel, "No valid reco/truth pairs")
            if y_range is not None:
                panel.set_y_axis(range=y_range)
            return _maybe_save(fig, out, dpi)
        summary, y_max = _populate_residual_histogram(
            panel,
            residuals,
            label=var_label,
            edges=edges,
            x_range=eff_x_range,
            show_iqr=show_iqr,
            show_68=show_68,
        )
        panel.set_y_axis(range=y_range or (0.0, y_max))
        lines = [f"n = {len(residuals)}", *summary[:-1], dropped_note, summary[-1]]
        _add_text_box(panel, lines, size=0.026)
        _set_legend(panel, "top-right", 0.026)
        return _maybe_save(fig, out, dpi)

    # Profiled mode (bias and resolution bands vs kinematic variable x)
    x_values = x_values[keep][is_finite]
    default_range = _auto_range(x_values, percentiles=(0.0, 100.0), pad_frac=0.02)
    edges, eff_x_range = _resolve_1d_edges(bins, x_range, default_range)
    _set_axes(panel, x_label, eff_x_range, residual_title)

    # Select ONLY on x (do NOT filter on residuals / y_range before computing percentiles!).
    centers, profiles = _binned_percentiles(x_values, residuals, edges, _RESOLUTION_PERCENTILES, min_count)
    if y_range is None:
        y_range = (-1.0, 1.0)
        if centers:
            q16, q25, q50, q75, q84 = profiles
            lower, upper = (q16, q84) if show_68 else (q25, q75) if show_iqr else (q50, q50)
            lo, hi = min(0.0, *lower), max(0.0, *upper)
            span = max(hi - lo, 0.1)
            y_range = (lo - 0.18 * span, hi + 0.45 * span)
    panel.set_y_axis(range=y_range)
    if y_range[0] <= 0.0 <= y_range[1]:
        panel.add_hline(0.0, color="#444444", style="dashed", width=1.4, zorder=2.0)

    if centers:
        _populate_resolution_bands(panel, centers, profiles, show_iqr=show_iqr, show_68=show_68)
        p16, p50, p84 = np.percentile(residuals, [15.865525393145708, 50.0, 84.1344746068543])
        n_under, n_over = _count_outside(x_values, edges)
        lines = [
            f"n = {len(residuals)}",
            f"global med = {p50:+.4g}",
            f"global #sigma_{{68}} = {0.5 * (p84 - p16):.4g}",
            dropped_note,
            _under_over_note(n_under, n_over, prefix="x "),
        ]
        _add_text_box(panel, lines, size=0.025)
    else:
        _add_center_note(panel, "No populated profile bins in range")
    _set_legend(panel, "top-right", 0.026, visible=bool(centers))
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
    method = interval.strip().lower().replace("_", "-")
    if method not in ("clopper-pearson", "wilson"):
        raise ValueError(f"interval must be 'clopper-pearson' or 'wilson' (got {interval!r})")
    level = float(confidence)
    if not 0.0 < level < 1.0:
        raise ValueError(f"confidence must lie strictly in (0, 1) (got {confidence!r})")
    y_lo, y_hi = _validate_range("y_range", y_range)

    correct, present = _to_1d_flags(correct_mask, binary=True)
    x_values = _to_1d_float(x)
    if len(correct) != len(x_values):
        raise ValueError(f"correct_mask length ({len(correct)}) does not match x length ({len(x_values)})")
    keep = present & np.isfinite(x_values)
    correct, x_values = correct[keep], x_values[keep]
    default_range = _auto_range(x_values, percentiles=(0.0, 100.0), pad_frac=0.0, min_half_width=0.5)
    edges, (x_lo, x_hi) = _resolve_1d_edges(bins, x_range, default_range)

    centers: list[float] = []
    half_widths: list[float] = []
    efficiencies: list[float] = []
    ci_los: list[float] = []
    ci_his: list[float] = []
    for lo, hi, in_bin in _iter_bins(x_values, edges):
        n_events = int(np.count_nonzero(in_bin))
        if n_events == 0:
            continue
        n_correct = int(np.count_nonzero(correct & in_bin))
        ci_lo, ci_hi = _binomial_interval(n_correct, n_events, confidence=level, method=method)
        centers.append(0.5 * (lo + hi))
        half_widths.append(0.5 * (hi - lo))
        efficiencies.append(n_correct / n_events)
        ci_los.append(ci_lo)
        ci_his.append(ci_hi)

    fig = _make_figure(hf, experiment, status, lumi, width=840.0, height=580.0)
    panel = fig.panel(id="combinatoric_efficiency", title=title)
    _set_axes(panel, x_label, (x_lo, x_hi), y_label)
    panel.set_y_axis(range=(y_lo, y_hi))
    if y_lo <= 1.0 <= y_hi:
        panel.add_hline(1.0, color="#888888", style="dotted", width=1.1, zorder=1.5)

    level_text = f"{round(level * 100.0, 1):g}%"
    if show_band and len(centers) >= 2:
        panel.add_band(
            centers,
            ci_los,
            ci_his,
            label=f"{level_text} {'Wilson' if method == 'wilson' else 'Clopper#minusPearson'} band",
            color=_PALETTE[0],
            alpha=0.22,
            edge_color=_PALETTE[0],
            edge_style="solid",
            edge_width=0.9,
            zorder=3.0,
        )
    if centers:
        panel.add_data(
            efficiencies,
            x=centers,
            errors_lo=[max(0.0, eff - ci_lo) for eff, ci_lo in zip(efficiencies, ci_los)],
            errors_hi=[max(0.0, ci_hi - eff) for eff, ci_hi in zip(efficiencies, ci_his)],
            x_err=half_widths,
            label="Binned efficiency",
            color="#111111",
            marker="circle",
            marker_size=1.05,
            clip_markers=True,
            zorder=8.0,
        )
    reference = _finite_or_none(reference_efficiency)
    if reference is not None:
        panel.add_curve(
            [x_lo, x_hi],
            [reference, reference],
            label=_reference_label(reference_label, reference, 40),
            color="#BD1F01",
            width=1.8,
            style="dashed",
            zorder=7.0,
        )

    legend_pos = "bottom-right"
    n_total = len(x_values)
    if n_total > 0:
        n_correct = int(np.count_nonzero(correct))
        overall = n_correct / n_total
        ci_lo, ci_hi = _binomial_interval(n_correct, n_total, confidence=level, method=method)
        # Place the left stats card and right legend independently in the quieter half-corner.
        if efficiencies:
            middle = max(1, len(efficiencies) // 2)
            left = float(np.mean(efficiencies[:middle]))
            right = float(np.mean(efficiencies[middle:])) if middle < len(efficiencies) else left
        else:
            left = right = overall
        legend_pos = "bottom-right" if right >= 0.55 else "top-right"
        n_under, n_over = _count_outside(x_values, edges)
        lines = [
            f"Overall: {100.0 * overall:.1f}% ({n_correct}/{n_total})",
            f"{level_text} CI: [{100.0 * ci_lo:.1f}%, {100.0 * ci_hi:.1f}%]",
            _under_over_note(n_under, n_over, prefix="x "),
        ]
        _add_text_box(panel, lines, "bottom-left" if left >= 0.55 else "top-left", size=0.026)
    if not centers:
        _add_center_note(panel, "No events in x_range" if n_total > 0 else "No valid events")
    _set_legend(panel, legend_pos, 0.026, visible=bool(centers) or reference is not None)
    return _maybe_save(fig, out, dpi)
