"""Extended categorical and paired comparison marks for xy.

Implements ``strip``, ``swarm``, ``slope``, and ``dumbbell`` by composing
existing ``scatter`` and ``segments`` primitives so WebGL2, SVG, PNG, PDF,
``to_html()``, and ``to_bundle()`` all share identical geometry with zero
native/shader changes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from . import _validate, styles
from ._typing import ArrayLike

if TYPE_CHECKING:
    from ._figure import Figure


def _grouped_values(
    self: "Figure",
    values: Any,
    x: Optional[ArrayLike],
    group: Optional[ArrayLike],
    kind: str,
    cat_axis: str,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Resolve grouped 1-D/2-D/ragged values without committing axis categories."""
    if x is not None and group is not None:
        raise ValueError(f"{kind} accepts either x or group, not both")

    arr: Optional[np.ndarray] = None
    groups: Optional[list[np.ndarray]] = None
    if (
        isinstance(values, (list, tuple))
        and len(values)
        and all(not isinstance(v, str) and np.ndim(v) == 1 for v in values)
    ):
        groups = [self._as_1d_float(v, f"{kind} values") for v in values]
    else:
        arr = self._as_float_array(values, f"{kind} values")
        if arr.ndim == 2:
            groups = [arr[:, i] for i in range(arr.shape[1])]

    if groups is not None:
        if group is not None:
            raise ValueError(f"{kind} group is only valid with 1-D values")
        if x is None:
            return groups, np.arange(len(groups), dtype=np.float64)
        if np.ndim(x) == 0:
            raise ValueError(f"{kind} x must be 1-D with one label per group")
        positions = self._axis_positions(x, cat_axis, commit=False)
        if len(positions) != len(groups):
            raise ValueError(f"{kind} x must have one label per group")
        return groups, positions

    vals = self._as_1d_float(arr, f"{kind} values")
    key, key_name = (group, "group") if group is not None else (x, "x")
    if key is None:
        return [vals], np.array([0.0], dtype=np.float64)
    positions = self._axis_positions(key, cat_axis, commit=False)
    if len(positions) != len(vals):
        raise ValueError(f"{kind} {key_name} must have length {len(vals)}, got {len(positions)}")

    unique = np.unique(positions)
    split_groups = [vals[positions == pos] for pos in unique]
    return split_groups, unique


def _beeswarm_offsets(
    values: np.ndarray,
    *,
    max_width: float,
    point_radius: float,
    y_min: float,
    y_span: float,
) -> np.ndarray:
    """Deterministic collision-free beeswarm offsets in pure NumPy.

    Coordinates are normalized along the value axis by ``y_span`` (when > 0) so
    that distance checks remain scale-independent. Two placed points satisfy
    ``hypot(off_i - off_j, (v_i - v_j) / y_span) >= 2 * point_radius`` whenever
    space fits within ``[-max_width, max_width]``.
    """
    n = len(values)
    offsets = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return offsets

    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    scale = y_span if y_span > 0.0 else 1.0
    v_norm = (sorted_vals - y_min) / scale
    min_dist = 2.0 * point_radius
    min_dist_sq = min_dist * min_dist
    eps = 1e-6

    placed_off = np.empty(n, dtype=np.float64)
    placed_v = np.empty(n, dtype=np.float64)

    for i in range(n):
        vi = float(v_norm[i])
        # Collect nearby already-placed points (sorted ascending by v_norm).
        j_start = i - 1
        while j_start >= 0 and vi - float(placed_v[j_start]) < min_dist:
            j_start -= 1
        j_start += 1

        if j_start == i:
            chosen = 0.0
        else:
            nearby_v = placed_v[j_start:i]
            nearby_o = placed_off[j_start:i]
            dy = vi - nearby_v
            rem_sq = np.maximum(0.0, min_dist_sq - dy * dy)
            dx = np.sqrt(rem_sq)

            # Candidate positions: center 0.0 plus just-touching tangents.
            candidates: list[float] = [0.0]
            for oj, dxj in zip(nearby_o, dx, strict=True):
                left = float(oj - dxj - eps)
                right = float(oj + dxj + eps)
                if -max_width <= left <= max_width:
                    candidates.append(left)
                if -max_width <= right <= max_width:
                    candidates.append(right)

            # Deterministic tie-breaking alternating side by index.
            prefer_sign = 1.0 if (i % 2 == 0) else -1.0
            best: Optional[float] = None
            best_key = (math.inf, math.inf)
            for cand in candidates:
                diffs = cand - nearby_o
                if np.all(diffs * diffs + dy * dy >= min_dist_sq - 1e-12):
                    key = (abs(cand), 0.0 if (cand * prefer_sign >= 0.0) else 1.0)
                    if key < best_key:
                        best_key = key
                        best = cand

            if best is not None:
                chosen = best
            else:
                # Fallback when lane is saturated beyond max_width: pick the
                # least-overlapping position inside [-max_width, max_width].
                grid = np.linspace(-max_width, max_width, 33)
                g_diffs = grid[:, None] - nearby_o[None, :]
                min_d2 = np.min(g_diffs * g_diffs + dy[None, :] * dy[None, :], axis=1)
                max_d2 = float(np.max(min_d2))
                best_idxs = np.flatnonzero(min_d2 >= max_d2 - 1e-12)
                idx = int(best_idxs[np.argmin(np.abs(grid[best_idxs]))])
                chosen = float(grid[idx])

        placed_off[i] = chosen
        placed_v[i] = vi

    offsets[order] = placed_off
    return offsets


def _validate_seed(seed: Any, kind: str) -> int:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"{kind} seed must be an integer")
    return int(seed)


def _append_mean_bars(
    fig: "Figure",
    centers: list[float],
    means: list[float],
    *,
    orientation: str,
    color: str,
    width: float,
    span: float,
    opacity: float,
    role: str,
) -> None:
    if not centers:
        return
    c_arr = np.asarray(centers, dtype=np.float64)
    m_arr = np.asarray(means, dtype=np.float64)
    if orientation == "vertical":
        x0, x1, y0, y1 = c_arr - span, c_arr + span, m_arr, m_arr
    else:
        x0, x1, y0, y1 = m_arr, m_arr, c_arr - span, c_arr + span
    fig._append_segment_trace(
        "segments",
        x0,
        x1,
        y0,
        y1,
        name=None,
        color=color,
        opacity=opacity,
        width=width,
        role=role,
    )


def strip(
    self: "Figure",
    values: ArrayLike,
    *,
    x: Optional[ArrayLike] = None,
    group: Optional[ArrayLike] = None,
    name: Optional[str] = None,
    color: Optional[str] = None,
    jitter: float = 0.22,
    seed: int = 0,
    size: float = 5.0,
    opacity: float = 0.8,
    orientation: str = "vertical",
    symbol: str = "circle",
    show_mean: bool = True,
    mean_color: Optional[str] = None,
    mean_width: float = 2.0,
    mean_span: float = 0.28,
    style: styles.StyleMapping | None = None,
) -> "Figure":
    """Add grouped jittered strip plots with optional mean bars."""
    css = styles.compile_mark_style("scatter", style)
    color = css.get("color", color)
    opacity = css.get("opacity", opacity)
    symbol = css.get("symbol", symbol)
    if orientation not in {"vertical", "horizontal"}:
        raise ValueError("strip orientation must be 'vertical' or 'horizontal'")
    name = self._optional_text(name, "strip name")
    color = self._optional_css_color(color, "strip color")
    if color is None:
        color = self.next_series_color()
    mean_color_val = self._optional_css_color(mean_color, "strip mean_color") or color
    jitter = self._nonnegative_scalar(jitter, "strip jitter")
    seed = _validate_seed(seed, "strip")
    size = self._positive_scalar(size, "strip size")
    opacity = self._opacity(opacity, "strip opacity")
    symbol = _validate.point_symbol(symbol, "strip symbol")
    show_mean = self._bool_param(show_mean, "strip show_mean")
    mean_width = self._positive_scalar(mean_width, "strip mean_width")
    mean_span = self._positive_scalar(mean_span, "strip mean_span")

    cat_axis = "x" if orientation == "vertical" else "y"
    groups, positions = _grouped_values(self, values, x, group, "strip", cat_axis)
    non_empty = [g[np.isfinite(g)] for g in groups]
    if not any(len(g) for g in non_empty):
        if self._structural_probe and not any(len(g) for g in groups):
            return self
        raise ValueError("strip values must contain at least one finite observation")

    rng = np.random.default_rng(seed)
    all_cat: list[np.ndarray] = []
    all_val: list[np.ndarray] = []
    mean_centers: list[float] = []
    mean_vals: list[float] = []
    for pos, finite in zip(positions, non_empty, strict=True):
        if len(finite) == 0:
            continue
        offsets = rng.uniform(-jitter, jitter, len(finite)) if jitter > 0 else np.zeros(len(finite))
        all_cat.append(float(pos) + offsets)
        all_val.append(finite)
        mean_centers.append(float(pos))
        mean_vals.append(float(np.mean(finite)))

    cat_arr = np.concatenate(all_cat)
    val_arr = np.concatenate(all_val)
    px, py = (cat_arr, val_arr) if orientation == "vertical" else (val_arr, cat_arr)

    checkpoint = self._checkpoint()
    try:
        self._commit_axis_positions(x if x is not None else group, cat_axis)
        self.scatter(
            px,
            py,
            name=name,
            color=color,
            size=size,
            opacity=opacity,
            density=False,
            symbol=symbol,
            style=style,
        )
        if show_mean:
            _append_mean_bars(
                self,
                mean_centers,
                mean_vals,
                orientation=orientation,
                color=mean_color_val,
                width=mean_width,
                span=mean_span,
                opacity=min(1.0, opacity + 0.15),
                role="strip-mean",
            )
        return self
    except Exception:
        self._rollback(checkpoint)
        raise


def swarm(
    self: "Figure",
    values: ArrayLike,
    *,
    x: Optional[ArrayLike] = None,
    group: Optional[ArrayLike] = None,
    name: Optional[str] = None,
    color: Optional[str] = None,
    max_width: float = 0.38,
    point_radius: float = 0.04,
    seed: int = 0,
    size: float = 5.0,
    opacity: float = 0.85,
    orientation: str = "vertical",
    symbol: str = "circle",
    show_mean: bool = True,
    mean_color: Optional[str] = None,
    mean_width: float = 2.0,
    mean_span: float = 0.28,
    style: styles.StyleMapping | None = None,
) -> "Figure":
    """Add grouped deterministic collision-free beeswarm plots."""
    css = styles.compile_mark_style("scatter", style)
    color = css.get("color", color)
    opacity = css.get("opacity", opacity)
    symbol = css.get("symbol", symbol)
    if orientation not in {"vertical", "horizontal"}:
        raise ValueError("swarm orientation must be 'vertical' or 'horizontal'")
    name = self._optional_text(name, "swarm name")
    color = self._optional_css_color(color, "swarm color")
    if color is None:
        color = self.next_series_color()
    mean_color_val = self._optional_css_color(mean_color, "swarm mean_color") or color
    max_width = self._positive_scalar(max_width, "swarm max_width")
    point_radius = self._positive_scalar(point_radius, "swarm point_radius")
    seed = _validate_seed(seed, "swarm")
    del seed  # reserved for signature parity with strip; layout is deterministic
    size = self._positive_scalar(size, "swarm size")
    opacity = self._opacity(opacity, "swarm opacity")
    symbol = _validate.point_symbol(symbol, "swarm symbol")
    show_mean = self._bool_param(show_mean, "swarm show_mean")
    mean_width = self._positive_scalar(mean_width, "swarm mean_width")
    mean_span = self._positive_scalar(mean_span, "swarm mean_span")

    cat_axis = "x" if orientation == "vertical" else "y"
    groups, positions = _grouped_values(self, values, x, group, "swarm", cat_axis)
    non_empty = [g[np.isfinite(g)] for g in groups]
    if not any(len(g) for g in non_empty):
        if self._structural_probe and not any(len(g) for g in groups):
            return self
        raise ValueError("swarm values must contain at least one finite observation")

    flat = np.concatenate([g for g in non_empty if len(g)])
    y_min = float(np.min(flat))
    y_span = float(np.max(flat) - y_min)

    all_cat: list[np.ndarray] = []
    all_val: list[np.ndarray] = []
    mean_centers: list[float] = []
    mean_vals: list[float] = []
    for pos, finite in zip(positions, non_empty, strict=True):
        if len(finite) == 0:
            continue
        offsets = _beeswarm_offsets(
            finite,
            max_width=max_width,
            point_radius=point_radius,
            y_min=y_min,
            y_span=y_span,
        )
        all_cat.append(float(pos) + offsets)
        all_val.append(finite)
        mean_centers.append(float(pos))
        mean_vals.append(float(np.mean(finite)))

    cat_arr = np.concatenate(all_cat)
    val_arr = np.concatenate(all_val)
    px, py = (cat_arr, val_arr) if orientation == "vertical" else (val_arr, cat_arr)

    checkpoint = self._checkpoint()
    try:
        self._commit_axis_positions(x if x is not None else group, cat_axis)
        self.scatter(
            px,
            py,
            name=name,
            color=color,
            size=size,
            opacity=opacity,
            density=False,
            symbol=symbol,
            style=style,
        )
        if show_mean:
            _append_mean_bars(
                self,
                mean_centers,
                mean_vals,
                orientation=orientation,
                color=mean_color_val,
                width=mean_width,
                span=mean_span,
                opacity=min(1.0, opacity + 0.15),
                role="swarm-mean",
            )
        return self
    except Exception:
        self._rollback(checkpoint)
        raise


def slope(
    self: "Figure",
    left: ArrayLike,
    right: ArrayLike,
    *,
    labels: Optional[Sequence[str]] = None,
    columns: tuple[str, str] = ("Before", "After"),
    name: Optional[str] = None,
    color: Optional[str] = None,
    up_color: str = "#1baf7a",
    down_color: str = "#c2410c",
    line_width: float = 1.6,
    marker_size: float = 6.0,
    opacity: float = 0.9,
    style: styles.StyleMapping | None = None,
) -> "Figure":
    """Add paired two-column slope comparison lines and endpoint markers."""
    styles.compile_mark_style("segments", style)
    if not isinstance(columns, (tuple, list)) or len(columns) != 2:
        raise ValueError("slope columns must be a 2-tuple of column labels")
    col_labels = [str(columns[0]), str(columns[1])]
    name = self._optional_text(name, "slope name")
    color = self._optional_css_color(color, "slope color")
    up_c = self._optional_css_color(up_color, "slope up_color") or "#1baf7a"
    down_c = self._optional_css_color(down_color, "slope down_color") or "#c2410c"
    line_width = self._positive_scalar(line_width, "slope line_width")
    marker_size = self._positive_scalar(marker_size, "slope marker_size")
    opacity = self._opacity(opacity, "slope opacity")

    left_arr = self._as_1d_float(left, "slope left")
    right_arr = self._as_1d_float(right, "slope right")
    if len(left_arr) != len(right_arr):
        raise ValueError(
            f"slope left and right must have equal length, got {len(left_arr)} and {len(right_arr)}"
        )
    if labels is not None:
        if isinstance(labels, (str, bytes)):
            raise ValueError("slope labels must be a sequence of strings")
        label_list = [str(v) for v in labels]
        if len(label_list) != len(left_arr):
            raise ValueError(
                f"slope labels must have length {len(left_arr)}, got {len(label_list)}"
            )
    if len(left_arr) == 0:
        if self._structural_probe:
            return self
        raise ValueError("slope requires at least one pair")
    valid = np.isfinite(left_arr) & np.isfinite(right_arr)
    if not np.any(valid):
        raise ValueError("slope values must contain at least one finite pair")
    left_v = left_arr[valid]
    right_v = right_arr[valid]

    checkpoint = self._checkpoint()
    try:
        self._commit_axis_positions(col_labels, "x")
        if color is not None:
            groups = [(name or "Slope", color, np.ones(len(left_v), dtype=bool))]
        else:
            groups = [
                ("Increased", up_c, right_v > left_v),
                ("Decreased", down_c, right_v < left_v),
                ("Unchanged", "#6e7681", right_v == left_v),
            ]
        for grp_name, grp_color, mask in groups:
            if not np.any(mask):
                continue
            l_sub = left_v[mask]
            r_sub = right_v[mask]
            x0 = np.zeros(len(l_sub), dtype=np.float64)
            x1 = np.ones(len(r_sub), dtype=np.float64)
            self._append_segment_trace(
                "segments",
                x0,
                x1,
                l_sub,
                r_sub,
                name=grp_name,
                color=grp_color,
                opacity=opacity,
                width=line_width,
                role="slope",
            )
            self.scatter(
                np.concatenate([x0, x1]),
                np.concatenate([l_sub, r_sub]),
                name=None,
                color=grp_color,
                size=marker_size,
                opacity=min(1.0, opacity + 0.08),
                density=False,
                symbol="circle",
            )
        return self
    except Exception:
        self._rollback(checkpoint)
        raise


def dumbbell(
    self: "Figure",
    categories: ArrayLike,
    start: ArrayLike,
    end: ArrayLike,
    *,
    name: Optional[str] = None,
    start_label: str = "Start",
    end_label: str = "End",
    start_color: Optional[str] = None,
    end_color: Optional[str] = None,
    line_color: str = "#6e7681",
    line_width: float = 2.0,
    marker_size: float = 8.0,
    opacity: float = 0.95,
    orientation: str = "horizontal",
    start_symbol: str = "circle",
    end_symbol: str = "circle",
    style: styles.StyleMapping | None = None,
) -> "Figure":
    """Add paired dumbbell range comparison charts (horizontal or vertical)."""
    styles.compile_mark_style("segments", style)
    if orientation not in {"horizontal", "vertical"}:
        raise ValueError("dumbbell orientation must be 'horizontal' or 'vertical'")
    name = self._optional_text(name, "dumbbell name")
    start_label = self._optional_text(start_label, "dumbbell start_label") or "Start"
    end_label = self._optional_text(end_label, "dumbbell end_label") or "End"
    start_c = self._optional_css_color(start_color, "dumbbell start_color") or "#6e7681"
    end_c = self._optional_css_color(end_color, "dumbbell end_color") or self.next_series_color()
    line_c = self._optional_css_color(line_color, "dumbbell line_color") or "#6e7681"
    line_width = self._positive_scalar(line_width, "dumbbell line_width")
    marker_size = self._positive_scalar(marker_size, "dumbbell marker_size")
    opacity = self._opacity(opacity, "dumbbell opacity")
    start_sym = _validate.point_symbol(start_symbol, "dumbbell start_symbol")
    end_sym = _validate.point_symbol(end_symbol, "dumbbell end_symbol")

    cat_axis = "y" if orientation == "horizontal" else "x"
    start_arr = self._as_1d_float(start, "dumbbell start")
    end_arr = self._as_1d_float(end, "dumbbell end")
    if len(start_arr) != len(end_arr):
        raise ValueError(
            f"dumbbell start and end must have equal length, got {len(start_arr)} and {len(end_arr)}"
        )
    if len(start_arr) == 0:
        if self._structural_probe:
            return self
        raise ValueError("dumbbell requires at least one category")
    pos_arr = self._axis_positions(categories, cat_axis, commit=False)
    if len(pos_arr) != len(start_arr):
        raise ValueError(
            f"dumbbell categories must have length {len(start_arr)}, got {len(pos_arr)}"
        )
    valid = np.isfinite(start_arr) & np.isfinite(end_arr) & np.isfinite(pos_arr)
    if not np.any(valid):
        raise ValueError("dumbbell values must contain at least one finite pair")
    pos_v = pos_arr[valid]
    s_v = start_arr[valid]
    e_v = end_arr[valid]

    if orientation == "horizontal":
        x0, x1, y0, y1 = s_v, e_v, pos_v, pos_v
        sx, sy, ex, ey = s_v, pos_v, e_v, pos_v
    else:
        x0, x1, y0, y1 = pos_v, pos_v, s_v, e_v
        sx, sy, ex, ey = pos_v, s_v, pos_v, e_v

    checkpoint = self._checkpoint()
    try:
        self._commit_axis_positions(categories, cat_axis)
        self._append_segment_trace(
            "segments",
            x0,
            x1,
            y0,
            y1,
            name=name,
            color=line_c,
            opacity=min(1.0, opacity * 0.78),
            width=line_width,
            role="dumbbell",
        )
        self.scatter(
            sx,
            sy,
            name=start_label,
            color="#ffffff",
            size=marker_size,
            opacity=opacity,
            density=False,
            symbol=start_sym,
            stroke=start_c,
            stroke_width=1.8,
        )
        self.scatter(
            ex,
            ey,
            name=end_label,
            color=end_c,
            size=marker_size,
            opacity=opacity,
            density=False,
            symbol=end_sym,
            stroke=end_c,
            stroke_width=1.2,
        )
        return self
    except Exception:
        self._rollback(checkpoint)
        raise
