"""Tests for strip, swarm, slope, dumbbell marks and to_bundle() export."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import xy
from xy._categorical_ext import _beeswarm_offsets


def test_strip_chart_vertical_and_horizontal() -> None:
    rng = np.random.default_rng(7)
    data = {
        "group": ["A"] * 12 + ["B"] * 12,
        "val": np.concatenate([rng.normal(1.0, 0.2, 12), rng.normal(2.5, 0.3, 12)]),
    }
    fig_v = xy.strip_chart(
        xy.strip("val", group="group", data=data, jitter=0.2, seed=42, show_mean=True),
        title="Strip vertical",
    ).figure()
    spec_v, blob_v = fig_v.build_payload()
    assert len(blob_v) > 0
    assert any(t["kind"] == "scatter" for t in spec_v["traces"])
    assert any(t["kind"] == "segments" for t in spec_v["traces"])
    assert "<svg" in fig_v.to_svg()

    fig_h = xy.strip_chart(
        xy.strip("val", group="group", data=data, orientation="horizontal", show_mean=False),
        title="Strip horizontal",
    ).figure()
    spec_h, _ = fig_h.build_payload()
    assert all(t["kind"] == "scatter" for t in spec_h["traces"])
    assert fig_h._axis_categories.get("y") == ["A", "B"]


def test_swarm_chart_zero_overlap() -> None:
    rng = np.random.default_rng(11)
    vals = np.concatenate([rng.normal(0.0, 0.25, 18), np.zeros(5)])
    y_min = float(np.min(vals))
    y_span = float(np.max(vals) - y_min)
    point_radius = 0.04
    max_width = 0.38
    offsets = _beeswarm_offsets(
        vals, max_width=max_width, point_radius=point_radius, y_min=y_min, y_span=y_span
    )
    assert len(offsets) == len(vals)
    assert np.all(np.abs(offsets) <= max_width + 1e-9)

    v_norm = (vals - y_min) / y_span
    min_dist = 2.0 * point_radius
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            dist = math.hypot(offsets[i] - offsets[j], v_norm[i] - v_norm[j])
            assert dist >= min_dist - 1e-6, f"overlap between {i} and {j}: {dist} < {min_dist}"

    fig = xy.swarm_chart(
        xy.swarm(
            [vals, vals + 0.5],
            x=["Control", "Variant"],
            point_radius=point_radius,
            max_width=max_width,
        ),
        title="Swarm test",
    ).figure()
    spec, blob = fig.build_payload()
    assert len(blob) > 0
    assert any(t["kind"] == "scatter" for t in spec["traces"])
    assert "<svg" in fig.to_svg()


def test_slope_chart_builds_segments_and_endpoints() -> None:
    fig = xy.slope_chart(
        xy.slope(
            left=[0.4, 0.7, 0.5],
            right=[0.8, 0.5, 0.5],
            labels=["Item 1", "Item 2", "Item 3"],
            columns=("Baseline", "Steered"),
        ),
        title="Slope test",
    ).figure()
    spec, blob = fig.build_payload()
    assert len(blob) > 0
    assert fig._axis_categories.get("x") == ["Baseline", "Steered"]
    names = {t.get("name") for t in spec["traces"] if t.get("name")}
    assert {"Increased", "Decreased", "Unchanged"} == names
    assert "<svg" in fig.to_svg()


def test_dumbbell_chart_horizontal_and_vertical() -> None:
    cats = ["Stability", "Solubility", "Affinity", "Yield"]
    start = [0.42, 0.55, 0.30, 0.61]
    end = [0.78, 0.68, 0.85, 0.74]

    fig_h = xy.dumbbell_chart(
        xy.dumbbell(cats, start, end, start_label="Wild-type", end_label="Redesigned"),
        title="Dumbbell horizontal",
    ).figure()
    spec_h, blob_h = fig_h.build_payload()
    assert len(blob_h) > 0
    assert fig_h._axis_categories.get("y") == cats
    assert any(t.get("name") == "Wild-type" for t in spec_h["traces"])
    assert any(t.get("name") == "Redesigned" for t in spec_h["traces"])
    assert "<svg" in fig_h.to_svg()

    fig_v = xy.dumbbell_chart(
        xy.dumbbell(cats, start, end, orientation="vertical"),
        title="Dumbbell vertical",
    ).figure()
    spec_v, blob_v = fig_v.build_payload()
    assert len(blob_v) > 0
    assert fig_v._axis_categories.get("x") == cats
    assert any(t["kind"] == "segments" for t in spec_v["traces"])
    assert "<svg" in fig_v.to_svg()


def test_to_bundle_writes_finite_json_and_raw_binary(tmp_path: Path) -> None:
    fig = xy.scatter_chart(
        xy.scatter(x=np.linspace(0, 1, 500), y=np.linspace(1, 2, 500), name="Cloud"),
        title="Bundle test",
    ).figure()
    spec_path = tmp_path / "cloud.xy.json"
    bin_path = tmp_path / "cloud.xy.bin"
    out_spec, out_bin = fig.to_bundle(spec_path, bin_path)
    assert out_spec == spec_path and out_bin == bin_path
    loaded = json.loads(spec_path.read_text(encoding="utf-8"))
    assert loaded["traces"][0]["kind"] == "scatter"
    raw = bin_path.read_bytes()
    assert len(raw) == 500 * 4 * 2


def test_validation_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="equal length"):
        xy.slope_chart(xy.slope(left=[1.0, 2.0], right=[1.0])).figure()
    with pytest.raises(ValueError, match="equal length"):
        xy.dumbbell_chart(xy.dumbbell(["a", "b"], [1.0], [2.0, 3.0])).figure()
    with pytest.raises(ValueError, match="orientation"):
        xy.strip_chart(xy.strip([1.0, 2.0], orientation="diagonal")).figure()
