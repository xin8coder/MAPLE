"""Exact hypervolume and IGD for two or three minimised objectives."""

from __future__ import annotations

import math
from bisect import bisect_left
from typing import Any

REFERENCE_MARGIN = 0.5


def objective_vector(item: dict[str, Any], names: list[str]) -> tuple[float, ...]:
    objectives = item.get("objectives", item)
    return tuple(float(objectives[name]) for name in names)


def reference_point(items: list[dict[str, Any]], objective_names: list[str], margin: float = REFERENCE_MARGIN) -> dict[str, float]:
    if not items:
        return {name: 1.0 for name in objective_names}
    vectors = [objective_vector(item, objective_names) for item in items]
    ref: dict[str, float] = {}
    for idx, name in enumerate(objective_names):
        values = [v[idx] for v in vectors]
        low, high = min(values), max(values)
        span = max(high - low, abs(high), 1.0)
        ref[name] = round(high + margin * span + 1e-9, 6)
    return ref


def expanded_reference_point(
    items: list[dict[str, Any]],
    objective_names: list[str],
    base_ref: dict[str, float] | None = None,
    min_margin: float = REFERENCE_MARGIN,
) -> dict[str, float]:
    """Return a fixed, stage-level HV reference point with enough slack for comparison.

    Generated NLDO reference trajectories may carry a tight point based only on the
    held-out reference front. For evaluation, the point should still be fixed for
    the stage, but it needs enough margin to distinguish feasible approximations
    that are worse than the reference front. This helper only expands a supplied
    point; it never shrinks it.
    """
    expanded = reference_point(items, objective_names, margin=min_margin)
    if not base_ref:
        return expanded
    out: dict[str, float] = {}
    for name in objective_names:
        try:
            existing = float(base_ref[name])
        except (KeyError, TypeError, ValueError):
            existing = expanded[name]
        out[name] = round(max(existing, expanded[name]), 6)
    return out


def ideal_point(items: list[dict[str, Any]], objective_names: list[str]) -> dict[str, float]:
    if not items:
        return {name: 0.0 for name in objective_names}
    vectors = [objective_vector(item, objective_names) for item in items]
    return {name: min(v[idx] for v in vectors) for idx, name in enumerate(objective_names)}


def normalized_vectors(
    items: list[dict[str, Any]],
    objective_names: list[str],
    ideal: dict[str, float],
    ref: dict[str, float],
) -> list[tuple[float, ...]]:
    vectors = []
    for item in items:
        raw = objective_vector(item, objective_names)
        norm = []
        for idx, name in enumerate(objective_names):
            denom = max(ref[name] - ideal[name], 1e-9)
            norm.append(max(0.0, min(1.5, (raw[idx] - ideal[name]) / denom)))
        vectors.append(tuple(norm))
    return vectors


def igd(
    candidate_items: list[dict[str, Any]],
    reference_items: list[dict[str, Any]],
    objective_names: list[str],
    ref: dict[str, float] | None = None,
    ideal: dict[str, float] | None = None,
) -> float:
    if not candidate_items or not reference_items:
        return float("inf")
    all_items = candidate_items + reference_items
    ref = ref or reference_point(all_items, objective_names)
    ideal = ideal or ideal_point(all_items, objective_names)
    cand_vectors = normalized_vectors(candidate_items, objective_names, ideal, ref)
    ref_vectors = normalized_vectors(reference_items, objective_names, ideal, ref)
    total = 0.0
    for rv in ref_vectors:
        total += min(_euclidean(rv, cv) for cv in cand_vectors)
    return round(total / len(ref_vectors), 6)


def _euclidean(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def hypervolume(items: list[dict[str, Any]], names: list[str], ref: dict[str, float], ideal: dict[str, float]) -> float:
    """Volume dominated by ``items`` inside the box normalised by the reference front."""
    points = [p for p in normalized_vectors(items, names, ideal, ref) if all(value < 1.0 for value in p)]
    if len(names) == 2:
        points = [(0.0, *p) for p in points]
    return round(_unit_volume(sorted(set(points))), 6)


def _unit_volume(points: list[tuple[float, ...]]) -> float:
    """Sweep the first axis while keeping the 2-D staircase of the other two."""
    ys: list[float] = []  # increasing
    zs: list[float] = []  # decreasing
    volume = area = 0.0
    for index, (x, y, z) in enumerate(points):
        at = bisect_left(ys, y)
        covered = (at > 0 and zs[at - 1] <= z) or (at < len(ys) and ys[at] == y and zs[at] <= z)
        if not covered:
            end = at
            while end < len(ys) and zs[end] >= z:
                end += 1
            ys[at:end], zs[at:end] = [y], [z]
            area = sum((right - left) * (1.0 - depth) for left, right, depth in zip(ys, [*ys[1:], 1.0], zs))
        following = points[index + 1][0] if index + 1 < len(points) else 1.0
        volume += (following - x) * area
    return volume


def reference_box(front: list[dict[str, Any]], reference: dict[str, Any], names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    ideal = reference["hv_ideal_point"] or ideal_point(front, names)
    return ideal, expanded_reference_point(front, names, reference["hv_reference_point"])


def compare(items: list[dict[str, Any]], reference: dict[str, Any], names: list[str]) -> dict[str, float | None]:
    """HV, HV ratio and IGD of a feasible archive against one stored reference front."""
    front = reference["front"]
    ideal, ref = reference_box(front, reference, names)
    hv = hypervolume(items, names, ref, ideal)
    distance = igd(items, front, names, ref, ideal)
    return {
        "hv": hv,
        "reference_hv": reference["hv"],
        "hv_ratio": round(hv / reference["hv"], 6),
        "igd": distance if math.isfinite(distance) else None,
    }
