"""Score submitted plans against the hidden states and reference solutions."""

from __future__ import annotations

import functools
import gzip
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from statistics import fmean
from typing import Any

from . import objectives, pareto, plans
from .episodes import DATA, STEPS, load, normalize_id

VIEWS = {
    "SS": "one-shot, single-objective",
    "SM": "one-shot, multi-objective",
    "DS": "dynamic, single-objective",
    "DM": "dynamic, multi-objective",
}


@functools.lru_cache(maxsize=1)
def _references() -> dict[str, list[dict[str, Any]]]:
    return json.loads(gzip.decompress((DATA / "private" / "references.json.gz").read_bytes()))


def score_state(episode: str, t: int, solution: Any = None, candidate_archive: Iterable[Any] | None = None) -> dict[str, Any]:
    """Score one plan on its own, ignoring what happened at earlier steps."""
    episode = normalize_id(episode)
    if type(t) is not int or not 0 <= t < STEPS:
        raise ValueError(f"Step must be an integer from 0 to {STEPS - 1}, got {t!r}")
    row = _references()[episode][t]
    problem = load(episode).problem
    solution = solution if isinstance(solution, dict) else {}
    if problem in ("green_routing", "cloud_placement"):
        return _score_front(problem, row["state"], row["reference"], solution, candidate_archive or [])
    if solution:
        try:
            return _score_plan(problem, row["state"], row["reference"], solution)
        except (AttributeError, KeyError, TypeError, ValueError):  # unreadable plan
            pass
    return {"feasible": False, "objective": None, "reference_objective": float(row["reference"]["objective"]), "quality": 0.0}


def _score_plan(problem: str, state: dict[str, Any], reference: dict[str, Any], solution: dict[str, Any]) -> dict[str, Any]:
    if problem == "knapsack":
        value, feasible = objectives.knapsack_objective(state, plans.canonical_knapsack(solution))
    elif problem == "facility_location":
        value, feasible = objectives.facility_objective(state, plans.canonical_facility(solution))
    elif problem == "set_cover":
        value, feasible = objectives.set_cover_objective(state, plans.canonical_set_cover(solution))
    elif problem == "job_shop":
        value, feasible = objectives.fjsp_objective(state, plans.canonical_fjsp(solution))
    else:
        value, feasible = objectives.roster_objective(state, plans.canonical_roster(solution))
    best = float(reference["objective"])
    return {
        "feasible": bool(feasible),
        "objective": round(float(value), 6) if math.isfinite(value) else None,
        "reference_objective": best,
        "quality": _quality(value, best) if feasible and math.isfinite(value) else 0.0,
    }


def _quality(value: float, best: float) -> float:
    gap = max(0.0, value - best)
    if abs(best) < 1e-12:
        return round(1.0 / (1.0 + gap), 6)
    return round(max(0.0, 1.0 - gap / max(abs(value), abs(best), 1.0)), 6)


def _score_front(
    problem: str, state: dict[str, Any], reference: dict[str, Any], solution: dict[str, Any], archive: Iterable[Any]
) -> dict[str, Any]:
    submitted = [solution] if solution else []
    for item in archive:
        if isinstance(item, dict):
            submitted.append(item["solution"] if isinstance(item.get("solution"), dict) else item)
    if problem == "green_routing":
        names, evaluate = ["distance", "lateness", "emission"], objectives.routing_objectives
        canonical = [plans.normalize_green_solution_ids(state, plans.canonical_routes(plan)) for plan in submitted]
    else:
        names, evaluate = ["energy", "load_imbalance"], objectives.cloud_objectives
        canonical = [plans.canonical_cloud(plan) for plan in submitted]
    unique = {json.dumps(plan, sort_keys=True): plan for plan in canonical}
    front = []
    for plan in unique.values():
        try:
            value = evaluate(state, plan)
        except (AttributeError, KeyError, TypeError, ValueError):  # unreadable plan
            value = None
        if value is not None:
            front.append({"objectives": value})
    return {"feasible": bool(front), "feasible_plans": len(front), **pareto.compare(front, reference, names)}


def score(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score a submission and return one row per state, including missing ones.

    Each record needs ``episode``, ``t`` and ``solution`` and/or ``candidate_archive``.
    ``method`` and ``seed`` are optional and separate several runs in one file.
    A run is scored on every episode it contains. Once a step has no feasible plan,
    that step and all later ones in the episode count as zero (``counted`` is false).
    """
    runs: dict[tuple[str, Any, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        episode = normalize_id(record.get("episode") or record.get("episode_id"))
        t = record["t"] if "t" in record else record["stage_index"]
        key = (record.get("method", "submission"), record.get("seed", record.get("run_seed", 0)), episode)
        if t in runs[key]:
            raise ValueError(f"Duplicate record for {key}, t={t}")
        runs[key][t] = score_state(episode, t, record.get("solution"), record.get("candidate_archive"))
        # Records written by nldo.run mark steps where the agent failed.
        if record.get("error"):
            runs[key][t] = score_state(episode, t)
    rows = []
    for (method, seed, episode), states in sorted(runs.items(), key=lambda item: tuple(map(str, item[0]))):
        alive = True
        for t in range(STEPS):
            result = states.get(t) or score_state(episode, t)
            alive = alive and result["feasible"]
            rows.append({"method": method, "seed": seed, "episode": episode, "t": t, "submitted": t in states, "counted": alive, **result})
    return rows


def summarize(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate state rows into the four benchmark views, one entry per method and view."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        kind = "S" if "quality" in row else "M"
        groups[row["method"], "D" + kind].append(row)
        if row["t"] == 0:
            groups[row["method"], "S" + kind].append(row)
    out = []
    order = list(VIEWS)
    for (method, view), items in sorted(groups.items(), key=lambda item: (item[0][0], order.index(item[0][1]))):
        counted = [row for row in items if row["counted"]]
        entry = {
            "method": method,
            "view": view,
            "episodes": len({row["episode"] for row in items}),
            "states": len(items),
            "solve_rate": round(len(counted) / len(items), 4),
        }
        if view.endswith("S"):
            entry["quality"] = round(sum(row["quality"] for row in counted) / len(items), 4)
        else:
            entry["hv_ratio"] = round(sum(row["hv_ratio"] for row in counted) / len(items), 4)
            entry["igd"] = round(fmean(row["igd"] for row in counted), 4) if counted else None
        out.append(entry)
    return out
