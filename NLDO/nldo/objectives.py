"""Feasibility rules and objective values of the five problem domains.

Every function takes the true state at one step and a canonical plan. Values are
minimised, so knapsack returns the negated total value.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def knapsack_objective(state: dict[str, Any], solution: dict[str, Any]) -> tuple[float, bool]:
    items = {item["id"]: item for item in state.get("items", [])}
    selected = [item for item in solution.get("selected_items", []) if item in items]
    ids = set(selected)
    mandatory = set(state.get("mandatory", []))
    forbidden = set(state.get("forbidden", []))
    weight = sum(float(items[item]["weight"]) for item in selected)
    value = sum(float(items[item]["value"]) for item in selected)
    feasible = mandatory <= ids and not (ids & forbidden) and weight <= float(state.get("capacity", 0)) and len(ids) == len(selected)
    if str(state.get("objective_mode", "maximize_value")) == "minimize_weight_with_value_floor":
        feasible = feasible and value + 1e-9 >= float(state.get("value_floor", 0))
        return weight, feasible
    return -value, feasible


def facility_objective(state: dict[str, Any], solution: dict[str, Any]) -> tuple[float, bool]:
    facilities = {item["id"]: item for item in state.get("facilities", [])}
    customers = {item["id"]: item for item in state.get("customers", [])}
    open_ids = set(solution.get("open_facilities", []))
    assignments = solution.get("assignments", {})
    mandatory = set(state.get("mandatory", []))
    forbidden = set(state.get("forbidden", []))
    feasible = bool(open_ids) and mandatory <= open_ids and not (open_ids & forbidden)
    remaining = {fid: float(facilities.get(fid, {}).get("capacity", 0)) for fid in open_ids}
    cost = sum(float(facilities.get(fid, {}).get("open_cost", 1e6)) for fid in open_ids)
    service_time = 0.0
    for cid, customer in customers.items():
        fid = assignments.get(cid)
        if fid not in open_ids or fid not in facilities:
            feasible = False
            cost += 1e6
            service_time += 1e6
            continue
        demand = float(customer.get("demand", 0))
        remaining[fid] = remaining.get(fid, 0.0) - demand
        cost += float(customer.get("serve_cost", {}).get(fid, 1e6)) * demand
        service_time += float(customer.get("serve_time", {}).get(fid, customer.get("serve_cost", {}).get(fid, 1e6))) * demand
    if any(value < -1e-9 for value in remaining.values()):
        feasible = False
    if str(state.get("objective_mode", "minimize_cost")) == "minimize_service_time":
        return service_time, feasible
    return cost, feasible


def set_cover_objective(state: dict[str, Any], solution: dict[str, Any]) -> tuple[float, bool]:
    sets = {item["id"]: item for item in state.get("sets", [])}
    selected = [item for item in solution.get("selected_sets", []) if item in sets]
    ids = set(selected)
    mandatory = set(state.get("mandatory", []))
    forbidden = set(state.get("forbidden", []))
    active_elements = {str(item["id"]) for item in state.get("elements", []) if item.get("active", True)}
    covered = set()
    cost = 0.0
    for set_id in selected:
        row = sets[set_id]
        cost += float(row.get("cost", 0))
        covered.update(str(item) for item in row.get("covers", []))
    feasible = mandatory <= ids and not (ids & forbidden) and active_elements <= covered and len(ids) == len(selected)
    return cost, feasible


def fjsp_objective(state: dict[str, Any], solution: dict[str, Any]) -> tuple[float, bool]:
    assignments = solution.get("assignments", {})
    ops = {op["id"]: (job, op) for job in state.get("jobs", []) for op in job.get("operations", [])}
    down = set(state.get("machine_downtime", []))
    feasible = set(assignments) == set(ops)
    intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for op_id, item in assignments.items():
        job, op = ops.get(op_id, ({}, {}))
        machine = item.get("machine")
        start = to_float(item.get("start"))
        end = to_float(item.get("end"))
        if start is not None and end is None:
            end = start + float(op.get("processing_time", 0) or 0)
            item["end"] = end
        if start is not None:
            item["start"] = start
        if machine not in op.get("eligible_machines", []) or machine in down or start is None or end is None or end - start < float(op.get("processing_time", 0)):
            feasible = False
            continue
        intervals[str(machine)].append((start, end))
    for machine_intervals in intervals.values():
        machine_intervals.sort()
        for (_, prev_end), (start, _) in zip(machine_intervals, machine_intervals[1:]):
            if start < prev_end - 1e-9:
                feasible = False
    for job in state.get("jobs", []):
        previous_end = None
        for op in job.get("operations", []):
            item = assignments.get(op["id"], {})
            start = to_float(item.get("start"))
            end = to_float(item.get("end"))
            if start is None or end is None or (previous_end is not None and start < previous_end - 1e-9):
                feasible = False
            previous_end = end
    if set(assignments) != set(ops):
        return math.inf, False
    objective = _fjsp_value(state, assignments) if assignments else math.inf
    return float(objective), feasible


def _fjsp_value(state: dict[str, Any], assignments: dict[str, Any]) -> float:
    if str(state.get("objective_mode", "minimize_tardiness")) == "minimize_machine_cost":
        return _machine_cost(state, assignments)
    return _tardiness(state, assignments)


def _machine_cost(state: dict[str, Any], assignments: dict[str, Any]) -> float:
    rates = {machine["id"]: float(machine.get("cost_rate", 1.0)) for machine in state.get("machines", [])}
    return float(sum((float(item.get("end", 0)) - float(item.get("start", 0))) * rates.get(item.get("machine"), 1.0) for item in assignments.values()))


def _tardiness(state: dict[str, Any], assignments: dict[str, Any]) -> float:
    total = 0.0
    for job in state["jobs"]:
        completion = max(assignments[op["id"]]["end"] for op in job["operations"])
        total += max(0, completion - int(job["due_time"])) * float(job.get("priority", 1))
    return total


def roster_objective(state: dict[str, Any], roster: dict[str, str]) -> tuple[float, bool]:
    shortage = 0
    absence = 0
    unavailable = {(u["nurse"], u["day"]) for u in state.get("unavailable", [])}
    prefer_off = {(p["nurse"], p["day"]) for p in state.get("prefer_off", [])}
    load = {}
    day_shift_by_nurse = {}
    for key, shift in roster.items():
        nurse, day = key.split("|")
        load[nurse] = load.get(nurse, 0) + 1
        day_shift_by_nurse[(nurse, day)] = shift
        if (nurse, day) in unavailable:
            absence += 1
    over_coverage = 0
    for day in state["days"]:
        for shift in state["shifts"]:
            have = sum(1 for key, s in roster.items() if key.endswith("|" + day) and s == shift)
            shortage += max(0, state["coverage"][day][shift] - have)
            over_coverage += max(0, have - state["coverage"][day][shift])
    nurse_ids = [n["id"] for n in state["nurses"]]
    loads = [load.get(nurse, 0) for nurse in nurse_ids] or [0]
    avg_load = sum(loads) / len(loads)
    fairness = sum((value - avg_load) ** 2 for value in loads) / len(loads)
    overload = sum(max(0, load.get(nurse["id"], 0) - int(nurse.get("max_shifts", 5))) for nurse in state["nurses"])
    preference = sum(1 for nurse, day in prefer_off if day_shift_by_nurse.get((nurse, day)))
    sequence = 0
    day_order = {day: idx for idx, day in enumerate(state["days"])}
    if state.get("avoid_evening_after_night"):
        for nurse in nurse_ids:
            for day in state["days"][:-1]:
                next_day = state["days"][day_order[day] + 1]
                if day_shift_by_nurse.get((nurse, day)) == "night" and day_shift_by_nurse.get((nurse, next_day)) == "evening":
                    sequence += 1
    for nurse, limit in state.get("night_limit", {}).items():
        limited_day = limit.get("day")
        night_count = sum(
            1
            for day in state["days"]
            if day_shift_by_nurse.get((nurse, day)) == "night" and (not limited_day or day == limited_day)
        )
        sequence += max(0, night_count - int(limit.get("limit", 0)))
    weights = state.get("penalty_weights", {}) if isinstance(state.get("penalty_weights"), dict) else {}
    objective = (
        1000 * shortage
        + 500 * absence
        + float(weights.get("overload", 40.0)) * overload
        + float(weights.get("over_coverage", 18.0)) * over_coverage
        + float(weights.get("fairness", 12.0)) * fairness
        + float(weights.get("preference", 35.0)) * preference
        + float(weights.get("sequence", 45.0)) * sequence
    )
    return float(round(objective, 6)), shortage == 0 and absence == 0


def _route_violations(state: dict[str, Any], solution: dict[str, Any]) -> dict[str, Any]:
    vehicles = {v["id"]: v for v in state.get("vehicles", [])}
    orders = {o["id"]: o for o in state.get("orders", [])}
    active = {o["id"] for o in state.get("orders", []) if o.get("active", True)}
    served: list[str] = []
    used_vehicles: list[str] = []
    violations: dict[str, Any] = {}
    for route in solution.get("routes", []) or []:
        vehicle_id = route.get("vehicle")
        used_vehicles.append(vehicle_id)
        vehicle = vehicles.get(vehicle_id)
        if vehicle is None:
            violations.setdefault("unknown_vehicle", []).append(vehicle_id)
            continue
        if not vehicle.get("available", True):
            violations.setdefault("unavailable_vehicle", []).append(vehicle_id)
        load = 0.0
        for order_id in route.get("orders", []) or []:
            order = orders.get(order_id)
            if order is None:
                violations.setdefault("unknown_order", []).append(order_id)
                continue
            if not order.get("active", True):
                violations.setdefault("inactive_order", []).append(order_id)
            load += float(order.get("demand", 0.0) or 0.0)
            served.append(order_id)
        if load > float(vehicle.get("capacity", 0.0) or 0.0) + 1e-9:
            violations.setdefault("capacity_exceeded", []).append({"vehicle": vehicle_id, "load": load, "capacity": vehicle.get("capacity")})
    served_set = set(served)
    duplicates = sorted({oid for oid in served if served.count(oid) > 1})
    duplicate_vehicles = sorted(
        {vehicle_id for vehicle_id in used_vehicles if used_vehicles.count(vehicle_id) > 1},
        key=str,
    )
    missing = sorted(active - served_set)
    if duplicates:
        violations["duplicate_orders"] = duplicates
    if duplicate_vehicles:
        violations["duplicate_vehicles"] = duplicate_vehicles
    if missing:
        violations["missing_active_orders"] = missing
    return violations


def _load_imbalance(state: dict[str, Any], used_cpu: dict[str, float]) -> float:
    available = [m for m in state["machines"] if m.get("available", True)]
    if not available:
        return 0.0
    utils = [used_cpu[m["id"]] / max(m["cpu"], 1) for m in available]
    avg = sum(utils) / len(utils)
    return sum(abs(u - avg) for u in utils) * 100.0


def to_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def routing_objectives(state: dict[str, Any], plan: dict[str, Any]) -> dict[str, float] | None:
    """Distance, lateness and emission of a routing plan, or ``None`` if infeasible."""
    if _route_violations(state, plan):
        return None
    vehicles = {v["id"]: v for v in state["vehicles"]}
    orders = {o["id"]: o for o in state["orders"]}
    speed = float(state.get("speed", 1.0))
    totals = {"distance": 0.0, "lateness": 0.0, "emission": 0.0}
    for route in plan.get("routes", []):
        vehicle = vehicles[route["vehicle"]]
        rate = float(vehicle["emission_rate"]) * float(state.get("carbon_multiplier", 1.0))
        location, time = state["depot"], 0.0
        for order_id in route.get("orders", []):
            order = orders[order_id]
            length = _distance(location, order)
            time += length * _slowdown(state, order_id) / speed
            time = max(time, float(order["ready"]))
            totals["lateness"] += max(0.0, time - float(order["due"]))
            totals["distance"] += length
            totals["emission"] += length * rate
            time += float(order["service"])
            location = order
        length = _distance(location, state["depot"])
        time += length / speed
        totals["distance"] += length
        totals["emission"] += length * rate
        if vehicle.get("shift_end") is not None and time > float(vehicle["shift_end"]) + 1e-9:
            return None
    return {name: round(value, 3) for name, value in totals.items()}


def _distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    return math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))


def _slowdown(state: dict[str, Any], destination: str) -> float:
    """Travel-time factor of the leg arriving at ``destination`` (25% slower = 1/0.75)."""
    factor = 1.0
    for zone in state.get("traffic_zones", []):
        if zone["order"] == destination:
            factor /= 2.0 - float(zone["factor"])
    return factor


def cloud_objectives(state: dict[str, Any], plan: dict[str, Any]) -> dict[str, float] | None:
    """Energy and load imbalance of a placement, or ``None`` if infeasible."""
    jobs = {j["id"]: j for j in state["jobs"] if j.get("active", True)}
    machines = {m["id"]: m for m in state["machines"]}
    placement = plan.get("assignments", {})
    if set(placement) != set(jobs) or not set(placement.values()) <= set(machines):
        return None
    cpu = {name: 0.0 for name in machines}
    mem = {name: 0.0 for name in machines}
    loads: dict[str, list[float]] = defaultdict(list)
    for job_id, machine_id in placement.items():
        job, machine = jobs[job_id], machines[machine_id]
        if not machine.get("available", True) or (job.get("gpu_required") and not machine.get("gpu", False)):
            return None
        cpu[machine_id] += job["cpu"]
        mem[machine_id] += job["mem"]
        loads[machine_id].append(float(job["cpu"]))
    if any(cpu[name] > m["cpu"] or mem[name] > m["mem"] for name, m in machines.items()):
        return None
    energy = math.fsum(
        float(machines[name]["energy_idle"]) + float(machines[name]["energy_per_cpu"]) * math.fsum(sorted(loads[name]))
        for name in sorted(loads)
    )
    energy = energy * float(state.get("energy_price", 1.0)) * float(state.get("carbon_intensity", 1.0))
    return {"energy": round(energy, 3), "load_imbalance": round(_load_imbalance(state, cpu), 3)}
