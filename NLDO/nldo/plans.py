"""Read a submitted plan into one canonical shape per problem.

Agents name fields differently (``assignment``/``placements``/``schedule`` ...).
These readers accept the common spellings; they never repair a plan.
"""

from __future__ import annotations

import re
from typing import Any


def canonical_knapsack(solution: dict[str, Any]) -> dict[str, Any]:
    payload = _unwrap_solution_payload(solution)
    nested = payload.get("assignments") if isinstance(payload, dict) and isinstance(payload.get("assignments"), dict) else {}
    item_aliases = [
        "selected_items",
        "selected_item_ids",
        "selected_decisions",
        "selected_decision_ids",
        "decision_ids",
        "item_ids",
        "items",
        "selected_ids",
        "selected",
        "chosen_items",
        "chosen_item_ids",
        "chosen_decisions",
        "chosen_decision_ids",
    ]
    selected = _first_list(payload, item_aliases) or _first_list(
        nested, item_aliases
    )
    if selected is None and nested:
        selected = [key for key, value in nested.items() if _truthy_selection(value)]
    elif selected is None and isinstance(payload, dict):
        selected = [key for key, value in payload.items() if _truthy_selection(value)]
    if not selected and isinstance(payload, dict) and isinstance(payload.get("solver_values"), dict):
        selected = _selected_ids_from_solver_values(payload["solver_values"])
    return {"selected_items": _canonical_id_list(selected or [])}


def canonical_facility(solution: dict[str, Any]) -> dict[str, Any]:
    payload = _unwrap_solution_payload(solution)
    nested = payload.get("assignments") if isinstance(payload, dict) and isinstance(payload.get("assignments"), dict) else {}
    assignments_raw = _first_present(
        payload if isinstance(payload, dict) else {},
        ["customer_assignments", "assignments", "allocation", "allocations", "placements"],
    )
    if assignments_raw is None:
        assignments_raw = _first_present(nested, ["customer_assignments", "assignments", "allocation", "allocations", "placements"])
    assignments = _canonical_assignment_map(
        assignments_raw,
        key_aliases=["customer", "customer_id", "demand", "demand_id", "item", "item_id", "id"],
        value_aliases=["facility", "facility_id", "site", "site_id", "resource", "resource_id", "assigned_to", "value"],
    )
    if isinstance(assignments_raw, dict) and "open_facilities" in assignments_raw and isinstance(assignments_raw.get("assignments"), dict):
        assignments = _canonical_assignment_map(assignments_raw.get("assignments"), key_aliases=[], value_aliases=[])
    open_raw = _first_list(payload, ["open_facilities", "active_resources", "opened", "opened_resources", "selected_facilities", "facilities", "open_sites", "selected_resources"])
    if open_raw is None:
        open_raw = _first_list(nested, ["open_facilities", "active_resources", "opened", "opened_resources", "selected_facilities", "facilities", "open_sites", "selected_resources"])
    open_facilities = _canonical_id_list(open_raw or sorted(set(assignments.values())))
    if not open_facilities and not assignments and isinstance(payload, dict) and isinstance(payload.get("solver_values"), dict):
        open_facilities, assignments = _facility_from_solver_values(payload["solver_values"])
    return {"open_facilities": open_facilities, "assignments": assignments}


def _facility_from_solver_values(values: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    open_facilities = []
    assignments: dict[str, str] = {}
    resources = []
    for name, value in values.items():
        if not _truthy_selection(value):
            continue
        text = str(name)
        if text.startswith("open_"):
            resource = text[len("open_") :]
            open_facilities.append(resource)
            resources.append(resource)
    resources = sorted(set(resources), key=len, reverse=True)
    for name, value in values.items():
        if not _truthy_selection(value):
            continue
        text = str(name)
        if not text.startswith("x_"):
            continue
        tail = text[2:]
        customer = None
        facility = None
        for resource in resources:
            suffix = "_" + resource
            if tail.endswith(suffix):
                customer = tail[: -len(suffix)]
                facility = resource
                break
        if customer is None or facility is None:
            parts = tail.rsplit("_", 1)
            if len(parts) != 2:
                continue
            customer, facility = parts
        assignments[customer] = facility
    return _canonical_id_list(open_facilities), assignments


def _selected_ids_from_solver_values(values: dict[str, Any]) -> list[str]:
    selected = []
    for name, value in values.items():
        if not _truthy_selection(value):
            continue
        item_id = str(name)
        for prefix in ("select_", "selected_", "x_"):
            if item_id.startswith(prefix):
                item_id = item_id[len(prefix) :]
                break
        selected.append(item_id)
    return selected


def canonical_set_cover(solution: dict[str, Any]) -> dict[str, Any]:
    payload = _unwrap_solution_payload(solution)
    nested = payload.get("assignments") if isinstance(payload, dict) and isinstance(payload.get("assignments"), dict) else {}
    set_aliases = [
        "selected_sets",
        "selected_set_ids",
        "selected_decisions",
        "selected_decision_ids",
        "decision_ids",
        "set_ids",
        "sets",
        "selected_items",
        "selected_item_ids",
        "items",
        "selected_ids",
        "selected",
        "chosen_sets",
        "chosen_set_ids",
    ]
    selected = _first_list(payload, set_aliases) or _first_list(
        nested, set_aliases
    )
    if selected is None and nested:
        selected = [key for key, value in nested.items() if _truthy_selection(value)]
    elif selected is None and isinstance(payload, dict):
        selected = [key for key, value in payload.items() if _truthy_selection(value)]
    if not selected and isinstance(payload, dict) and isinstance(payload.get("solver_values"), dict):
        selected = _selected_ids_from_solver_values(payload["solver_values"])
    return {"selected_sets": _canonical_id_list(selected or [])}


def canonical_fjsp(solution: dict[str, Any]) -> dict[str, Any]:
    payload = _unwrap_solution_payload(solution)
    if not isinstance(payload, dict):
        return {"assignments": {}}
    assignments = payload.get("assignments")
    if not isinstance(assignments, dict):
        assignments = payload.get("assignment")
    if isinstance(assignments, dict) and isinstance(assignments.get("assignments"), dict):
        assignments = assignments["assignments"]
    if isinstance(assignments, dict):
        return {"assignments": _canonical_fjsp_assignment_map(assignments, payload)}
    if isinstance(assignments, list):
        return {"assignments": _canonical_fjsp_schedule_list(assignments)}
    schedule = _first_list(payload, ["schedule", "operation_schedule", "operations", "jobs"])
    if isinstance(schedule, list):
        return {"assignments": _canonical_fjsp_schedule_list(schedule)}
    return {"assignments": {}}


def _canonical_fjsp_assignment_map(assignments: dict[str, Any], payload: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    payload = payload or {}
    start_times = payload.get("start_times") if isinstance(payload.get("start_times"), dict) else {}
    end_times = None
    for key in ["end_times", "finish_times", "completion_times"]:
        if isinstance(payload.get(key), dict):
            end_times = payload[key]
            break
    end_times = end_times or {}
    for op_id, item in assignments.items():
        if isinstance(item, dict):
            output[str(op_id)] = {
                "machine": item.get("machine") or item.get("machine_id"),
                "start": item.get("start", item.get("start_time", start_times.get(op_id))),
                "end": item.get("end", item.get("end_time", end_times.get(op_id))),
            }
        elif isinstance(item, (list, tuple)) and item:
            output[str(op_id)] = {
                "machine": item[0],
                "start": item[1] if len(item) > 1 else start_times.get(op_id),
                "end": item[2] if len(item) > 2 else end_times.get(op_id),
            }
        elif item not in (None, ""):
            output[str(op_id)] = {"machine": item, "start": start_times.get(op_id), "end": end_times.get(op_id)}
    return output


def _canonical_fjsp_schedule_list(schedule: list[Any]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for item in schedule:
        if not isinstance(item, dict):
            continue
        op_id = _first_present(item, ["operation_id", "operation", "op_id", "id", "task_id", "task"])
        if op_id in (None, ""):
            continue
        output[str(op_id)] = {
            "machine": _first_present(item, ["machine", "machine_id", "resource", "resource_id", "assigned_to"]),
            "start": _first_present(item, ["start", "start_time", "begin", "begin_time"]),
            "end": _first_present(item, ["end", "end_time", "finish", "finish_time"]),
        }
    return output


def canonical_roster(solution: dict[str, Any]) -> dict[str, str]:
    payload = _unwrap_solution_payload(solution)
    assignments = _first_dict(payload, ["assignments", "assignment", "roster", "schedule"])
    if assignments is None:
        assignment_list = _first_list(payload, ["assignments", "assignment", "roster", "schedule", "shifts"])
        if isinstance(assignment_list, list):
            return _canonical_roster_list(assignment_list)
    if assignments is None and isinstance(payload, dict):
        assignments = payload
    canonical: dict[str, str] = {}
    if not isinstance(assignments, dict):
        return canonical
    for key, value in assignments.items():
        nurse = None
        day = None
        shift = None
        if isinstance(value, list):
            slot_day, slot_shift = _parse_roster_slot_key(str(key))
            if slot_day and slot_shift:
                for nurse_id in _canonical_id_list(value):
                    canonical[f"{nurse_id}|{slot_day}"] = slot_shift
            else:
                for item in value:
                    day = None
                    shift = None
                    if isinstance(item, dict):
                        day = _first_present(item, ["day", "day_id", "date", "period"])
                        shift = _first_present(item, ["shift", "shift_id", "duty", "value"])
                    elif isinstance(item, (list, tuple)) and len(item) >= 2:
                        day, shift = item[0], item[1]
                    if day is None or shift in (None, "", "off", "OFF"):
                        continue
                    canonical[f"{key}|{day}"] = str(shift)
            continue
        if isinstance(value, dict):
            nurse = _first_present(value, ["nurse", "nurse_id", "staff", "staff_id", "resource", "resource_id"])
            day = _first_present(value, ["day", "day_id", "date", "period"])
            shift = _first_present(value, ["shift", "shift_id", "duty", "value"])
            if nurse is None and day is None and shift is None:
                nested_any = False
                for nested_day, nested_shift in value.items():
                    if nested_shift in (None, "", "off", "OFF"):
                        continue
                    canonical[f"{key}|{nested_day}"] = str(nested_shift)
                    nested_any = True
                if nested_any:
                    continue
            if nurse is None or day is None:
                parts = str(key).split("|")
                if len(parts) >= 2:
                    nurse = nurse if nurse is not None else parts[0]
                    day = day if day is not None else parts[1]
        else:
            slot_day, slot_shift = _parse_roster_slot_key(str(key))
            if slot_day and slot_shift and _looks_like_staff_id(value):
                canonical[f"{value}|{slot_day}"] = slot_shift
                continue
            parts = str(key).split("|")
            if len(parts) >= 2:
                nurse, day = parts[0], parts[1]
                shift = value
        if nurse is None or day is None or shift is None:
            continue
        canonical[f"{nurse}|{day}"] = str(shift)
    return canonical


def _parse_roster_slot_key(key: str) -> tuple[str | None, str | None]:
    text = str(key or "")
    underscore = text.split("_")
    if len(underscore) >= 3 and _looks_like_day_id(underscore[0]):
        return underscore[0], underscore[1]
    for separator in ["|", "_", ":", "/"]:
        if separator in text:
            left, right = text.split(separator, 1)
            if left and right:
                return left, right
    return None, None


def _looks_like_day_id(value: Any) -> bool:
    text = str(value or "").strip().lower()
    return bool(re.fullmatch(r"(d|day|date)[-_]?\d+", text))


def _looks_like_staff_id(value: Any) -> bool:
    text = str(value or "").strip()
    return bool(re.fullmatch(r"[A-Za-z]+0*\d+", text))


def _canonical_roster_list(assignments: list[Any]) -> dict[str, str]:
    canonical: dict[str, str] = {}
    for item in assignments:
        if isinstance(item, dict):
            nurse = _first_present(item, ["nurse", "nurse_id", "staff", "staff_id", "resource", "resource_id", "employee", "employee_id"])
            day = _first_present(item, ["day", "day_id", "date", "period"])
            shift = _first_present(item, ["shift", "shift_id", "duty", "value"])
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            nurse, day, shift = item[0], item[1], item[2]
        else:
            continue
        if nurse is None or day is None or shift is None:
            continue
        canonical[f"{nurse}|{day}"] = str(shift)
    return canonical


def canonical_cloud(solution: dict[str, Any]) -> dict[str, Any]:
    payload = _unwrap_solution_payload(solution)
    assignments = _first_present(
        payload if isinstance(payload, dict) else {},
        ["assignments", "assignment", "placements", "allocation", "allocations", "mapping", "schedule"],
    )
    if assignments is None:
        assignments = payload
    canonical = _canonical_assignment_map(
        assignments,
        key_aliases=["workload", "workload_id", "task", "task_id", "service", "service_id", "app", "app_id", "id"],
        value_aliases=["node", "node_id", "server", "server_id", "machine", "machine_id", "host", "host_id", "resource", "resource_id", "assigned_to", "value"],
    )
    return {"assignments": canonical}


def normalize_green_solution_ids(state: dict[str, Any], solution: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(solution, dict):
        return {}
    vehicles = {str(item.get("id")) for item in state.get("vehicles", []) if isinstance(item, dict) and item.get("id") not in (None, "")}
    orders = {str(item.get("id")) for item in state.get("orders", []) if isinstance(item, dict) and item.get("id") not in (None, "")}
    routes = []
    for route in solution.get("routes", []) or []:
        if not isinstance(route, dict):
            continue
        vehicle = normalize_public_id(str(route.get("vehicle") or route.get("vehicle_id") or ""), vehicles)
        order_ids = [normalize_public_id(str(order), orders) for order in route.get("orders", []) or [] if order not in (None, "")]
        routes.append({**route, "vehicle": vehicle, "orders": order_ids})
    return {**solution, "routes": routes}


def normalize_public_id(value: str, known_ids: set[str]) -> str:
    if value in known_ids:
        return value
    parsed = _id_prefix_number(value)
    if parsed is None:
        return value
    prefix, number = parsed
    for known in known_ids:
        if _id_prefix_number(known) == (prefix, number):
            return known
    return value


def _id_prefix_number(value: str) -> tuple[str, int] | None:
    match = re.fullmatch(r"([A-Za-z_-]+)0*(\d+)", str(value or ""))
    if not match:
        return None
    return match.group(1), int(match.group(2))


def canonical_routes(solution: Any) -> dict[str, Any]:
    if not isinstance(solution, dict):
        return {}
    has_route_payload = any(isinstance(solution.get(key), (list, dict)) for key in ["routes", "vehicle_routes", "plans", "route_plan", "vehicle_route_plan"])
    if isinstance(solution.get("assignments"), dict) and not has_route_payload:
        solution = solution["assignments"]
    routes = _first_route_list(solution)
    if isinstance(routes, list):
        converted = []
        for idx, route in enumerate(routes):
            if isinstance(route, dict):
                vehicle = route.get("vehicle") or route.get("vehicle_id") or route.get("resource_id") or route.get("carrier_id") or route.get("id") or f"V{idx + 1}"
                orders = (
                    route.get("orders")
                    or route.get("order_ids")
                    or route.get("stops")
                    or route.get("decision_ids")
                    or route.get("sequence")
                    or route.get("route")
                    or []
                )
                converted.append({"vehicle": str(vehicle), "orders": [_route_order_id(item) for item in orders if _route_order_id(item)]})
            elif isinstance(route, list):
                converted.append({"vehicle": f"V{idx + 1}", "orders": [_route_order_id(item) for item in route if _route_order_id(item)]})
        return {**solution, "routes": converted}
    vehicle_routes = solution.get("vehicle_routes")
    if isinstance(vehicle_routes, dict):
        converted = [
            {"vehicle": str(vehicle), "orders": [_route_order_id(item) for item in orders or [] if _route_order_id(item)]}
            for vehicle, orders in sorted(vehicle_routes.items())
        ]
        return {**solution, "routes": converted}
    route_map = solution.get("routes")
    if isinstance(route_map, dict):
        converted = []
        for vehicle, route in sorted(route_map.items()):
            if isinstance(route, dict):
                orders = (
                    route.get("orders")
                    or route.get("order_ids")
                    or route.get("stops")
                    or route.get("decision_ids")
                    or route.get("sequence")
                    or route.get("route")
                    or []
                )
            else:
                orders = route if isinstance(route, list) else []
            converted.append({"vehicle": str(vehicle), "orders": [_route_order_id(item) for item in orders if _route_order_id(item)]})
        return {**solution, "routes": converted}
    assignments = solution.get("vehicle_assignments") or solution.get("assignments")
    if isinstance(assignments, dict):
        by_vehicle: dict[str, list[str]] = {}
        for order, vehicle in assignments.items():
            by_vehicle.setdefault(str(vehicle), []).append(str(order))
        return {**solution, "routes": [{"vehicle": vehicle, "orders": orders} for vehicle, orders in sorted(by_vehicle.items())]}
    return solution


def _first_route_list(solution: dict[str, Any]) -> list[Any] | None:
    for key in ["routes", "vehicle_routes", "plans", "route_plan", "vehicle_route_plan"]:
        value = solution.get(key)
        if isinstance(value, list):
            return value
    return None


def _route_order_id(item: Any) -> str:
    if isinstance(item, dict):
        for key in ["order_id", "order", "id", "job_id", "task_id", "item_id", "request_id"]:
            value = item.get(key)
            if value is not None:
                return str(value)
        return ""
    return str(item)


def _unwrap_solution_payload(solution: Any) -> Any:
    payload = solution
    seen = 0
    while isinstance(payload, dict) and seen < 3:
        if isinstance(payload.get("solution"), dict):
            payload = payload["solution"]
        elif isinstance(payload.get("candidate_solution"), dict):
            payload = payload["candidate_solution"]
        elif isinstance(payload.get("final_solution"), dict):
            payload = payload["final_solution"]
        elif isinstance(payload.get("candidate"), dict):
            payload = payload["candidate"]
        else:
            break
        seen += 1
    return payload


def _first_dict(payload: Any, keys: list[str]) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    for key in keys:
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    return None


def _first_list(payload: Any, keys: list[str]) -> list[Any] | None:
    if not isinstance(payload, dict):
        return None
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return None


def _first_present(payload: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        value = payload.get(key)
        if value is not None and value != "":
            return value
    return None


def _canonical_id_list(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    out: list[str] = []
    for item in items:
        if isinstance(item, dict):
            value = _first_present(
                item,
                [
                    "id",
                    "item",
                    "item_id",
                    "set",
                    "set_id",
                    "facility",
                    "facility_id",
                    "resource",
                    "resource_id",
                    "nurse",
                    "nurse_id",
                    "staff",
                    "staff_id",
                    "value",
                ],
            )
        else:
            value = item
        if value not in (None, ""):
            out.append(str(value))
    return out


def _canonical_assignment_map(assignments: Any, *, key_aliases: list[str], value_aliases: list[str]) -> dict[str, str]:
    if isinstance(assignments, dict):
        if isinstance(assignments.get("assignments"), dict):
            assignments = assignments["assignments"]
        return {str(key): str(value) for key, value in assignments.items() if value not in (None, "")}
    if not isinstance(assignments, list):
        return {}
    out: dict[str, str] = {}
    for item in assignments:
        if not isinstance(item, dict):
            continue
        key = _first_present(item, key_aliases)
        value = _first_present(item, value_aliases)
        if key in (None, "") or value in (None, ""):
            continue
        out[str(key)] = str(value)
    return out


def _truthy_selection(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "selected", "open", "chosen", "use", "used"}
    if isinstance(value, dict):
        marker = _first_present(value, ["selected", "open", "chosen", "use", "used", "active", "value"])
        return _truthy_selection(marker)
    return False
