"""Verify carried public state without calling a model or executing its code."""

import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def parameters(row):
    for message in reversed(row.get("messages", [])):
        if message.get("role") == "user":
            payload = json.loads(message["content"])
            return payload["public_context"]["parameters"]
    raise ValueError("Missing saved public input message")


def solver_code(row):
    code = row.get("parsed_output", {}).get("solver_code", "")
    return code if isinstance(code, str) else code.get("code", "")


def publicly_executable(row):
    execution = row.get("code_execution", {})
    return bool(row.get("public_state_available", True)
                and execution.get("compile_success") and execution.get("runtime_success")
                and row.get("solution"))


def compact_matches(actual, original, max_items=80, max_list=20):
    # Serialized dictionaries may have sorted keys. Check the recorded projection,
    # not a newly truncated prefix whose order may differ from the runtime's.
    if isinstance(original, dict):
        if not isinstance(actual, dict):
            return False
        keys = set(actual)
        if len(original) > max_items:
            if actual.get("...") != "truncated":
                return False
            keys.discard("...")
            if len(keys) != max_items or not keys <= original.keys():
                return False
        elif keys != original.keys():
            return False
        return all(compact_matches(actual[k], original[k], max_items, max_list) for k in keys)
    if isinstance(original, list):
        return (isinstance(actual, list) and len(actual) == min(len(original), max_list)
                and all(compact_matches(a, b, max_items, max_list)
                        for a, b in zip(actual, original)))
    return type(actual) is type(original) and actual == original


def validate_persistent_lineage(rows):
    previous, stages, histories, evidence = {}, {}, {}, []
    for row in sorted(rows, key=lambda r: (r["episode_id"], int(r["stage_index"]))):
        if row.get("method") != "persistent_react":
            continue
        ep, stage = row["episode_id"], int(row["stage_index"])
        label = f"{ep} t{stage:02d}"
        if stage != stages.get(ep, -1) + 1:
            raise ValueError(f"{label}: missing or duplicate predecessor stage")
        p = parameters(row)
        history = p["public_update_history"]
        if len(history) != stage or (stage > 0 and history[:-1] != histories.get(ep, [])):
            raise ValueError(f"{label}: non-cumulative public update history")
        carried = p["persistent_react_carried_state"]
        predecessor = previous.get(ep, {})
        expected_code = solver_code(predecessor)
        if carried.get("previous_stage_solver_code", "").strip() != expected_code.strip():
            raise ValueError(f"{label}: stale or missing carried code; regenerate the dependent suffix")
        answer = predecessor.get("parsed_output", {}).get("final_answer", {})
        if not compact_matches(carried.get("previous_accepted_final_answer", {}), answer):
            raise ValueError(f"{label}: stale or missing carried final answer")
        if not compact_matches(p.get("previous_accepted_public_output", {}), predecessor.get("solution", {})):
            raise ValueError(f"{label}: stale or missing carried public plan")
        evidence.append({"episode_id": ep, "stage_index": stage,
                         "predecessor_stage": predecessor.get("stage_index"),
                         "carried_code_sha256": digest(expected_code.strip()),
                         "carried_answer_sha256": digest(carried.get("previous_accepted_final_answer", {})),
                         "public_tables_sha256": digest(p["tables"]),
                         "public_history_sha256": digest(history)})
        if publicly_executable(row):
            previous[ep] = row
        stages[ep], histories[ep] = stage, history
    return evidence
