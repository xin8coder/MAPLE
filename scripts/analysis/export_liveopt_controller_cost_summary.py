#!/usr/bin/env python3
"""Separate code construction from update processing in saved provider costs."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "logs/analysis/liveopt_controller_cost_by_role_20260906"
DEFAULT_TEX = ROOT / "release_artifacts/paper_table_exports/liveopt_controller_cost_rows.tex"
CALL_STAGES = {
    "You fill setup.py and fitness.py slots for a fixed LiveOpt Workbench. Return only requested code blocks.": "code_build",
    "Implement an optimization artifact from a public problem using only a bare callback ABI. Return exactly one complete python code block and no prose.": "code_build",
    "Classify dynamic optimization updates for a fixed LiveOpt Workbench. Return exactly one JSON object.": "localization",
    "Patch public optimization data from a natural-language update. Return exactly one JSON object.": "data_patch",
    "Patch only requested Python code slots for a fixed LiveOpt Workbench. Return code blocks only.": "code_patch",
    "Patch a persistent ordinary Python optimization artifact. Return exactly one complete python code block and no prose.": "code_patch",
}
STAGES = ("code_build", "localization", "data_patch", "code_patch")
RUNS = {
    "LiveOpt": [
        ROOT / f"outputs/liveopt_controller_repeat_p{problem:03d}_liveopt_c{controller}_200x200x3_20260717"
        for problem in (10, 15)
        for controller in (1, 2)
    ],
    "LiveOpt w/o TSS": [
        ROOT / f"outputs/liveopt_controller_repeat_p{problem:03d}_no_tss_c{controller}_200x200x3_20260717"
        for problem in (10, 15)
        for controller in (1, 2)
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--paper-table", type=Path, default=DEFAULT_TEX)
    return parser.parse_args()


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.mean(float(row[key]) for row in rows)


def summarize_calls(trace: list[dict[str, Any]]) -> dict[str, Any]:
    if any(row.get("error") for row in trace):
        raise ValueError("provider error recorded in trace")
    calls = [row for row in trace if row.get("event") == "api_response"]
    if not calls:
        raise ValueError("trace contains no provider responses")
    by_stage = {
        stage: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for stage in STAGES
    }
    for row in calls:
        messages = (row.get("payload") or {}).get("messages") or []
        system = next((msg.get("content") for msg in messages if msg.get("role") == "system"), None)
        stage = CALL_STAGES.get(system)
        if stage is None:
            raise ValueError(f"unclassified provider call: {system!r}")
        counts = by_stage[stage]
        counts["calls"] += 1
        usage = row.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            counts[key] += int(usage.get(key) or 0)
    code_stages = (by_stage["code_build"], by_stage["code_patch"])
    return {
        **{key: sum(stage[key] for stage in by_stage.values()) for key in by_stage["code_build"]},
        "code_calls": sum(stage["calls"] for stage in code_stages),
        "code_tokens": sum(stage["total_tokens"] for stage in code_stages),
        "prompt_cache_hit_tokens": sum(
            int((row.get("usage") or {}).get("prompt_cache_hit_tokens") or 0) for row in calls
        ),
        "provider_latency_seconds": sum(float(row.get("latency_seconds") or 0.0) for row in calls),
        "by_stage": by_stage,
    }


def inspect_run(path: Path) -> dict[str, Any]:
    trace_path = path / "trace/deepseek_calls.jsonl"
    summary_path = path / "summary.json"
    trace = [json.loads(line) for line in trace_path.open(encoding="utf-8")]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "run_dir": str(path.relative_to(ROOT)),
        **summarize_calls(trace),
        "wall_seconds": float(summary.get("latency_seconds") or 0.0),
    }


def main() -> None:
    args = parse_args()
    methods: list[dict[str, Any]] = []
    for method, paths in RUNS.items():
        runs = [inspect_run(path) for path in paths]
        methods.append(
            {
                "method": method,
                "trajectory_count": len(runs),
                "mean_calls": mean(runs, "calls"),
                "mean_prompt_tokens": mean(runs, "prompt_tokens"),
                "mean_completion_tokens": mean(runs, "completion_tokens"),
                "mean_total_tokens": mean(runs, "total_tokens"),
                "mean_code_calls": mean(runs, "code_calls"),
                "mean_code_tokens": mean(runs, "code_tokens"),
                "mean_by_stage": {
                    stage: {
                        key: statistics.mean(run["by_stage"][stage][key] for run in runs)
                        for key in runs[0]["by_stage"][stage]
                    }
                    for stage in STAGES
                },
                "update_processing": (
                    "provider_calls" if method == "LiveOpt" else "reused_public_patches_and_saved_localization"
                ),
                "mean_prompt_cache_hit_tokens": mean(runs, "prompt_cache_hit_tokens"),
                "mean_provider_latency_seconds": mean(runs, "provider_latency_seconds"),
                "mean_wall_seconds": mean(runs, "wall_seconds"),
                "runs": runs,
            }
        )

    code_reduction = 100.0 * (1.0 - methods[0]["mean_code_tokens"] / methods[1]["mean_code_tokens"])
    payload = {
        "protocol": "saved_p010_p015_controller_cost_by_role_v2",
        "provider_or_api_calls": False,
        "scope": "two new controller trajectories on each of P010 and P015; three numerical seeds per trajectory",
        "pricing": "not inferred; provider-reported token and latency records only",
        "comparison_scope": "observed code build, patch, and repair calls; not an end-to-end cost comparison",
        "code_token_reduction_percent": code_reduction,
        "methods": methods,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    labels = {"LiveOpt": r"\method{}", "LiveOpt w/o TSS": r"\method{} w/o TSS"}
    lines = [
        "% Generated by scripts/analysis/export_liveopt_controller_cost_summary.py.",
        "% Code totals include input, output, and repair calls, but exclude localization and data patches.",
        rf"\newcommand{{\LiveOptCodeTokens}}{{{methods[0]['mean_code_tokens'] / 1000.0:.1f}k}}",
        rf"\newcommand{{\NoTSSCodeTokens}}{{{methods[1]['mean_code_tokens'] / 1000.0:.1f}k}}",
        rf"\newcommand{{\TSSCodeTokenReduction}}{{{code_reduction:.1f}\%}}",
        r"\newcommand{\LiveOptControllerCostRows}{%",
    ]
    for row in methods:
        stages = row["mean_by_stage"]
        localization = f"{stages['localization']['total_tokens'] / 1000.0:.1f}k"
        data_patch = f"{stages['data_patch']['total_tokens'] / 1000.0:.1f}k"
        if row["update_processing"] != "provider_calls":
            localization = data_patch = "Reused"
        lines.append(
            f"{labels[row['method']]} & {row['mean_code_calls']:.1f} & "
            f"{row['mean_code_tokens'] / 1000.0:.1f}k & {localization} & {data_patch} & "
            f"{row['mean_total_tokens'] / 1000.0:.1f}k " + r"\\"
        )
    lines.append("}")
    args.paper_table.parent.mkdir(parents=True, exist_ok=True)
    args.paper_table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
