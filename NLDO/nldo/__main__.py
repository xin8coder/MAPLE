"""Command line: ``nldo list``, ``nldo show P010 -t 2``, ``nldo score plans.jsonl``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .episodes import STEPS, load, load_all
from .scoring import score, summarize


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="nldo", description="Natural-language dynamic optimization benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the 15 episodes")
    show = commands.add_parser("show", help="print the request an agent sees at one step")
    show.add_argument("episode")
    show.add_argument("-t", type=int, default=0, choices=range(STEPS), metavar="0-12")
    scorer = commands.add_parser("score", help="score a JSONL file of plans")
    scorer.add_argument("plans", type=Path)
    scorer.add_argument("-o", "--out", type=Path, help="also write per-state rows and the summary as JSON")
    args = parser.parse_args(argv)
    if args.command == "list":
        for episode in load_all():
            kind = "multi-objective" if episode.multi_objective else "single-objective"
            print(f"{episode.id}  {episode.problem:<18}{episode.source:<18}{kind}")
    elif args.command == "show":
        step = load(args.episode).step(args.t)
        print(step.request)
        if step.tables:
            print("\nTables: " + ", ".join(f"{name} ({len(rows)} rows)" for name, rows in step.tables.items()))
        if step.data_patch:
            print(f"\nAttached data patch: {len(step.data_patch['operations'])} operations")
    else:
        lines = args.plans.read_text(encoding="utf-8").splitlines()
        rows = score(json.loads(line) for line in lines if line.strip())
        summary = summarize(rows)
        _print_summary(summary)
        if args.out:
            args.out.write_text(json.dumps({"summary": summary, "states": rows}, indent=1) + "\n", encoding="utf-8")


def _print_summary(summary: list[dict]) -> None:
    print(f"{'method':<24}{'view':<6}{'states':>7}{'solve':>8}{'quality':>9}{'HV':>8}{'IGD':>8}")
    for row in summary:
        cells = [row.get("solve_rate"), row.get("quality"), row.get("hv_ratio"), row.get("igd")]
        text = ["-" if value is None else f"{value:.3f}" for value in cells]
        print(f"{row['method']:<24}{row['view']:<6}{row['states']:>7}{text[0]:>8}{text[1]:>9}{text[2]:>8}{text[3]:>8}")


if __name__ == "__main__":
    main()
