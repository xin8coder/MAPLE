"""Run an agent through the episodes, revealing one request at a time."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .episodes import EPISODE_IDS, STEPS, Step, load
from .scoring import score_state

Agent = Callable[[Step], Any]


def run(
    make_agent: Callable[[], Agent],
    out: str | Path,
    *,
    episodes: Iterable[str] = EPISODE_IDS,
    method: str = "submission",
    seed: int = 0,
    stop_on_failure: bool = True,
) -> list[dict[str, Any]]:
    """Run a fresh agent per episode and write one JSON line per step to ``out``.

    ``make_agent()`` returns a callable that receives a :class:`Step` and returns a
    plan. For multi-objective episodes it may return a list of plans. The callable
    keeps whatever memory it wants between steps of the same episode.

    With ``stop_on_failure`` an episode ends at its first infeasible plan, because
    later steps would score zero anyway. The agent never receives scores.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for name in episodes:
            episode = load(name)
            agent = make_agent()
            for t in range(STEPS):
                record: dict[str, Any] = {"method": method, "seed": seed, "episode": episode.id, "t": t}
                started = time.perf_counter()
                try:
                    record.update(_as_submission(agent(episode.step(t))))
                except Exception as error:  # an agent crash is a failed step, not a failed run
                    record["error"] = f"{type(error).__name__}: {error}"
                record["seconds"] = round(time.perf_counter() - started, 3)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                records.append(record)
                if stop_on_failure:
                    failed = "error" in record
                    if failed or not score_state(episode.id, t, record.get("solution"), record.get("candidate_archive"))["feasible"]:
                        break
    return records


def _as_submission(answer: Any) -> dict[str, Any]:
    if isinstance(answer, list):
        return {"candidate_archive": [item if "solution" in item else {"solution": item} for item in answer]}
    if not isinstance(answer, dict):
        raise TypeError(f"Expected a plan (dict) or a list of plans, got {type(answer).__name__}")
    if "candidate_archive" in answer:
        return {"solution": answer.get("solution") or {}, "candidate_archive": answer["candidate_archive"]}
    return {"solution": answer.get("solution", answer)}
