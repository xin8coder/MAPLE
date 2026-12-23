"""Load the public side of the benchmark: requests, tables and plan formats."""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parent / "data"
EPISODE_IDS = tuple(f"P{i:03d}" for i in range(1, 16))
STEPS = 13


@dataclass(frozen=True)
class Step:
    """What an agent sees at one step.

    ``tables`` holds the initial CSV rows at t=0 and is ``None`` afterwards: later
    changes arrive in ``request`` only, plus ``data_patch`` when new rows are attached.
    """

    episode: str
    t: int
    request: str
    multi_objective: bool
    objectives: list[str] | None
    output_format: dict[str, Any]
    tables: dict[str, list[dict[str, str]]] | None = None
    data_patch: dict[str, Any] | None = None


@dataclass(frozen=True)
class Episode:
    id: str
    problem: str
    source: str
    multi_objective: bool
    objectives: list[str] | None
    request: str
    output_format: dict[str, Any]
    scoring_rules: dict[str, Any]
    updates: list[dict[str, Any]]
    table_paths: dict[str, Path] = field(repr=False)

    def tables(self) -> dict[str, list[dict[str, str]]]:
        """Initial tables as lists of rows. Cell values are strings, as in the CSV files."""
        out = {}
        for name, path in self.table_paths.items():
            with path.open(encoding="utf-8", newline="") as handle:
                out[name] = list(csv.DictReader(handle))
        return out

    def step(self, t: int) -> Step:
        common = {
            "episode": self.id,
            "t": t,
            "multi_objective": self.multi_objective,
            "objectives": copy.copy(self.objectives),
            "output_format": copy.deepcopy(self.output_format),
        }
        if t == 0:
            return Step(request=self.request, tables=self.tables(), **common)
        update = self.updates[t - 1]
        return Step(request=update["request"], data_patch=copy.deepcopy(update.get("data_patch")), **common)

    def steps(self) -> list[Step]:
        return [self.step(t) for t in range(STEPS)]


def normalize_id(episode: str) -> str:
    """Accept both ``P007`` and ``NLDO-P007``."""
    short = str(episode).upper().removeprefix("NLDO-")
    if short not in EPISODE_IDS:
        raise ValueError(f"Unknown episode {episode!r}; expected P001 to P015")
    return short


def load(episode: str) -> Episode:
    folder = DATA / "episodes" / normalize_id(episode)
    raw = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
    paths = {name: folder / relative for name, relative in raw.pop("tables").items()}
    return Episode(table_paths=paths, **raw)


def load_all() -> list[Episode]:
    return [load(episode) for episode in EPISODE_IDS]


def apply_patch(tables: dict[str, list[dict[str, Any]]], patch: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return a copy of ``tables`` with the rows attached to an update written in."""
    tables = copy.deepcopy(tables)
    for operation in patch.get("operations", []):
        _, name, *rest = operation["path"]
        kind = operation["op"]
        if kind == "replace_table":
            tables[name] = copy.deepcopy(operation["value"])
        elif kind == "update_row":
            match = {key: str(value) for key, value in operation["match"].items()}
            rows = [row for row in tables[name] if all(str(row.get(key)) == value for key, value in match.items())]
            if not rows:
                raise ValueError(f"No row {match} in table {name!r}")
            for row in rows:
                row.update(copy.deepcopy(operation["values"]))
        elif kind == "set_value":
            for row in tables[name]:
                row[rest[0]] = operation["value"]
        else:
            raise ValueError(f"Unknown patch operation {kind!r}")
    return tables
