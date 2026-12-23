import json
from pathlib import Path

import pytest

import nldo
from nldo.episodes import EPISODE_IDS, STEPS
from nldo.scoring import _references

ROOT = Path(__file__).resolve().parents[1]


def reference_plans(episode):
    for t, row in enumerate(_references()[episode]):
        reference = row["reference"]
        if "front" in reference:
            yield {"episode": episode, "t": t, "candidate_archive": [{"solution": p["solution"]} for p in reference["front"]]}
        else:
            yield {"episode": episode, "t": t, "solution": reference["solution"]}


def test_benchmark_has_15_episodes_with_12_updates():
    episodes = nldo.load_all()
    assert len(episodes) == 15
    assert sum(len(e.updates) for e in episodes) == 180
    assert sum(e.multi_objective for e in episodes) == 6


@pytest.mark.parametrize("episode", EPISODE_IDS)
def test_reference_plans_get_full_marks(episode):
    for row in nldo.score(reference_plans(episode)):
        assert row["counted"]
        if "quality" in row:
            assert row["quality"] == 1.0
        else:
            assert row["hv_ratio"] == pytest.approx(1.0, abs=2e-5)
            assert row["igd"] == pytest.approx(0.0, abs=2e-5)


def test_paper_table_is_reproduced():
    lines = (ROOT / "baselines/external_agents.jsonl").read_text(encoding="utf-8").splitlines()
    summary = {(r["method"], r["view"]): r for r in nldo.summarize(nldo.score(map(json.loads, lines)))}
    expected = {
        "Persistent ReAct": (0.513, 0.501, 0.115, 0.042),
        "ReAct": (0.333, 0.333, 0.026, 0.023),
        "OptiMUS": (0.282, 0.281, 0.128, 0.084),
        "ORLM": (0.120, 0.120, 0.0, 0.0),
        "OptimAI": (0.077, 0.077, 0.115, 0.051),
        "OR-LLM-Agent": (0.111, 0.111, 0.128, 0.046),
    }
    for method, values in expected.items():
        single, multi = summary[method, "DS"], summary[method, "DM"]
        found = (single["solve_rate"], single["quality"], multi["solve_rate"], multi["hv_ratio"])
        assert found == pytest.approx(values, abs=6e-4), method


def test_first_failure_zeroes_the_rest_of_the_episode():
    plans = list(reference_plans("P004"))
    plans[5]["solution"] = {"assignments": {}}
    rows = nldo.score(plans)
    assert [row["counted"] for row in rows] == [True] * 5 + [False] * 8
    assert nldo.summarize(rows)[1]["solve_rate"] == pytest.approx(5 / 13, abs=1e-4)


@pytest.mark.parametrize("answer", [None, {}, [], "text", {"assignments": 3}, {"roster": {"a|b|c": "x"}}, {"routes": [1, None]}])
def test_unusable_answers_are_infeasible(answer):
    for episode in ("P001", "P002", "P004", "P007", "P010", "P013"):
        if episode == "P001" and answer:
            continue  # unknown item ids are ignored, which leaves a valid empty selection
        assert not nldo.score_state(episode, 0, answer)["feasible"], episode


def test_agents_see_no_hidden_fields():
    text = " ".join(p.read_text(encoding="utf-8") for p in (Path(nldo.__file__).parent / "data/episodes").rglob("*.json"))
    for word in ("hidden_", "oracle", "reference_trajectory", "reference_hv", "pareto_archive\": ["):
        assert word not in text


def test_attached_rows_match_the_scored_state():
    for name in ("P010", "P011", "P012"):
        episode = nldo.load(name)
        tables = episode.tables()
        for t in range(1, STEPS):
            step = episode.step(t)
            if step.data_patch:
                tables = nldo.apply_patch(tables, step.data_patch)
        truth = {order["id"]: order for order in _references()[name][12]["state"]["orders"]}
        for row in tables["orders"]:
            assert (float(row["x"]), float(row["y"])) == (truth[row["id"]]["x"], truth[row["id"]]["y"])


def test_runner_reveals_one_step_at_a_time(tmp_path):
    seen = []

    def make_agent():
        def agent(step):
            seen.append((step.episode, step.t, step.tables is not None))
            if step.t == 3:
                raise RuntimeError("model stopped")
            return _references()[step.episode][step.t]["reference"]["solution"]

        return agent

    records = nldo.run(make_agent, tmp_path / "out.jsonl", episodes=["P004"])
    assert seen == [("P004", 0, True), ("P004", 1, False), ("P004", 2, False), ("P004", 3, False)]
    assert records[-1]["error"] == "RuntimeError: model stopped"
    saved = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(row["counted"] for row in nldo.score(saved)) == 3
