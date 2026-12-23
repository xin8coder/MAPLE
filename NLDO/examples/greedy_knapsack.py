"""Smallest complete agent: a greedy knapsack rule on episode P001. No model needed.

    python examples/greedy_knapsack.py
"""

import re

import nldo


def make_agent():
    memory = {}

    def agent(step):
        if step.t == 0:
            memory.update(step.tables)
        else:
            # A real agent would read the request with a language model. This rule only
            # catches "item I03's public value by 6" and ignores everything else.
            change = re.search(r"(increases|raises|lowers|decreases) item (I\d+)'s public value by (\d+)", step.request)
            if change:
                sign = 1 if change[1] in ("increases", "raises") else -1
                for row in memory["items"]:
                    if row["id"] == change[2]:
                        row["value"] = float(row["value"]) + sign * int(change[3])
        room = float(memory["constraints"][0]["capacity"])
        chosen = []
        for row in sorted(memory["items"], key=lambda r: -float(r["value"]) / float(r["weight"])):
            if float(row["weight"]) <= room:
                chosen.append(row["id"])
                room -= float(row["weight"])
        return {"selected_items": chosen}

    return agent


if __name__ == "__main__":
    records = nldo.run(make_agent, "runs/greedy.jsonl", episodes=["P001"], method="greedy")
    for row in nldo.summarize(nldo.score(records)):
        print(row)
