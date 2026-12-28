# NLDO

**Natural-Language Dynamic Optimization**: 15 optimization problems whose requirements keep changing in natural language.

Each episode starts from a request and a set of tables, followed by 12 updates. After every message the agent returns a complete, current plan. NLDO measures whether the plan is feasible, how good it is, and how long the agent keeps the problem correct.

This folder is self-contained. It needs Python 3.10+ and no other package, and does not use the MAPLE code around it.

```bash
pip install ./NLDO        # from the repository root
nldo list                 # the 15 episodes
nldo show P010 -t 5       # what an agent sees at step 5
```

## Episodes

| Episodes | Problem | Extended from | Objectives |
|---|---|---|---|
| P001 | Knapsack | CO-Bench / OR-Library | total value |
| P002 | Facility location | CO-Bench / OR-Library | opening + service cost |
| P003 | Set cover | CO-Bench / OR-Library | total cost |
| P004–P006 | Flexible job shop | Brandimarte FJSP | weighted tardiness or machine cost |
| P007–P009 | Nurse rostering | INRC-II | roster penalty |
| P010–P012 | Green vehicle routing | Green VRP | distance, lateness, emission |
| P013–P015 | Cloud placement | Energy-aware placement | energy, load imbalance |

Step 0 is the initial request; steps 1–12 are the updates. Some updates refer back to earlier ones ("the customer in the congestion note"), so an agent needs memory. In P007–P015 the last two updates replace a large part of the data and attach the new rows as a `data_patch`.

Results are reported in four views:

| | Single-objective (9 episodes) | Multi-objective (6 episodes) |
|---|---|---|
| **Step 0 only** | SS | SM |
| **Steps 0–12** | DS | DM |

## Run an agent

`make_agent()` is called once per episode and returns a function from a step to a plan. The runner reveals one request at a time.

```python
import nldo

def make_agent():
    memory = []
    def agent(step):
        memory.append(step.request)     # step.tables at t=0, step.data_patch when rows are attached
        return my_solver(memory, step)  # one plan, or a list of plans if step.multi_objective
    return agent

nldo.run(make_agent, "runs/mine.jsonl", method="mine")
```

```bash
nldo score runs/mine.jsonl
```

Two complete examples: [greedy_knapsack.py](examples/greedy_knapsack.py) runs without a model, and [llm_agent.py](examples/llm_agent.py) works with any OpenAI-compatible endpoint.

## Submission format

You can also skip the runner and write one JSON line per step:

```json
{"method": "mine", "seed": 0, "episode": "P001", "t": 0, "solution": {"selected_items": ["I02", "I04"]}}
{"method": "mine", "seed": 0, "episode": "P010", "t": 0, "candidate_archive": [{"solution": {"routes": [{"vehicle": "V1", "orders": ["O001"]}]}}]}
```

`method` and `seed` are optional. The plan format of each episode is in `step.output_format`. Reported objective values are ignored; the scorer recomputes them.

## Metrics

A step is solved if the submission contains a feasible plan. After the first unsolved step, the rest of the episode counts as zero, because the user no longer has a valid plan to build on. Missing steps are unsolved.

| Metric | Definition |
|---|---|
| Solve rate | share of steps solved before the first failure |
| Quality (SS, DS) | `1 - gap / max(\|value\|, \|reference\|, 1)`, averaged over all steps |
| HV ratio (SM, DM) | hypervolume of the feasible plans divided by that of the reference front, averaged over all steps |
| IGD (SM, DM) | inverted generational distance to the reference front, averaged over solved steps |

An HV ratio can slightly exceed 1, since the reference front is a best-known set. It merges ten independent NSGA-II searches (population 500, 500 generations) for each of the 78 multi-objective states.

`nldo.score_state(episode, t, solution, candidate_archive)` scores a single plan. `nldo.score(records)` and `nldo.summarize(rows)` produce per-step rows and the four views. Report results on all 15 episodes; the scorer averages over the episodes present in the file.

## Published results

Steps 0–12, from the MAPLE paper. MAPLE is the mean of ten search seeds.

| Method | DS solve | DS quality | DM solve | DM HV |
|---|---|---|---|---|
| MAPLE | 1.000 | 0.951 | 1.000 | 0.875 |
| Persistent ReAct | 0.513 | 0.501 | 0.115 | 0.042 |
| ReAct | 0.333 | 0.333 | 0.026 | 0.023 |
| OptiMUS | 0.282 | 0.281 | 0.128 | 0.084 |
| ORLM | 0.120 | 0.120 | 0.000 | 0.000 |
| OR-LLM-Agent | 0.111 | 0.111 | 0.128 | 0.046 |
| OptimAI | 0.077 | 0.077 | 0.115 | 0.051 |

The plans of the six external agents are included, so their rows can be recomputed:

```bash
nldo score NLDO/baselines/external_agents.jsonl
```

These runs also required each agent's own output fields to be present; steps that failed this check carry an `error` entry.

## Files

```text
nldo/data/episodes/P001 … P015/    episode.json and tables/*.csv, everything an agent may see
nldo/data/private/                 true states, reference solutions and update annotations
nldo/                              loader, runner, scorer and command line
baselines/                         recorded plans of the external agents
examples/  tests/
```

`nldo/data/private/` is for scoring and analysis only. Keep it out of prompts, tools and training data. `annotations.json` labels every update with its change type, difficulty and the earlier events it refers to.

## Development

```bash
pip install pytest && python -m pytest NLDO/tests -q
```

Code is released under the [ISC License](LICENSE). The problem families extend public benchmarks: CO-Bench and OR-Library, Brandimarte's flexible job shop instances, INRC-II, green vehicle routing, and energy-aware cloud placement. Please cite them together with NLDO.
