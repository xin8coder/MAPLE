# Paper-run inputs

To evaluate an agent, use [NLDO/](../NLDO/). This folder keeps the inputs of the recorded experiments.

| Path | Contents |
|---|---|
| `evo2_dynoptbench/public_csv/nldo_15episodes_12updates_csv.jsonl` | NLDO as given to the agents in the recorded runs |
| `evo2_dynoptbench/public_csv/<family>/` | Tables of every instance |
| `evo2_dynoptbench/public_csv/*_6episodes_csv.jsonl` | The family pools from which the 15 episodes were selected |
| `evo2_dynoptbench/public_csv/nldo_15episodes_10updates_csv.jsonl` | The stream before the two late updates were added |
| `evo2_dynoptbench/compressed_plan/` | Family pools before the tables were exported to CSV |
| `static_calibration/` | One-shot problems (NLP4LP and NL4Opt samples) |

In the recorded runs, the P010–P015 requests describe some routing and cloud formulas less precisely than the final benchmark. `NLDO/` contains the final wording and references. Published scores evaluate the recorded plans with that final scorer.
