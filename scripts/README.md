# Experiment scripts

Run every script from the repository root. Scripts that build tables read run directories under `outputs/` and `logs/`, which are created by the runners and are not part of the repository.

## Main comparison

| Step | Script |
|---|---|
| MAPLE on NLDO | `llm_tests/run_liveopt_dynamic_nldo_benchmark_full.py` |
| Replay saved Workbenches with new seeds, no model calls | `llm_tests/replay_liveopt_dynamic_nldo_artifacts.py` |
| External agents on NLDO | `baselines/run_nldo_dynamic_public_baselines.py` |
| One-shot benchmarks | `baselines/prepare_static_calibration_manifest.py`, `run_static_calibration.py`, `summarize_static_calibration_runs.py` |
| Score a run directory | `analysis/evaluate_reference_metrics.py` |
| Main dynamic table and heatmap | `analysis/export_main_dynamic_hv_heatmap.py` |
| Stage atlases | `analysis/export_nldo_visual_stage_tables.py` |
| Continuity and first failures of external agents | `analysis/export_nldo_external_continuity_diagnostics.py`, `export_persistent_react_failure_attribution.py` |

## Ablations and mechanism studies

| Study | Scripts |
|---|---|
| Typed search space | `analysis/export_liveopt_tss_mechanism_evidence.py`, `export_liveopt_tss_operator_control.py` |
| Warm and full restarts | `analysis/assemble_liveopt_restart_shadow_comparison.py`, `audit_liveopt_sequential_restart_policies.py`, `audit_semantic_restart_gate.py`, `export_liveopt_restart_selector_regret.py`, `export_landscape_restart_shadow_baseline.py`, `export_liveopt_structural_restart_control.py` |
| State binding | `analysis/build_liveopt_state_binding_challenge.py`, `llm_tests/run_liveopt_state_binding_controller.py`, `analysis/replay_liveopt_state_binding_formal.py`, `export_liveopt_state_binding_evidence.py` |
| Renamed and added entities | `analysis/run_liveopt_churn_discriminator.py`, `export_liveopt_churn_discriminator.py` |
| Other language models | `experiments/run_table2_model_family_q2.py`, `analysis/export_k27_cross_model_main.py`, `export_kimi_model_family_q2.py`, `export_p010_model_family_stability.py` |
| Repeated controllers and token cost | `analysis/export_liveopt_controller_repeat_evidence.py`, `export_liveopt_controller_cost_summary.py` |
| Archive size and reference robustness | `analysis/export_liveopt_archive_cap_sensitivity.py`, `audit_nldo_reference_robustness.py`, `export_nldo_reference_sensitivity.py` |

## Benchmark construction

| Step | Script |
|---|---|
| Build the family pools | `materialize_cobench_exact_small.py`, `materialize_fjsp_exact_small.py`, `materialize_inrc_realistic_dynamic.py`, `materialize_green_vrp_mo.py`, `materialize_cloud_scheduling_mo.py` |
| Export tables and assemble the 15 episodes | `materialize_public_csv_for_remaining_benchmarks.py`, `materialize_public_csv_for_green_vrp.py`, `materialize_nldo_public_csv.py` |
| Reference searches | `generate_moea_references.py`, `analysis/rebuild_moea_reference_stage_grid.py`, `analysis/rebuild_scalar_reference_stage_grid.py` |
