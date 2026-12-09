# Script guide

[Documentation index](README.md) · [Project structure](project_structure.md)

Run commands from the repository root using `uv run python scripts/.../name.py`.
Historical launchers preserve the recipes behind the saved experiments. Some start training,
wait for predecessor jobs or mutate run outputs; their presence does not mean a stopped study should be resumed.

## Rebuild the final report

These commands read saved trajectories and measurements and regenerate the reports and figures. They do not train models.

```bash
uv run python scripts/reward_diagnosis/recovery_summary.py
uv run python scripts/reward_diagnosis/final_report.py
```

The main report is [Reward and training diagnosis](reports/reward_diagnosis.md).
The [temperature recovery section](reports/temperature_recovery.md) is generated separately and included by the main report generator.
Both require the saved local `runs/reward_diagnosis/` artifacts.

## General commands

| Script | Purpose |
|---|---|
| [run_seeds.py](../scripts/run_seeds.py) | Run/resume the initial MSE recipe across seeds |
| [summarize_runs.py](../scripts/summarize_runs.py) | Generate an aggregate report for completed seed directories |
| [convert_original.py](../scripts/convert_original.py) | Extract original data and models from the legacy archive |

## Reward diagnosis and historical studies

| Script | Purpose |
|---|---|
| [calibrate.py](../scripts/reward_diagnosis/calibrate.py) | Controlled S1 calibration; select on March 2016, not the April-November benchmark. |
| [centered_power.py](../scripts/reward_diagnosis/centered_power.py) | Check S2 before spending time on another forecasting sweep. |
| [centered_reward.py](../scripts/reward_diagnosis/centered_reward.py) | Test reward centering once stable feedback removes the catastrophic initial actions. |
| [check_history_port.py](../scripts/reward_diagnosis/check_history_port.py) | Compare the prototype and library thermal-history rollouts. |
| [check_history_s2.py](../scripts/reward_diagnosis/check_history_s2.py) | Evaluate the S2 utility gate for the history study. |
| [check_train_capacity.py](../scripts/reward_diagnosis/check_train_capacity.py) | Check cold training weather separately from the milder validation/test periods. |
| [compare_finetune_initial.py](../scripts/reward_diagnosis/compare_finetune_initial.py) | Guard against apparent gains caused by weakening the extra-trained S1 control. |
| [continue_history.py](../scripts/reward_diagnosis/continue_history.py) | Continue the same learner state; retain the one-million-step results separately. |
| [critic_check.py](../scripts/reward_diagnosis/critic_check.py) | Inspect the fitted critic for the earlier validated recipe. |
| [current_baseline_metrics.py](../scripts/reward_diagnosis/current_baseline_metrics.py) | Recompute the current history baseline measurements. |
| [diagnose_baselines.py](../scripts/reward_diagnosis/diagnose_baselines.py) | Replay saved policies and a privileged-state thermostat; no agent training. |
| [final_evaluate.py](../scripts/reward_diagnosis/final_evaluate.py) | Evaluate frozen diagnostic candidates without fitting or changing any model. |
| [final_report.py](../scripts/reward_diagnosis/final_report.py) | Rebuild the overnight diagnosis from saved measurements only. |
| [followup.py](../scripts/reward_diagnosis/followup.py) | Expand only after validation, retaining every completed policy and evaluation. |
| [frozen_thermal.py](../scripts/reward_diagnosis/frozen_thermal.py) | Prototype a bounded correction around the learned thermal network, without library changes. |
| [history_initials.py](../scripts/reward_diagnosis/history_initials.py) | Prepare the same Gaussian warm start for any cluster size; do not train policies here. |
| [interim.py](../scripts/reward_diagnosis/interim.py) | Summarize available intermediate diagnostic results. |
| [model_reference.py](../scripts/reward_diagnosis/model_reference.py) | Privileged one-step reference: a feasibility/incentive check, not an RL competitor. |
| [record_interruption.py](../scripts/reward_diagnosis/record_interruption.py) | Preserve interrupted training files and recovery metadata. |
| [recovery_summary.py](../scripts/reward_diagnosis/recovery_summary.py) | Temperature-only comparison using cached trajectories, with no new training or rollouts. |
| [run_finetune.py](../scripts/reward_diagnosis/run_finetune.py) | Separate thermal learning from power fine-tuning, with an equally trained S1 control. |
| [run_history_study.py](../scripts/reward_diagnosis/run_history_study.py) | Matched-budget power/forecast pilot using the validated plain-neural state. |
| [thermal_history.py](../scripts/reward_diagnosis/thermal_history.py) | Prototype observable thermal memory; keep it out of the library until validated. |
| [warm_start.py](../scripts/reward_diagnosis/warm_start.py) | Test the smaller fix: fine-tune saved Gaussian policies without changing their inputs. |
| [winter_diagnosis.py](../scripts/reward_diagnosis/winter_diagnosis.py) | Read-only winter capacity checks after final selection; never fit or tune a policy. |

## Stopped initial MSE sweep

| Script | Purpose |
|---|---|
| [additional_baselines.py](../scripts/comfort_mse/additional_baselines.py) | Train the other cluster baselines while the four-house pilot finishes. |
| [check_forecasters.py](../scripts/comfort_mse/check_forecasters.py) | Validate saved forecasters on the new baseline profiles before fitting replacements. |
| [full_sweep.py](../scripts/comfort_mse/full_sweep.py) | Finish the four-house pilot, then reuse it in the full cluster-size comparison. |
| [legacy_control.py](../scripts/comfort_mse/legacy_control.py) | Matched scenario-1 control using the old reward, without changing the main runs. |
| [more_seeds.py](../scripts/comfort_mse/more_seeds.py) | After seeds 0/1, run seeds 2/3 and combine the saved results without retraining 0/1. |
