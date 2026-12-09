# Reward and training diagnosis

[Documentation index](../README.md) · [Diagnosis summary](../reward_diagnosis.md)

Figures and [measurement tables](measurements/) are included with this report. Full model checkpoints and raw trajectories remain in the local `runs/` directories.

The initial MSE recipe was stopped. Thermal control improved strongly on March and April–November with a better observation and additional training, but the fresh December check exposed remaining cold-weather weakness. Power/forecast training failed repeatable paired checks, so wider house-count/seed expansion was stopped. Completed results and failed trials are retained separately.

## What was wrong

1. **The first reward was weak near the comfort boundary.** With error `e=T−21` and `h=max(abs(e)−0.5,0)`, the old temperature reward was `exp(−0.5*e²)−0.1*h`. The initial replacement was `1−0.2*e²−4*h²`. At 21.6 °C those give 0.8253 and 0.8880 respectively, so the new reward tolerated that small violation more readily. At 22 °C they give 0.5565 and −0.2. A larger penalty far outside the band did not imply a larger penalty at its edge.

2. **The critic was poorly conditioned.** In the failed four-house seed-0 MSE policy, the saved critic was almost constant (value std about 0.000012) and its last hidden layer was fully saturated at absolute activations above 0.99. Numerical reward scaling improved fitting diagnostics but did not restore satisfactory control. This is evidence of an optimization problem, not proof that reward scale alone caused the failure.

3. **The original state omitted useful thermal history.** It observed individual indoor temperatures, outdoor temperature and aggregate powers, but no previous signed house actions or indoor temperatures. Hidden wall temperatures can require very different actions for the same room temperature. In a constructed example at room 21 °C/outdoor 0 °C, holding 21 °C requires an action of 0.320 with 13 °C walls and 0.088 with 18 °C walls. This establishes possible state ambiguity, not its frequency.

4. **The old scenario 4 was effectively scenario 2.** Archived S4 weights matched S2 and did not receive a forecaster. Corrected S4 now loads the LSTM and observes eight normalized powers over the next two hours. S3 observes peak margin and timing. Current indoor temperatures remain separate for every house in every scenario; there is no scenario 5.

5. **Extra power training can weaken a good controller.** Full-network fine-tuning sometimes worsened temperature control or raised consumption. Comparisons therefore include an equally trained S1 control and the unchanged starting thermal policy. Improvement against a weakened S1 alone is insufficient.

Lower variation does not guarantee comfort: persistent house-specific biases matter too. The frozen-network trial's seed-0 cluster mean was 21.005 °C, but one house averaged +0.573 °C above setpoint. Its comfort fell to 81.14% even with the base network frozen. `temperature_error_decomposition.csv` separates within-house variance from squared house biases; `final_metrics_by_house.csv` exposes each house rather than hiding it in the cluster mean.

The later tightly controlled fine-tuning runs had final training-batch critic explained variance around 0.94–0.97. Their lack of power improvement therefore cannot simply be attributed to the original collapsed-critic symptom. The privileged reference's objective gain is only about 0.0007 with `(1,4)` and 0.0037 with `(0.2,40)`; ordinary temperature-control errors can easily outweigh that opportunity. This is a measured scale comparison, not a proof of a unique optimizer failure.

A simple integral thermostat achieved 99.8% March comfort and 99.97% April–November comfort. A wall-state oracle reached 100% in those periods. The cold 2015 training period had 65 quarter-hours at full heating below 20.5 °C (0.25%, minimum 19.46 °C for the greedy oracle). Limited cold-weather capacity cannot explain the original broad failure. Simulator physics and capacity were retained.

## Reward and training changes

All quadratic variants use `mean(1−a*e²−b*h²)`. This is continuous with a continuous first derivative at the comfort edges; the squared hinge has zero extra slope exactly at the edge and increases curvature outside. Negative rewards are allowed. Tested `(a,b)` pairs were `(0.2,4)` initially, `(1,4)` for thermal learning, and `(0.2,40)` to allow in-band flexibility while sharply penalizing excursions. They are distinct recorded configurations, not silently changed historical results.

![Reward curves](figures/reward_curves.png)

The power term remains `−factor*P*5e−5/n`, with factor 1 above the training-profile threshold and 0.7 below it. S1 has no power penalty. S2–S4 share the power penalty; only S3/S4 receive forecasts. Learning on `(raw_reward−1)*0.01` improves numerical conditioning without changing the optimal continuing discounted objective. Reported rewards are unscaled.

The successful thermal policy observes current/previous indoor temperatures, previous signed actions, outdoor temperature, powers and a daily sine/cosine clock. Indoor temperatures are encoded as `(T−21)/5`. It starts from the saved Gaussian actor with an affine input conversion, zero weights on new features and a fresh critic, then receives two million additional requested steps. The neural architecture remains two 32-unit hidden layers. No wall-state input or fixed feedback controller is used by this policy. Its gains combine state, initialization, conditioning and more training; this is not a reward-only causal comparison.

The prototype-to-library port reproduced every March observation, temperature, power and reward exactly for both seeds and both action modes. Resuming from per-batch checkpoints also matches uninterrupted training exactly. Checkpoints include actor, critic, optimizer, random generators, simulator state and observation.

### Calibration record

All candidates used four houses and seeds 0/1. `passed` below means the March comfort gate only. Thermostat-based candidates inherited a hand-coded prior and did not pass the later power-benefit check. Most candidates used 1M requested steps; history +2M is a continuation to 2M. Gaussian warm starts also have the saved model's earlier 1M. These are sequential diagnostic trials, not independent confirmatory comparisons.

| variant | passed | minimum_mean_comfort_pct | mean_validation_rmse_c |
|---|---|---|---|
| scale_only | False | 10.971 | 1.438 |
| edge_and_scale | False | 15.113 | 1.414 |
| edge_and_small_scale | False | 12.853 | 1.594 |
| centered_scale | False | 1.579 | 2.713 |
| centered_small_scale | False | 2.008 | 2.654 |
| history_only | False | 51.588 | 0.995 |
| pi_residual | False | 87.601 | 0.347 |
| pi_residual_more_noise | False | 76.478 | 0.402 |
| pi_residual_bounded | True | 99.824 | 0.221 |
| warm_start | False | 17.574 | 0.926 |
| pi_residual_bounded_centered_reward | True | 99.832 | 0.178 |
| thermal_history | False | 77.218 | 0.402 |
| thermal_history_2m | True | 95.270 | 0.251 |

## Temperature recovery

March 2016 only. Each row is mean ± sample standard deviation over seeds 0 and 1. The Gaussian models are reused. History candidates add state features, reset the critic and fine-tune those models; their extra budgets are shown, so this is not a reward-only comparison. All startup intervals are included.

| Method | Actions | Comfort (%) | RMSE (°C) | Per-house temporal std (°C) |
|---|---|---|---|---|
| Gaussian | mean | 40.411 ± 3.392 | 0.950 ± 0.131 | 0.417 ± 0.021 |
| Gaussian | sampled | 38.483 ± 1.331 | 1.013 ± 0.125 | 0.544 ± 0.001 |
| initial_MSE | mean | 22.371 ± 11.571 | 1.570 ± 1.000 | 0.593 ± 0.252 |
| initial_MSE | sampled | 23.543 ± 13.086 | 1.627 ± 0.970 | 0.715 ± 0.232 |
| +1M history | mean | 79.024 ± 2.554 | 0.402 ± 0.012 | 0.197 ± 0.019 |
| +1M history | sampled | 67.217 ± 2.073 | 0.517 ± 0.014 | 0.380 ± 0.005 |
| +2M history | mean | 97.593 ± 3.285 | 0.251 ± 0.054 | 0.153 ± 0.009 |
| +2M history | sampled | 83.081 ± 6.356 | 0.375 ± 0.046 | 0.317 ± 0.014 |

![Temperature recovery](figures/comfort_recovery.png)

Per-house temporal standard deviation measures variation within each house before averaging; it does not mix persistent temperature differences between houses into the variation metric.


The reduction in per-house temporal standard deviation averages about 63% for mean actions and 42% for sampled actions on March, relative to the reused Gaussian policies. Lower within-house variation is established here; these percentages include all the changes and extra training above.

## Power/forecast pilot

`comfort_history` starts every branch from the same prepared Gaussian policy for a matched +2M budget; S3/S4 were deferred after unconvincing S2 results. The two full fine-tuning studies instead share the completed +2M thermal actor, use a fresh critic and initial action std 0.005, and give every scenario a further 1M steps including S1. The frozen-network prototype retains the learned thermal actor and trains a bounded ±0.02 neural mean correction. It changes the policy parameterization and remains an experimental runner unless explicitly promoted. Its frozen weights are checked exactly.

![Power pilots](figures/power_pilots.png)

![Fine-tuning learning curves](figures/finetune_learning.png)

March mean-action measurements, four houses. Changes use the same study/seed S1 and its threshold. Different studies have different S1 profiles, so peak percentages are not directly comparable across studies.

| study | seed | scenario | comfort_pct | temp_rmse_c | mean_temp | energy_kwh_change_pct | peak_energy_kwh_change_pct |
|---|---|---|---|---|---|---|---|
| comfort_history | 0 | 1 | 95.270 | 0.290 | 20.959 | 0.000 | 0.000 |
| comfort_history | 0 | 2 | 98.782 | 0.247 | 21.071 | 0.476 | 2.588 |
| comfort_history | 1 | 1 | 99.916 | 0.213 | 20.997 | 0.000 | 0.000 |
| comfort_history | 1 | 2 | 94.850 | 0.292 | 20.975 | -0.099 | -0.527 |
| comfort_finetune | 0 | 1 | 89.163 | 0.307 | 21.176 | 0.000 | 0.000 |
| comfort_finetune | 0 | 2 | 93.960 | 0.270 | 21.163 | -0.055 | -0.258 |
| comfort_finetune | 0 | 3 | 94.489 | 0.325 | 21.265 | 0.377 | 1.983 |
| comfort_finetune | 0 | 4 | 87.584 | 0.296 | 21.132 | -0.189 | -1.518 |
| comfort_finetune | 1 | 1 | 95.195 | 0.305 | 20.953 | 0.000 | 0.000 |
| comfort_finetune | 1 | 2 | 98.648 | 0.260 | 21.036 | 0.358 | 1.728 |
| comfort_finetune | 1 | 3 | 97.102 | 0.277 | 21.058 | 0.451 | 2.096 |
| comfort_finetune | 1 | 4 | 97.169 | 0.269 | 21.026 | 0.317 | 1.110 |
| comfort_band | 0 | 1 | 97.211 | 0.346 | 21.188 | 0.000 | 0.000 |
| comfort_band | 0 | 2 | 99.572 | 0.308 | 21.143 | -0.193 | -1.081 |
| comfort_band | 0 | 3 | 88.189 | 0.359 | 21.267 | 0.332 | 1.740 |
| comfort_band | 0 | 4 | 76.882 | 0.407 | 21.224 | 0.146 | 0.515 |
| comfort_band | 1 | 1 | 95.674 | 0.298 | 21.093 | 0.000 | 0.000 |
| comfort_band | 1 | 2 | 87.282 | 0.371 | 21.050 | -0.182 | -0.743 |
| comfort_band | 1 | 3 | 80.738 | 0.364 | 21.022 | -0.296 | -1.661 |
| comfort_band | 1 | 4 | 96.715 | 0.234 | 20.981 | -0.476 | -2.578 |
| comfort_residual | 0 | 1 | 81.141 | 0.369 | 21.005 | 0.000 | 0.000 |
| comfort_residual | 1 | 1 | 92.154 | 0.283 | 21.067 | 0.000 | 0.000 |

The same power-penalized objective is applied to S1 when comparing reward. Raw S1 temperature-only reward cannot be directly compared to S2–S4 reward. Positive gains must survive excluding the first day as well as including startup. See `final_paired_objectives.csv` and each fine-tuning study's `results/initial_policy_comparison.csv`.

The March comfort gate requires each seed to have mean-action comfort ≥80%, RMSE ≤0.5 °C, absolute mean-temperature bias ≤0.2 °C, and sampled comfort ≥60%. Expansion also requires at least one power scenario to improve the common objective on both seeds, including after day one, and reduce energy by >0.1% or peak energy by >1% on both. These are engineering pilot gates, not significance tests. Passing against the extra-trained control must also withstand the unchanged-initial-policy comparison.

## Forecast delivery and quality

| study | seed | scenario | online_mape_pct | persistence_mape_pct |
|---|---|---|---|---|
| comfort_finetune | 0 | 3 | 5.231 | 6.580 |
| comfort_finetune | 0 | 4 | 5.071 | 6.528 |
| comfort_finetune | 1 | 3 | 4.954 | 6.437 |
| comfort_finetune | 1 | 4 | 4.941 | 6.448 |
| comfort_band | 0 | 3 | 5.238 | 6.457 |
| comfort_band | 0 | 4 | 5.173 | 6.480 |
| comfort_band | 1 | 3 | 4.956 | 6.407 |
| comfort_band | 1 | 4 | 4.919 | 6.366 |

Online errors compare each eight-step forecast against the subsequent realized closed-loop power. Persistence repeats the current power. Action changes when forecast inputs are shuffled demonstrate that trained S4 uses those inputs; this is a sensitivity diagnostic, not evidence of control benefit. The forecast load distribution also changes with the controller.

Forecasters were reused only after new 2015-profile validation achieved MAPE ≤7.5% and beat persistence; source/checks are in each forecaster JSON. No 2016 data fitted a forecaster. As in the existing implementation, lag selection and scaling use the full 2015 profile, so the 2015 validation split is not a completely isolated preprocessing holdout.

## Feasibility reference

A separate model-based one-step reference uses privileged wall state and the exact simulator. It chooses a common next temperature within 20.5–21.5 °C, accounts for load-noise distribution without observing future noise, and compares with holding 21 °C. On March it keeps 100% comfort. With `(1,4)`, peak energy falls 3.56–3.75%; with `(0.2,40)`, it falls 12.41–12.69% and energy falls about 0.43%. These are peak-energy reductions, not peak-power reductions. This establishes room for improvement in this simulator/objective, and is neither a fair RL competitor nor an optimal-control bound. See `model_reference.csv`.

## Final frozen evaluations

All candidates and configurations were hashed in `frozen_final_evaluation.json` before December evaluation. No further tuning used this period. December 1–24 2016 includes startup and is a final generalization check; April–November results remain exploratory because they had already been viewed.

The retained thermal S1 policy achieved mean-action comfort **71.06%/85.81%** in December, versus **21.10%/3.88%** for the saved Gaussian models. Its RMSE was **0.645/0.491 °C**, versus **1.843/1.723 °C**. This is substantial improvement, but it fails the March engineering gates in winter; it is not an all-season solution. Sampled comfort was **60.28%/74.60%**. No extra training was launched to fit this final check.

![Temperature generalization](figures/temperature_generalization.png)

| study | seed | scenario | action_mode | comfort_pct | temp_rmse_c | mean_house_temporal_std_c | energy_kwh_change_pct | peak_energy_kwh_change_pct |
|---|---|---|---|---|---|---|---|---|
| comfort_history | 0 | 1 | mean | 71.061 | 0.645 | 0.458 | 0.000 | 0.000 |
| comfort_history | 0 | 1 | sampled | 60.276 | 0.699 | 0.531 | 0.000 | 0.000 |
| comfort_history | 0 | 2 | mean | 82.617 | 0.526 | 0.437 | 0.538 | 2.020 |
| comfort_history | 0 | 2 | sampled | 70.508 | 0.592 | 0.514 | 0.537 | 1.595 |
| comfort_history | 1 | 1 | mean | 85.807 | 0.491 | 0.398 | 0.000 | 0.000 |
| comfort_history | 1 | 1 | sampled | 74.599 | 0.553 | 0.473 | 0.000 | 0.000 |
| comfort_history | 1 | 2 | mean | 74.208 | 0.573 | 0.425 | -0.273 | -0.459 |
| comfort_history | 1 | 2 | sampled | 65.375 | 0.627 | 0.496 | -0.272 | -0.322 |
| comfort_finetune | 0 | 1 | mean | 72.711 | 0.499 | 0.404 | 0.000 | 0.000 |
| comfort_finetune | 0 | 1 | sampled | 74.957 | 0.506 | 0.413 | 0.000 | 0.000 |
| comfort_finetune | 0 | 2 | mean | 79.644 | 0.470 | 0.405 | -0.069 | 0.022 |
| comfort_finetune | 0 | 2 | sampled | 80.794 | 0.478 | 0.414 | -0.069 | -0.025 |
| comfort_finetune | 0 | 3 | mean | 82.335 | 0.485 | 0.407 | 0.422 | 1.133 |
| comfort_finetune | 0 | 3 | sampled | 78.602 | 0.492 | 0.416 | 0.422 | 1.275 |
| comfort_finetune | 0 | 4 | mean | 69.954 | 0.509 | 0.402 | -0.235 | -0.419 |
| comfort_finetune | 0 | 4 | sampled | 71.387 | 0.516 | 0.411 | -0.235 | -0.513 |
| comfort_finetune | 1 | 1 | mean | 71.908 | 0.614 | 0.424 | 0.000 | 0.000 |
| comfort_finetune | 1 | 1 | sampled | 68.783 | 0.620 | 0.433 | 0.000 | 0.000 |
| comfort_finetune | 1 | 2 | mean | 85.221 | 0.496 | 0.409 | 0.462 | 1.029 |
| comfort_finetune | 1 | 2 | sampled | 83.247 | 0.502 | 0.419 | 0.463 | 0.984 |
| comfort_finetune | 1 | 3 | mean | 84.516 | 0.506 | 0.404 | 0.580 | 1.200 |
| comfort_finetune | 1 | 3 | sampled | 82.487 | 0.513 | 0.413 | 0.581 | 1.064 |
| comfort_finetune | 1 | 4 | mean | 82.834 | 0.514 | 0.407 | 0.452 | 0.850 |
| comfort_finetune | 1 | 4 | sampled | 81.554 | 0.521 | 0.417 | 0.452 | 0.850 |
| comfort_band | 0 | 1 | mean | 84.603 | 0.528 | 0.403 | 0.000 | 0.000 |
| comfort_band | 0 | 1 | sampled | 75.629 | 0.534 | 0.411 | 0.000 | 0.000 |
| comfort_band | 0 | 2 | mean | 90.213 | 0.500 | 0.399 | -0.213 | -0.857 |
| comfort_band | 0 | 2 | sampled | 84.375 | 0.507 | 0.407 | -0.213 | -0.859 |
| comfort_band | 0 | 3 | mean | 73.264 | 0.516 | 0.409 | 0.317 | 0.763 |
| comfort_band | 0 | 3 | sampled | 70.714 | 0.522 | 0.417 | 0.317 | 0.811 |
| comfort_band | 0 | 4 | mean | 48.524 | 0.598 | 0.414 | 0.070 | 0.224 |
| comfort_band | 0 | 4 | sampled | 51.780 | 0.604 | 0.422 | 0.070 | 0.225 |
| comfort_band | 1 | 1 | mean | 82.292 | 0.525 | 0.421 | 0.000 | 0.000 |
| comfort_band | 1 | 1 | sampled | 80.132 | 0.531 | 0.430 | 0.000 | 0.000 |
| comfort_band | 1 | 2 | mean | 72.320 | 0.612 | 0.414 | -0.171 | -0.460 |
| comfort_band | 1 | 2 | sampled | 70.540 | 0.617 | 0.423 | -0.170 | -0.823 |
| comfort_band | 1 | 3 | mean | 62.717 | 0.588 | 0.396 | -0.196 | -0.818 |
| comfort_band | 1 | 3 | sampled | 63.455 | 0.593 | 0.405 | -0.195 | -1.271 |
| comfort_band | 1 | 4 | mean | 80.914 | 0.497 | 0.394 | -0.425 | -1.328 |
| comfort_band | 1 | 4 | sampled | 80.707 | 0.504 | 0.404 | -0.425 | -1.598 |
| comfort_residual | 0 | 1 | mean | 60.417 | 0.656 | 0.438 | 0.000 | 0.000 |
| comfort_residual | 0 | 1 | sampled | 59.071 | 0.661 | 0.446 | 0.000 | 0.000 |
| comfort_residual | 1 | 1 | mean | 77.463 | 0.515 | 0.423 | 0.000 | 0.000 |
| comfort_residual | 1 | 1 | sampled | 77.333 | 0.522 | 0.432 | 0.000 | 0.000 |

![December thermal-policy week](figures/holdout_thermal_week.png)

### Winter diagnosis without retraining

December is much colder: 20.83% of intervals are below −10 °C, versus 1.15% in the April–December 2015 training period and 2.15% in March. Its minimum is −24.9 °C, below the training minimum −21.8 °C. This establishes a colder regime and some extrapolation, not a complete causal explanation.

A separate wall-state oracle achieved 96.27% December comfort, with 344 full-heating cold house-intervals and minimum 19.03 °C. Capacity matters, but is not sufficient to explain the learned-policy gap. At the learned policy's visited states, 2,294 of seed 0's 2,667 violations and 947 of seed 1's 1,308 violations had a feasible one-step action into the comfort band, using exact physics and current weather. The remaining 373/361 violations were one-step infeasible at those visited states. This privileged counterfactual does not prove that earlier preheating could not avoid them. The learned policy has substantial control error beyond immediate heating limits.

Weather coverage, replay classification and the oracle trajectory are saved in `weather_coverage.csv`, `winter_policy_diagnostics.csv`, `oracle_holdout_metrics.csv` and `oracle_holdout.npz`. These checks explain the final evaluation; they did not change the policy or select a new method.

## Decisions and coverage

Stop broader power-training expansion; retain the validated +2M thermal S1 policies and the corrected forecast path.

Both completed full-network power/forecast pilots failed the paired comfort/utility checks. The bounded learned correction worsened both S1 seeds versus its unchanged thermal starting policy, including after startup, so its early S2 training was stopped. More houses/seeds would multiply unvalidated control training rather than resolve it.

| study | status | policies |
|---|---|---|
| comfort_band | complete | 8 |
| comfort_finetune | complete | 8 |
| comfort_history | complete | 4 |
| comfort_history | partial/deferred | 4 |
| comfort_residual | complete | 2 |
| comfort_residual | not trained | 4 |
| comfort_residual | partial/deferred | 2 |

The revised-method diagnostic uses **four houses, seeds 0 and 1**. The requested 1/2/6-house and additional-seed expansion was not silently completed. Earlier initial-MSE runs at other sizes are preserved under `comfort_mse_all_houses` but are not validation of the repaired method. Partial/deferred curves are not completed scenario results. `final_run_inventory.csv` records exact completed artifacts and logged steps.

## Reuse, reproducibility and limits

The two earlier Gaussian S1 controls were unnecessarily rerun; their actor/critic arrays match the existing four-house archives bit-for-bit. Later diagnostics replayed those saved policies rather than retraining them. Existing files/configurations were preserved. A runtime reload interrupted unfinished weaker-feedback S3/S4 near 885k steps; those partial files were archived and that failed recipe retired. New training has atomic exact-resume checkpoints. Detailed source changes and the final test result are recorded in `docs/reward_diagnosis.md`. Reports, figures and summary measurements are versioned; full checkpoints and trajectories remain local.

Validation was used repeatedly and may favor selected methods. Two seeds support diagnosis, not a robust scenario ranking. Mean actions and sampled actions are reported separately; the historical CLI default remains sampled. Full-period comfort counts all houses/intervals and includes cold-wall startup. Per-house temporal std excludes persistent between-house differences. Peak energy includes the whole load during threshold-exceeding intervals; excess peak energy counts only power above threshold. Maximum/P95 power, outside-band degree-hours, extrema, total energy and peak duration are in the metric CSVs. Physics retains the original model's documented resistance quirk, so these are simulator results.

Rebuild this document and figures with `.venv/Scripts/python.exe scripts/reward_diagnosis/final_report.py`. It reads saved artifacts and never trains a model. `final_metrics_by_seed.csv`, `final_metrics_by_house.csv`, `final_paired_objectives.csv`, `final_forecast_diagnostics.csv`, per-run configs, learning curves and saved trajectories provide the underlying measurements.
