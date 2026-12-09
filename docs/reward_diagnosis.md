# Reward and training diagnosis

[Documentation index](README.md) · [Full report with figures](reports/reward_diagnosis.md)

The initial MSE sweep was stopped instead of extended to more houses and seeds. Complete
agents and partial curves were preserved. Measurements and plots are in
[runs/reward_diagnosis/](../runs/reward_diagnosis/); the diagnostic runners are in
[scripts/reward_diagnosis/](../scripts/reward_diagnosis/).

## Retained temperature policy

The plain-neural history prototype passed the March gate after two million additional
training steps from saved Gaussian S1 policies. It observes current indoor temperatures,
outdoor temperature and powers, previous signed actions, previous indoor temperatures, and
a daily sine/cosine clock. No wall temperatures or fixed feedback controller are used.

Four houses, March 2016, with startup included:

| Seed | Mean-action comfort (%) | Mean-action RMSE (°C) | Sampled comfort (%) | Sampled RMSE (°C) |
|---|---|---|---|---|
| 0 | 95.27 | 0.290 | 78.59 | 0.407 |
| 1 | 99.92 | 0.213 | 87.58 | 0.342 |

The reward is `1 - (T-21)^2 - 4*max(abs(T-21)-0.5, 0)^2` per house.
The power term is unchanged. Learning uses `(raw_reward - 1)*0.01`; reported rewards
retain their physical units. Subtracting a constant preserves the optimal continuing
discounted objective, although it can change finite-budget learning.

The actor starts from an existing Gaussian checkpoint. An affine conversion preserves its
output under `(T-21)/5` encoding; new feature weights are zero initially. The critic is
fresh. The first matched-budget study started every scenario from that same initialization.
Its S3/S4 runs were deferred after S2 showed no consistent power benefit. The retained S1
policies are in `runs/comfort_history/seed{0,1}/agents/4h_s1.npz`.

These settings are versioned in each run's `config.json`:

```json
{
  "reward_mode": "quadratic",
  "forecast_peak_time": true,
  "temperature_mse_weight": 1.0,
  "outside_mse_weight": 4.0,
  "training_reward_scale": 0.01,
  "training_reward_offset": 1.0,
  "room_temperature_center": 21.0,
  "room_temperature_scale": 5.0,
  "observation_schema": "temperature_history_clock"
}
```

The prepared actor/critic file is selected by `initial_agent`, which accepts `{n}`,
`{seed}` and `{scenario}` in its path. For four houses the common state has 17 inputs;
S3 adds two forecast features and S4 adds eight. Porting the prototype into the library
reproduced all 2,976 March steps exactly for both seeds and both action modes.

## What failed, and why

The first reward was too gentle near the comfort boundary: at 21.6 °C it gave 0.888,
against 0.825 for the Gaussian. Raising the inside squared-error weight from 0.2 to 1
makes that boundary steeper. The extra outside penalty remains quadratic.

Large negative rewards exposed poor critic fitting. The initial four-house seed-0 critic
was nearly constant and its last hidden layer was fully saturated. Scaling improved batch
fitting but did not restore control. Centered temperature inputs alone also failed.
Adding only previous actions helped but was insufficient. Fine-tuning the Gaussian policy
with the old observations failed the same gate.

The instantaneous state also omitted thermal memory. In a constructed example at 21 °C
indoors and 0 °C outdoors, holding the setpoint requires 0.320 of HVAC capacity with
13 °C walls, but 0.088 with 18 °C walls. An instantaneous room/power observation can hide
that difference. This demonstrates state ambiguity, not its frequency in the data.

An integral thermostat achieved 99.8% March comfort. Unrestricted learned corrections
introduced a cold bias; bounded corrections inherited good comfort but failed to improve
power-control reward consistently in S2. Reward centering helped comfort but did not fix
that S2 benefit check. The retained neural-history method therefore uses no fixed
thermostat prior. Its improvement combines state, initialization, numerical conditioning
and extra training; it cannot be credited to the reward alone.

A greedy wall-state oracle saturated during 65 cold training intervals (0.25% of 2015),
reaching 19.46 °C at full heating. The integral controller still achieved 99.72% comfort
over that year. These rare capacity limits do not explain the broad learned-policy
failures. HVAC capacity and thermal physics were kept unchanged.

## Power-control outcome

Two further studies gave every scenario the same learned thermal starting actor, a fresh
critic, initial action std 0.005 and 1M extra steps, including an equally trained S1 control.
One retained the `(1,4)` reward coefficients; the other used `(0.2,40)` to permit more
in-band flexibility while sharply increasing the outside penalty. Both failed the paired
comfort/utility checks. Completed four-house S4 results on March were:

| Reward coefficients | Seed | Comfort (%) | Energy vs matched S1 (%) | Peak energy vs matched S1 (%) |
|---|---|---|---|---|
| 1 / 4 | 0 | 87.58 | -0.189 | -1.518 |
| 1 / 4 | 1 | 97.17 | +0.317 | +1.110 |
| 0.2 / 40 | 0 | 76.88 | +0.146 | +0.515 |
| 0.2 / 40 | 1 | 96.72 | -0.476 | -2.578 |

The unchanged pre-fine-tuning thermal policy was also checked. All four S4 comparisons
had lower common-objective reward than that initial policy. A weakened extra-trained S1
must not create a false appearance of progress. Later `(1,4)` fine-tuning critics had final
batch explained variance around 0.94–0.97, so the remaining power-learning failure is not
simply the original constant-critic symptom.

Corrected S4 online forecast MAPE was about 4.9–5.2%, versus persistence about 6.4–6.5%.
Changing its forecast inputs changed its actions. Forecast delivery and prediction accuracy
are working here; a repeatable control benefit has not been established.

A final prototype froze the learned thermal network and trained a bounded ±0.02 neural
correction. Even its S1 control weakened: comfort 81.14%/92.15%, versus 95.27%/99.92% before
fine-tuning, with worse temperature reward on both seeds including after the first day.
Its early S2 jobs were stopped; S3/S4 were not started. This rejected architecture stays
outside the main library. Its saved policies require the prototype runner, as explained in
`runs/comfort_residual/POLICY_FORMAT.txt`.

Cluster means can conceal individual-house bias: this prototype's seed-0 mean was 21.005 °C,
but one house averaged 21.573 °C. The report includes per-house metrics and a decomposition
of temperature MSE into within-house variance and squared house biases.

A separate privileged model-based reference kept 100% March comfort while reducing peak
energy about 12.5% with `(0.2,40)`, versus holding 21 °C. Total energy fell about 0.43%.
It uses exact physics and wall state, so it is a feasibility check, not a fair RL competitor
or an optimal-control bound. Peak energy is not maximum power. Its reward gain was only
about 0.0037, easily outweighed by ordinary temperature-control errors.

## Expansion and validation

March 2016 selects the method. Each seed needs mean-action comfort ≥80%, RMSE ≤0.5 °C,
absolute temperature bias ≤0.2 °C, and sampled comfort ≥60%. Four-house S2–S4 were tested
before more houses or seeds. Power control must improve the learned S1 baseline under
the same power-penalized objective on both seeds, retain comfort, and produce a useful
energy/peak reduction. A separate check excludes the first day to rule out gains confined
to startup; full-period metrics still include startup.

The decision is to stop wider power training and retain the +2M thermal S1 checkpoints.
The repaired-method study covers four houses and seeds 0/1. It was not extended to
1/2/6 houses or seeds 2/3. Existing earlier runs at those sizes remain preserved, but
they do not validate the revised method. Scenario 5 remains cancelled.

April–November was already inspected and is exploratory. December 1–24 was used for
a final frozen check, without further tuning. Repeated March selection can be optimistic,
and two seeds do not establish a reliable scenario ranking.

## Final winter check

The retained S1 policy also improved April–November comfort to 94.13%/95.19% with mean
actions and 76.39%/81.01% with sampled actions. December exposed a remaining weakness:

| Policy | Seed | December mean-action comfort (%) | RMSE (°C) | Sampled comfort (%) |
|---|---|---|---|---|
| Saved Gaussian | 0 | 21.10 | 1.843 | 19.82 |
| Saved Gaussian | 1 | 3.88 | 1.723 | 8.09 |
| Retained thermal history | 0 | 71.06 | 0.645 | 60.28 |
| Retained thermal history | 1 | 85.81 | 0.491 | 74.60 |

The improvement is substantial, but the retained method fails the engineering gates in
winter and is not an all-season solution. All candidates/configs were hashed before this
check in `runs/reward_diagnosis/frozen_final_evaluation.json`. No model was changed after
viewing December. Complete per-seed/per-house metrics and plots are in the main report.

December has 20.83% of intervals below −10 °C, compared with 1.15% in training and 2.15%
in March. Its minimum is −24.9 °C, below the training minimum −21.8 °C. A privileged
wall-state oracle reaches 96.27% December comfort; it has 344 full-heating cold
house-intervals and a minimum of 19.03 °C. Capacity limits matter, but do not explain the
whole policy gap.

Read-only counterfactual replay found that 2,294 of seed 0's 2,667 comfort violations and
947 of seed 1's 1,308 violations had a feasible one-step action into the comfort band at
the learned policy's visited states. This uses exact physics and current weather unavailable
to the agent, so it is a diagnostic rather than a deployable controller. The remaining
373/361 violations were immediately infeasible there; earlier preheating might change
those states. Further learning would need separate cold-weather validation and a fresh
final evaluation period. The failed power sweep was not resumed.

## Existing artifacts and recovery

The two earlier Gaussian S1 controls were redundant retraining: both match the existing
four-house `scenario3_improved` checkpoints bit-for-bit. Later work reuses saved policies.
Forecasters are reused only after validation on the new 2015 profiles, with MAPE ≤7.5%
and improvement over persistence. Their JSON records source and checks. No 2016 data fits
a forecaster. Old S4 checkpoints lacked forecasts and are not corrected-S4 controls.
Lag selection and scaling retain the existing use of the full 2015 profile, so that year's
validation is not isolated from all preprocessing. No 2016 data was used for fitting.

A runtime reload interrupted unfinished weaker-feedback S3/S4 runs near 885k steps and
the history prototype at 209k. Partial files are preserved in
`runs/reward_diagnosis/interrupted_20261209_0118/`. Interrupted curves are not completed scenario results.
The weaker recipe was retired after its failed S2 benefit check.

Training now saves an atomic checkpoint every TRPO batch: policy, critic, Adam state,
random generators, simulator state and observation. Resuming checks settings and removes
log rows beyond the last saved batch. Tests verify exact agreement with uninterrupted
training and correct CSV recovery. The restarted prototype reproduced all 51 prior batches
exactly for both seeds. All 47 tests pass. Reports, figures and summary measurements are
versioned; full training checkpoints and raw trajectories remain local.

## Reproducing the initial pilot

This command reproduces the failed initial 1M-step MSE recipe. It is historical,
not the retained thermal-history policy:

```bash
uv run python scripts/run_seeds.py --run runs/comfort_mse --seeds 0 1 --houses 4 --jobs 6
```

It trains scenarios 1–4, evaluates April–November 2016, and writes individual and aggregate
metrics, comfort statistics, learning curves, plots and forecast errors under the run directory.
Completed stages are reused; unfinished training resumes from per-batch checkpoints. Use a
new directory when changing seeds, houses or training budget. Runs without `config.json`
retain the legacy reward; older MSE configs retain their original settings.

Scenario 3 observes the forecast peak margin and its normalized time within two hours.
Corrected scenario 4 observes all eight predicted powers divided by maximum cluster power.
Both fit the forecaster using the scenario-1 profile. Individual indoor temperatures remain
separate in every scenario. Archived scenario-4 policies retain their old input layout and
must not be interpreted as corrected scenario-4 results.

To rebuild the full diagnosis from saved measurements without training:

```bash
uv run python scripts/reward_diagnosis/recovery_summary.py
uv run python scripts/reward_diagnosis/final_report.py
```
