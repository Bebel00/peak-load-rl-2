# Reward and training diagnosis

The first MSE sweep was stopped rather than extended to more houses and seeds. Its saved
agents and partial curves remain under `runs/comfort_mse*`. The diagnostic record, raw
measurements and plots are in `runs/reward_diagnosis/diagnosis.md`.

The initial penalty was too gentle near the comfort boundary: at 21.6 °C it gave 0.888,
against 0.825 for the Gaussian. The revised candidate uses
`1 - (T-21)^2 - 4*max(abs(T-21)-0.5, 0)^2` per house. The power term is unchanged.

Large negative rewards also exposed poor critic fitting. The initial four-house seed-0
critic was nearly constant, with its last hidden layer fully saturated. Scaling rewards
improved fitting but did not restore control. Centered temperature inputs alone failed;
previous signed actions helped, but did not pass validation at the original training budget.
Sampling was another source of variation, although using mean actions did not fix the failure.

The colder training year has limited capacity constraints: a greedy wall-state oracle fell
below 20.5 °C in 65 quarter-hours, reaching 19.46 °C at full heating. The integral controller
still achieved 99.72% comfort over that year. These rare limits do not explain the much
larger learned-policy failures, and no HVAC capacity or thermal physics was changed.

A simple integral thermostat maintained 99.8% comfort in March using room temperature
and its previous action, without wall-state access. A separate wall-state oracle reached
100%; it was only a feasibility check. An unrestricted learned residual around the
thermostat introduced a cold bias. A bounded residual passed the initial comfort gate.

That candidate is a change to the learning method, not just the reward. All scenarios use
the same feedback controller and core observations; S3 adds forecast margin and timing,
and S4 adds eight forecast powers. Optional settings live in each run's `config.json`:

```json
{
  "reward_mode": "quadratic",
  "forecast_peak_time": true,
  "temperature_mse_weight": 1.0,
  "outside_mse_weight": 4.0,
  "training_reward_scale": 0.001,
  "room_temperature_center": 21.0,
  "room_temperature_scale": 5.0,
  "observe_actions": true,
  "residual_controller_gain": 0.02,
  "initial_action_std": 0.005,
  "residual_action_limit": 0.004
}
```

The initial mean action is `u_previous + 0.02*(21-T)`. The network learns a correction
bounded to ±0.004 of HVAC capacity. Exploration is still Gaussian; this is not a hard
temperature constraint. Raw rewards stay in the logs; the scale applies to both terms
inside TRPO. Historical checkpoints retain their original inputs and reward.

March 2016 selects candidates. Each seed must have mean-action comfort ≥80%, RMSE ≤0.5 °C,
temperature bias ≤0.2 °C, and sampled comfort ≥60%. Four-house S2–S4 are checked before
expansion. At least one must also improve on the untrained thermostat's validation reward
on both seeds with ≥95% comfort. Good comfort inherited from the thermostat is insufficient
evidence that learning works. December 1–24 remains a final check, without tuning to it.
April–November was already inspected and is exploratory. No startup interval is excluded.

A separate warm-start test fine-tunes saved Gaussian policies, preserving their original
architecture and observations. `initial_agent` selects the checkpoint and
`initial_value_scale` converts its critic output to the learner's reward units. New forecast
inputs can be appended with zero initial weights. This adds training to an existing policy,
so total training budgets differ from the from-scratch comparisons.
That warm-start candidate failed the same validation gate and was not expanded. A further
numerical test uses `training_reward_offset: 1` and `training_reward_scale: 1`: subtracting
a constant leaves the optimal continuing discounted objective unchanged. Raw rewards stay
unchanged in the environment and logs.

The two earlier Gaussian S1 controls were redundant retraining: both match the existing
four-house `scenario3_improved` checkpoints bit-for-bit. Subsequent diagnostics reuse them.
Saved forecasters are reused only after validation on the new 2015 profiles and comparison
with persistence. Their JSON files record provenance. Commits remain local as requested.

An execution-runtime reload interrupted four unfinished feedback-policy forecasting runs
near 885k steps and the new history prototype at 209k steps. Their partial curves are kept
in `runs/reward_diagnosis/interrupted_20261209_0118/`. The weaker feedback recipe was retired
after its failed S2 benefit check; interrupted S3/S4 curves are not completed results.

New training saves an atomic checkpoint after every TRPO batch: policy, critic, Adam state,
random generators, simulator state and current observation. Resuming rejects different
settings and removes log rows beyond the last saved batch. Tests verify bit-for-bit agreement
with uninterrupted training and correct CSV recovery. The restarted prototype also reproduced
all 51 previously logged batches exactly for both seeds.

The temperature-history/time-of-day prototype remains in the diagnostic directory until
validated. It preserves the saved Gaussian actor under the new input encoding, appends zero
initial feature weights, and starts a fresh critic. No hidden wall temperatures are given
to that policy. The physical simulator is unchanged.
