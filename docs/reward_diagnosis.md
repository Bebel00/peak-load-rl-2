# Reward and training diagnosis

The initial MSE sweep was stopped instead of extended to more houses and seeds. Complete
agents and partial curves were preserved. Detailed measurements, plots and local runners
are in `runs/reward_diagnosis/`; the main report is `diagnosis.md` there.

## Current method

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
fresh. Every scenario starts from the same prepared initialization and receives the same
additional budget, rather than giving power scenarios extra policy training.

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
that S2 benefit check. The selected neural-history method therefore uses no fixed
thermostat prior. Its improvement combines state, initialization, numerical conditioning
and extra training; it cannot be credited to the reward alone.

A greedy wall-state oracle saturated during 65 cold training intervals (0.25% of 2015),
reaching 19.46 °C at full heating. The integral controller still achieved 99.72% comfort
over that year. These rare capacity limits do not explain the broad learned-policy
failures. HVAC capacity and thermal physics were kept unchanged.

## Expansion and validation

March 2016 selects the method. Each seed needs mean-action comfort ≥80%, RMSE ≤0.5 °C,
absolute temperature bias ≤0.2 °C, and sampled comfort ≥60%. Four-house S2–S4 are tested
before more houses or seeds. Power control must improve the learned S1 baseline under
the same power-penalized objective on both seeds, retain comfort, and produce a useful
energy/peak reduction. A separate check excludes the first day to rule out gains confined
to startup; full-period metrics still include startup.

April–November was already inspected and is exploratory. December 1–24 is reserved for
a final check, without tuning to it. Repeated March selection can be optimistic, and two
seeds do not establish a reliable scenario ranking.

## Existing artifacts and recovery

The two earlier Gaussian S1 controls were redundant retraining: both match the existing
four-house `scenario3_improved` checkpoints bit-for-bit. Later work reuses saved policies.
Forecasters are reused only after validation on the new 2015 profiles, with MAPE ≤7.5%
and improvement over persistence. Their JSON records source and checks. No 2016 data fits
a forecaster. Old S4 checkpoints lacked forecasts and are not corrected-S4 controls.

A runtime reload interrupted unfinished weaker-feedback S3/S4 runs near 885k steps and
the history prototype at 209k. Partial files are preserved in
`interrupted_20261209_0118/`. Interrupted curves are not completed scenario results.
The weaker recipe was retired after its failed S2 benefit check.

Training now saves an atomic checkpoint every TRPO batch: policy, critic, Adam state,
random generators, simulator state and observation. Resuming checks settings and removes
log rows beyond the last saved batch. Tests verify exact agreement with uninterrupted
training and correct CSV recovery. The restarted prototype reproduced all 51 prior batches
exactly for both seeds. All 47 tests pass. Commits remain local as requested.
