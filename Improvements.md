# Improvements made to the paper's reconstructed code

## Scenario 4: The whole forecast

Scenario 4 loads the forecaster and observes all eight predicted powers, divided by maximum cluster power. It uses the scenario-1 profile to fit the forecaster, just like scenario 3 does. Indoor temperatures remain separate for each house in every scenario.

## Revised reward experiments

This isn't a new scenario because every scenario could use that. This new reward function uses the mean temperature reward `1 - 0.2*(T-21)^2 - 4*max(abs(T-21)-0.5, 0)^2` across houses. The small squared error inside 20.5–21.5 °C keeps a preference for 21 °C; outside that band, the extra squared penalty can make the reward negative. The power penalty is unchanged. We found that the reward shape for former scenarios was not ideal.

## What failed, and why

The first reward was too gentle near the comfort boundary: at 21.6 °C it gave 0.888, against 0.825 for the Gaussian. Raising the inside squared-error weight from 0.2 to 1 makes that boundary steeper. The extra outside penalty remains quadratic.

Large negative rewards exposed poor critic fitting. The initial four-house seed-0 critic was nearly constant and its last hidden layer was fully saturated. Scaling improved batch fitting but did not restore control. Centered temperature inputs alone also failed. Adding only previous actions helped but was insufficient. Fine-tuning the Gaussian policy with the old observations failed the same gate.

Unrestricted learned corrections introduced a cold bias; bounded corrections inherited good comfort but failed to improve power-control reward consistently in S2.

## Scenario 5

The instantaneous state also omitted thermal memory. We therefore constructed a 5th scenario where the observation space has some thermal memory.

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

## Final winter check (TODO, here for example)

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
