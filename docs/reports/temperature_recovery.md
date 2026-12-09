## Temperature recovery

[Documentation index](../README.md) · [Diagnosis summary](../reward_diagnosis.md)

Figures and [measurement tables](measurements/) are included with this report. Full model checkpoints and raw trajectories remain in the local `runs/` directories.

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
