# Seed comparison

Seeds: [0, 1, 2]. Training: 1,000,000 requested steps per agent (rounded up to a 4096-step TRPO batch). Test: April–November 2016.

Temperature reward per house: `1 - 1*(T-21)^2 - 4*max(abs(T-21)-0.5, 0)^2`. The existing power penalty is unchanged. S1: comfort only; S2: power penalty; S3: forecast peak margin and peak time (index 0-7 of the 2-hour forecast, divided by 7); S4: all eight normalized forecast powers. All scenarios observe individual indoor temperatures. Forecasts use only available weather and past power.

Each seed has its own S1 baseline and peak threshold. Forecaster metadata records whether it was fitted or reused after validation. Evaluation uses the same policy/noise seed across scenarios. Changes below are paired within seed. Values are mean ± sample standard deviation across seeds. The seed count is small; treat rankings as preliminary.

Peak energy counts all consumption during intervals above the threshold; excess peak energy counts only the amount above it. Comfort is the fraction of house-intervals within 20.5–21.5 °C. No warm-up is removed.

| Houses | Scenario | Comfort (%) | Temp RMSE (°C) | Temp std (°C) | Energy change (%) | Peak energy change (%) |
|---|---|---|---|---|---|---|
| 1 | 1 | 51.88 ± 4.14 | 0.77 ± 0.11 | 0.70 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 1 | 2 | 55.56 ± 4.73 | 0.85 ± 0.16 | 0.79 ± 0.13 | 0.82 ± 2.29 | 26.96 ± 41.41 |
| 1 | 3 | 47.68 ± 14.57 | 0.97 ± 0.59 | 0.96 ± 0.58 | -1.09 ± 2.09 | -12.30 ± 37.44 |
| 1 | 4 | 38.76 ± 12.91 | 1.19 ± 0.51 | 1.05 ± 0.58 | -1.41 ± 2.21 | -22.61 ± 30.00 |
| 2 | 1 | 40.98 ± 2.72 | 0.95 ± 0.09 | 0.89 ± 0.09 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 2 | 2 | 39.38 ± 1.46 | 0.97 ± 0.06 | 0.91 ± 0.07 | -0.12 ± 0.13 | -2.58 ± 6.55 |
| 2 | 3 | 55.23 ± 6.42 | 0.74 ± 0.17 | 0.70 ± 0.13 | 1.24 ± 0.82 | 36.32 ± 23.81 |
| 2 | 4 | 48.65 ± 7.36 | 0.83 ± 0.15 | 0.74 ± 0.11 | 1.02 ± 1.66 | 29.32 ± 40.87 |
| 4 | 1 | 49.73 ± 6.12 | 0.84 ± 0.14 | 0.82 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 4 | 2 | 50.09 ± 5.59 | 0.82 ± 0.13 | 0.80 ± 0.11 | -0.09 ± 0.38 | -1.15 ± 6.32 |
| 4 | 3 | 44.63 ± 5.12 | 0.90 ± 0.13 | 0.88 ± 0.12 | 1.12 ± 0.19 | 16.18 ± 6.18 |
| 4 | 4 | 42.81 ± 7.41 | 0.94 ± 0.17 | 0.88 ± 0.13 | -0.51 ± 0.21 | -26.23 ± 0.31 |
| 6 | 1 | 43.35 ± 5.69 | 0.91 ± 0.14 | 0.90 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 6 | 2 | 43.82 ± 6.13 | 0.91 ± 0.16 | 0.90 ± 0.15 | 0.00 ± 0.11 | -0.25 ± 2.20 |
| 6 | 3 | 30.70 ± 5.82 | 1.27 ± 0.24 | 1.24 ± 0.24 | -0.90 ± 1.62 | -30.03 ± 18.62 |
| 6 | 4 | 39.38 ± 2.89 | 0.98 ± 0.06 | 0.94 ± 0.06 | -0.70 ± 1.18 | -23.21 ± 28.64 |

Run configuration (reward shape and return normalisation included):

```json
{
  "seeds": [
    0,
    1,
    2
  ],
  "houses": [
    1,
    2,
    4,
    6
  ],
  "timesteps": 1000000,
  "scenarios": [
    1,
    2,
    3,
    4
  ],
  "test_steps": 23424,
  "reward": "quadratic",
  "center_returns": true,
  "normalize_returns": true
}
```


![Comparison](comparison.png)

![Learning curves](learning_curves.png)

The learning-curve plot clips its lower axis at −15 to show late training; raw CSVs contain all rewards.

![First test week](first_week.png)

See `metrics_by_seed.csv` for individual runs and `forecast_diagnostics.csv` for forecast errors on held-out 2015 baseline data and sampled 2016 trajectories. Forecast errors on S3/S4 reflect the policy's changed load distribution.
