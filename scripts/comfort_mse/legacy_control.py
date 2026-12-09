"""Matched scenario-1 control using the old reward, without changing the main runs."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import json
from pathlib import Path
import pandas as pd
from peakrl import experiment
from peakrl.cli import _parallel
from peakrl.report import collect

if __name__ == "__main__":
    root = (Path(__file__).resolve().parents[2] / "runs/comfort_mse")
    runs = [(root / "legacy_control" / f"seed{s}", s) for s in (0, 1)]
    for run, seed in runs:
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(json.dumps({"reward_mode": "legacy", "forecast_peak_time": False}, indent=2))
    _parallel(2, experiment.train, [(run, 4, 1, 1_000_000, seed) for run, seed in runs])
    _parallel(2, experiment.evaluate, [(run, 4, seed) for run, seed in runs])
    df = pd.concat([collect(run).assign(seed=seed) for run, seed in runs], ignore_index=True)
    df.to_csv(root / "results" / "legacy_baseline_metrics.csv", index=False)
    print(df[["seed", "comfort_pct", "temp_rmse_c", "mean_temp", "std_temp", "energy_kwh"]].to_string(index=False))
