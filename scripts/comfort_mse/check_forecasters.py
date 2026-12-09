"""Validate saved forecasters on the new baseline profiles before fitting replacements."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import json
import argparse
from pathlib import Path
import shutil
import time
import numpy as np
import pandas as pd
from peakrl.env import load_weather
from peakrl.experiment import load_profile
from peakrl.forecaster import Forecaster, HORIZON, make_dataset, mape

if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=repo / "runs/comfort_mse_all_houses")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--houses", type=int, nargs="+", default=[1, 2, 6])
    args = parser.parse_args()
    root = args.run
    while not (root / "baselines_ready.txt").exists():
        if "Traceback (most recent call last)" in (root / "baselines.log").read_text(errors="replace"):
            raise RuntimeError("Baseline training failed")
        time.sleep(10)
    rows = []
    for seed in args.seeds:
        run = root / f"seed{seed}"
        for n in args.houses:
            candidates = [repo / family / f"seed{seed}" / "forecasters" / f"{n}h.npz"
                          for family in ("previous_run_results/scenario3_improved", "pretrained")]
            source = next((p for p in candidates if p.exists()), None)
            if source is None:
                rows.append({"seed": seed, "houses": n, "reused": False, "reason": "no saved forecaster"})
                continue
            f = Forecaster.load(source)
            power = load_profile(run, n)
            x, y = make_dataset(f, load_weather("train")["features"], power)
            n_test = int(.2 * len(x)); n_val = int(.17 * (len(x) - n_test))
            val = slice(len(x) - n_test - n_val, len(x) - n_test)
            test = slice(len(x) - n_test, None)
            error = mape(f, x[val], y[val])
            now = np.arange(f.lags.max(), len(power) - HORIZON)
            persistence = 100 * np.mean(np.abs(power[now[val], None] / f.scale - y[val]) / y[val])
            reuse = error <= 7.5 and error < persistence
            row = {"seed": seed, "houses": n, "source": str(source), "val_mape": error,
                   "persistence_val_mape": float(persistence), "reused": bool(reuse)}
            if reuse:
                target = run / "forecasters" / f"{n}h.npz"
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
                stats = {"epochs": None, "lags": f.lags.tolist(), "val_mape": error,
                         "test_mape": mape(f, x[test], y[test]), "reused_from": str(source),
                         "selection": "2015 validation MAPE <= 7.5% and better than persistence"}
                target.with_suffix(".json").write_text(json.dumps(stats, indent=2))
                row["test_mape"] = stats["test_mape"]
            rows.append(row)
            print(row, flush=True)
    pd.DataFrame(rows).to_csv(root / "forecaster_reuse_checks.csv", index=False)
    (root / "forecasters_checked.txt").write_text("complete\n")
