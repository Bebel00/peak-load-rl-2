"""Compare the seed directories produced by run_seeds.py."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from peakrl.env import load_weather
from peakrl.forecaster import Forecaster, forward, make_dataset


def summarize(root):
    root = Path(root)
    results = root / "results"
    results.mkdir(exist_ok=True)
    runs = sorted(root.glob("seed*"))
    df = pd.concat([pd.read_csv(run / "results" / "metrics.csv").assign(seed=int(run.name[4:]))
                    for run in runs], ignore_index=True)
    base = df[df.scenario == 1].set_index(["seed", "houses"])
    for name in ("energy_kwh", "peak_energy_kwh", "peak_minutes", "excess_peak_energy_kwh"):
        values = np.array([base.loc[(r.seed, r.houses), name] for r in df.itertuples()])
        df[f"{name}_change_pct"] = 100 * (df[name] / np.where(values != 0, values, np.nan) - 1)
    df.to_csv(results / "metrics_by_seed.csv", index=False)
    columns = ["mean_temp", "std_temp", "comfort_pct", "temp_rmse_c", "outside_degree_hours_per_house", "energy_kwh",
               "peak_energy_kwh", "peak_minutes", "max_power_kw", "excess_peak_energy_kwh",
               "energy_kwh_change_pct", "peak_energy_kwh_change_pct"]
    summary = df.groupby(["houses", "scenario"])[columns].agg(["mean", "std"])
    summary.to_csv(results / "metrics_summary.csv")
    houses = sorted(df.houses.unique())
    colors = ["#4267a0", "#dd8452", "#55a868", "#9370b0"]

    fig, axes = plt.subplots(len(houses), 3, figsize=(13, 3 * len(houses)), squeeze=False, layout="constrained")
    for row, n in enumerate(houses):
        for ax, column, label in zip(axes[row], ["comfort_pct", "peak_energy_kwh_change_pct", "energy_kwh_change_pct"],
                                      ["Time in comfort band (%)", "Peak energy change (%)", "Total energy change (%)"]):
            for s, color in zip((1, 2, 3, 4), colors):
                values = df.loc[(df.houses == n) & (df.scenario == s), column]
                ax.bar(s, values.mean(), color=color, alpha=0.65)
                ax.scatter(np.linspace(s - .09, s + .09, len(values)), values, color="black", s=20, zorder=3)
            ax.set(title=f"{n} house(s): {label}", xticks=[1, 2, 3, 4], xlabel="Scenario")
            ax.grid(axis="y", alpha=.2)
    fig.savefig(results / "comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(len(houses), 1, figsize=(10, 3 * len(houses)), squeeze=False, layout="constrained")
    for ax, n in zip(axes[:, 0], houses):
        for seed_index, run in enumerate(runs):
            for s, color in zip((1, 2, 3, 4), colors):
                curve = pd.read_csv(run / "agents" / f"{n}h_s{s}.csv")
                ax.plot(curve.timesteps, curve.mean_reward.rolling(10, min_periods=1).mean(),
                        color=color, ls=("-", "--", "-.", ":")[seed_index % 4], label=f"S{s}, {run.name}")
        ax.set(title=f"{n} house(s)", xlabel="Training steps", ylabel="Batch reward (10-batch mean)")
        ax.set_ylim(bottom=-15, top=1.05)
        ax.grid(alpha=.2)
    axes[0, 0].legend(ncols=4, fontsize=8)
    fig.savefig(results / "learning_curves.png", dpi=150)
    plt.close(fig)

    n = 4 if 4 in houses else houses[-1]
    fig, axes = plt.subplots(4, 2, figsize=(13, 10), layout="constrained", sharex=True)
    for row, s in enumerate((1, 2, 3, 4)):
        trajectory = np.load(runs[0] / "results" / f"trajectory_{n}h_s{s}.npz")
        # First week, so the transients are visible too.
        count = min(7 * 96, len(trajectory["total_power"]))
        time = np.arange(count) / 96
        axes[row, 0].axhspan(20.5, 21.5, color="grey", alpha=.2)
        axes[row, 0].plot(time, trajectory["temperatures"][:count], lw=.8)
        axes[row, 0].set(title=f"S{s}: indoor temperatures", ylabel="°C")
        threshold = df.loc[(df.houses == n) & (df.scenario == s), "peak_threshold_w"].iloc[0]
        axes[row, 1].plot(time, trajectory["total_power"][:count] / 1000, lw=.8)
        axes[row, 1].axhline(threshold / 1000, color="red", ls="--", lw=1)
        axes[row, 1].set(title=f"S{s}: power and peak threshold", ylabel="kW")
    for ax in axes[-1]:
        ax.set_xlabel("Days from 2016-04-01")
    fig.savefig(results / "first_week.png", dpi=150)
    plt.close(fig)

    diagnostics = []
    for run in runs:
        for n in houses:
            forecaster = Forecaster.load(run / "forecasters" / f"{n}h.npz")
            fit = json.loads((run / "forecasters" / f"{n}h.json").read_text())
            for s in (1, 3, 4):
                power = np.load(run / "results" / f"trajectory_{n}h_s{s}.npz")["total_power"]
                x, y = make_dataset(forecaster, load_weather("test")["features"][:len(power)], power)
                # Every fourth hour, all eight horizons; no 2016 observations are used for fitting.
                prediction = forward(np, forecaster.weights, x[::16]) * forecaster.scale
                target = y[::16] * forecaster.scale
                diagnostics.append({"seed": int(run.name[4:]), "houses": n, "scenario": s,
                                    "baseline_2015_test_mape_pct": fit["test_mape"],
                                    "test_2016_mape_pct": 100 * np.mean(np.abs(prediction - target) / np.maximum(np.abs(target), 1)),
                                    "test_2016_rmse_kw": np.sqrt(np.mean((prediction - target)**2)) / 1000})
    pd.DataFrame(diagnostics).to_csv(results / "forecast_diagnostics.csv", index=False)

    from peakrl.env import INSIDE_MSE_REWARD_SCALE, OUTSIDE_MSE_REWARD_SCALE

    settings = json.loads((root / "experiment.json").read_text())
    if settings.get("reward", "legacy") == "quadratic":
        reward = f"1 - {INSIDE_MSE_REWARD_SCALE:g}*(T-21)^2 - {OUTSIDE_MSE_REWARD_SCALE:g}*max(abs(T-21)-0.5, 0)^2"
    else:
        reward = "exp(-0.5*(T-21)^2) - 0.1*max(abs(T-21)-0.5, 0)"
    text = ["# Seed comparison", "",
            f"Seeds: {settings['seeds']}. Training: {settings['timesteps']:,} requested steps per agent "
            "(rounded up to a 4096-step TRPO batch). Test: April–November 2016.", "",
            f"Temperature reward per house: `{reward}`. "
            "The existing power penalty is unchanged. S1: comfort only; S2: power penalty; "
            "S3: forecast peak margin and peak time (index 0-7 of the 2-hour forecast, divided by 7); S4: all eight normalized forecast powers. "
            "All scenarios observe individual indoor temperatures. Forecasts use only available weather and past power.", "",
            "Each seed has its own S1 baseline and peak threshold. Forecaster metadata records whether it was fitted or reused after validation. "
            "Evaluation uses the same policy/noise seed across scenarios. Changes below are paired within seed. "
            "Values are mean ± sample standard deviation across seeds. The seed count is small; treat rankings as preliminary.", "",
            "Peak energy counts all consumption during intervals above the threshold; excess peak energy counts only the amount above it. "
            "Comfort is the fraction of house-intervals within 20.5–21.5 °C. No warm-up is removed.", "",
            "| Houses | Scenario | Comfort (%) | Temp RMSE (°C) | Temp std (°C) | Energy change (%) | Peak energy change (%) |",
            "|---|---|---|---|---|---|---|"]
    for (n, s), row in summary.iterrows():
        cells = [f"{row[c, 'mean']:.2f} ± {row[c, 'std']:.2f}" for c in
                 ("comfort_pct", "temp_rmse_c", "std_temp", "energy_kwh_change_pct", "peak_energy_kwh_change_pct")]
        text.append(f"| {n} | {s} | " + " | ".join(cells) + " |")
    text += ["", "Run configuration (reward shape and return normalisation included):", "",
             "```json", json.dumps(settings, indent=2), "```", ""]
    text += ["", "![Comparison](comparison.png)", "", "![Learning curves](learning_curves.png)", "",
             "The learning-curve plot clips its lower axis at −15 to show late training; raw CSVs contain all rewards.", "",
             "![First test week](first_week.png)", "",
             "See `metrics_by_seed.csv` for individual runs and `forecast_diagnostics.csv` for forecast errors on "
             "held-out 2015 baseline data and sampled 2016 trajectories. Forecast errors on S3/S4 reflect the policy's changed load distribution."]
    (results / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"Report: {results / 'report.md'}", flush=True)


if __name__ == "__main__":
    import sys
    summarize(sys.argv[1])
