"""Tables I and II and figure 3 of the paper, computed from the test trajectories of a run."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiment import SCENARIOS, load_profile, peak_threshold

PAPER_TABLES = Path(__file__).resolve().parents[2] / "reference" / "paper_tables.csv"
SCENARIO_NAMES = {1: "Scenario 1 (temperature only)", 2: "Scenario 2 (power penalty)", 3: "Scenario 3 (power penalty + peak forecast)", 4:"Scenario 4 (power penalty + entire forecast)", 5:"Scenario 5 (previous + temperature history)"}
HOUSE_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OUTDOOR_COLOR, GRID_COLOR, TEXT_COLOR = "#8a8a8a", "#e6e6e6", "#666666"


def metrics(trajectory: dict, threshold: float) -> dict:
    """Quantities of tables I and II for one test run (15-minute steps, powers in W)."""
    power = trajectory["total_power"]
    peak = power >= threshold
    temperatures = trajectory["temperatures"]
    error = temperatures - 21.0
    outside = np.maximum(np.abs(error) - 0.5, 0)
    return {
        "mean_temp": trajectory["temperatures"].mean(),
        "std_temp": trajectory["temperatures"].std(),
        "mean_power_kw": power.mean() / 1000,
        "energy_kwh": power.sum() / 4 / 1000,
        "peak_minutes": 15 * peak.sum(),
        "peak_energy_kwh": power[peak].sum() / 4 / 1000,
        "comfort_pct": 100 * np.mean(np.abs(error) <= 0.5),
        "temp_rmse_c": np.sqrt(np.mean(error**2)),
        "outside_degree_hours_per_house": outside.sum() / 4 / temperatures.shape[1],
        "min_temp_c": temperatures.min(),
        "max_temp_c": temperatures.max(),
        "max_power_kw": power.max() / 1000,
        "p95_power_kw": np.percentile(power, 95) / 1000,
        "excess_peak_energy_kwh": np.maximum(power - threshold, 0).sum() / 4 / 1000,
    }


def collect(run: Path) -> pd.DataFrame:
    """One row of metrics per evaluated (cluster size, scenario), next to the paper's values."""
    rows = []
    for path in sorted((run / "results").glob("trajectory_*h_s1.npz")):
        n = int(path.stem.split("_")[1][:-1])
        threshold = peak_threshold(load_profile(run, n))
        for scenario in SCENARIOS:
            try:
                trajectory = np.load(run / "results" / f"trajectory_{n}h_s{scenario}.npz")
            except FileNotFoundError:
                print(f"Stopping at scenario {scenario} because its trajectory file was not found.")
                continue
            rows.append({"houses": n, "scenario": scenario, "peak_threshold_w": threshold, **metrics(trajectory, threshold)})
    paper = pd.read_csv(PAPER_TABLES, comment="#")
    paper["energy_kwh"] /= 10  # undo the factor 10 of the printed table
    return pd.DataFrame(rows).merge(paper, on=["houses", "scenario"], how="left", suffixes=("", "_paper")).sort_values(["houses", "scenario"])


def _with_change(df: pd.DataFrame, column: str, fmt: str) -> list[str]:
    """Format a column, adding the change relative to scenario 1 of the same cluster."""
    baseline = df.groupby("houses")[column].transform("first")
    cells = []
    for value, base, scenario in zip(df[column], baseline, df.scenario):
        if pd.isna(value):
            cells.append("n/a")
        else:
            cells.append(format(value, fmt) + ("" if scenario == 1 else f" ({100 * (value / base - 1):+.1f}%)"))
    return cells


def tables(df: pd.DataFrame) -> str:
    """Markdown version of tables I and II: this run next to the paper."""
    out = ["## Comfort", "", "| houses | scenario | within 20.5–21.5 °C (%) | RMSE (°C) | outside degree-hours / house | min (°C) | max (°C) |",
           "|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        out.append(f"| {r.houses} | {r.scenario} | {r.comfort_pct:.1f} | {r.temp_rmse_c:.3f} | {r.outside_degree_hours_per_house:.1f} | {r.min_temp_c:.2f} | {r.max_temp_c:.2f} |")
    out += ["", "## Table I: temperature in the houses over the test period (°C)", ""]
    out += ["| houses | scenario | mean | paper | std | paper |", "|---|---|---|---|---|---|"]
    for r in df.itertuples():
        out.append(f"| {r.houses} | {r.scenario} | {r.mean_temp:.2f} | {r.mean_temp_paper:.2f} | {r.std_temp:.2f} | {r.std_temp_paper:.2f} |")

    columns = [("mean_power_kw", ".3f", "average power (kW)"), ("energy_kwh", ",.0f", "energy (kWh)"),
               ("peak_minutes", ",.0f", "peak duration (min)"), ("peak_energy_kwh", ",.0f", "peak energy (kWh)")]  # fmt: skip
    out += ["", "## Table II: power consumption over the test period", ""]
    out += ["Changes are relative to scenario 1 of the same cluster. Paper energies are the printed values divided by 10.", ""]
    out += ["| houses | scenario | " + " | ".join(f"{title} | paper" for _, _, title in columns) + " |", "|---|---|" + "---|---|" * len(columns)]
    cells = [_with_change(df, column + suffix, fmt) for column, fmt, _ in columns for suffix in ("", "_paper")]
    for i, r in enumerate(df.itertuples()):
        out.append(f"| {r.houses} | {r.scenario} | " + " | ".join(column[i] for column in cells) + " |")
    return "\n".join(out) + "\n"


def figure3(run: Path, n: int = 4, hours: int = 50):
    """Temperatures in the n-house cluster during the first two days of the test, one panel per scenario."""
    fig, axes = plt.subplots(len(SCENARIOS), 1, figsize=(9, 8.5), sharex=True, sharey=True, layout="constrained")
    for ax, scenario in zip(axes, SCENARIOS):
        try:
            trajectory = np.load(run / "results" / f"trajectory_{n}h_s{scenario}.npz")
        except FileNotFoundError as e:
            print(f"Stopping evaluation at scenario {scenario} because it was not found.")
            break
        count = min(hours * 4, len(trajectory["temperatures"]))
        steps = slice(0, count)
        time = np.arange(count) / 4
        ax.axhspan(20.5, 21.5, color="#f0f0f0", lw=0, label="Comfort band" if scenario == 1 else None)
        ax.plot(time, trajectory["outdoor_temperature"][steps], color=OUTDOOR_COLOR, lw=1.5, label="Outdoor")
        for house in range(n):
            ax.plot(time, trajectory["temperatures"][steps, house], color=HOUSE_COLORS[house], lw=1.5, label=f"House {house + 1}")
        ax.set_title(SCENARIO_NAMES[scenario], loc="left", fontsize=10, color="#191919")
        ax.set_ylabel("Temperature (°C)", color=TEXT_COLOR)
        ax.set_ylim(-10, 25)
        ax.grid(axis="y", color=GRID_COLOR, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_COLOR, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[-1].set_xlabel("Time since the start of the test (h)", color=TEXT_COLOR)
    axes[-1].set_xlim(0, hours)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="outside lower center", ncols=n + 2, frameon=False, labelcolor="#191919")
    return fig


def report(run: Path) -> str:
    """Write metrics.csv, tables.md and fig3_temperatures.png in <run>/results; return the tables."""
    results = run / "results"
    df = collect(run)
    df.to_csv(results / "metrics.csv", index=False, float_format="%.4f")
    text = tables(df)
    (results / "tables.md").write_text(text)
    clusters = df.houses.unique()
    fig = figure3(run, 4 if 4 in clusters else clusters.max())
    fig.savefig(results / "fig3_temperatures.png", dpi=150)
    plt.close(fig)
    return text
