"""The experiment of section V, as stages that read and write a *run directory*:

    <run>/agents/{n}h_s{k}.npz       TRPO agent for n houses, scenario k   (stage ``train``)
    <run>/profiles/{n}h.csv.gz       2015 power profile of the scenario-1 agent (stage ``train``, k=1)
    <run>/forecasters/{n}h.npz       LSTM forecaster fitted on that profile (stage ``forecast``)
    <run>/results/                   test trajectories, tables and figure   (stage ``evaluate``)

``reference/`` is such a directory, holding the agents, profiles and forecasters produced in 2019.

Scenarios: 1 = temperature only, 2 = + power penalty, 3 = + peak forecast, 4 = + full forecast.
The profile of scenario 1 defines the peak threshold and trains the forecaster, so scenario 1 must
be trained first, then the forecaster, then scenarios 2 and 3.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .agents import load_policy, rollout
from .env import STEPS_PER_DAY, TEST_STEPS, TCLClusterEnv, load_weather
from .forecaster import POWER_MEMORY, Forecaster, train_forecaster
from .trpo import train_trpo

CLUSTERS = (1, 2, 4, 6)
SCENARIOS = (1, 2, 3, 4)


def prepare_run(run: Path):
    """Version the new experiment; never silently retrain an archived legacy run."""
    run.mkdir(parents=True, exist_ok=True)
    path = run / "config.json"
    if not path.exists():
        if any((run / "agents").glob("*.npz")):
            raise ValueError("Use a new run directory for the revised reward")
        path.write_text(json.dumps({"reward_mode": "quadratic", "forecast_peak_time": True,
                                    "temperature_mse_weight": 0.2, "outside_mse_weight": 4.0,
                                    "comfort_band_c": [20.5, 21.5], "forecast_normalized": True}, indent=2))


def environment_settings(run: Path, n: int) -> dict:
    path = run / "config.json"
    if path.exists():
        config = json.loads(path.read_text())
        return {k: config[k] for k in ("reward_mode", "forecast_peak_time")}
    # Archived 2019/pretrained agents use one forecast feature; this branch's later agents use two.
    path = agent_path(run, n, 3)
    two_features = path.exists() and np.load(path)["pi_fc0_w"].shape[0] == n + 5
    return {"reward_mode": "legacy", "forecast_peak_time": bool(two_features)}


def agent_path(run: Path, n: int, scenario: int) -> Path:
    return run / "agents" / f"{n}h_s{scenario}.npz"


def load_profile(run: Path, n: int) -> np.ndarray:
    """Aggregated power (W) of the scenario-1 agent over the training period."""
    return pd.read_csv(run / "profiles" / f"{n}h.csv.gz").power.to_numpy(float)


def peak_threshold(profile: np.ndarray) -> float:
    """Power above which the cluster is in a peak period: the lowest of the top 10 % baseline powers.

    As in the 2019 notebook, the first 90 days of the profile are skipped, so the threshold is the
    90th percentile of July-December 2015.
    """
    tail = np.sort(profile[90 * STEPS_PER_DAY :])
    return float(tail[int(len(tail) * 0.9)])


def make_env(run: Path, n: int, scenario: int, split: str) -> TCLClusterEnv:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    settings = environment_settings(run, n)
    if scenario == 1:
        return TCLClusterEnv(n, split, **settings)
    profile = load_profile(run, n)
    kwargs = {"power_penalty": 1.0, "peak_threshold": peak_threshold(profile)}
    needs_forecast = scenario in (3, 4)
    path = agent_path(run, n, scenario)
    if scenario == 4 and settings["reward_mode"] == "legacy" and path.exists():
        # Old S4 agents were trained without a forecaster, just like S2.
        with np.load(path) as weights:
            needs_forecast = weights["pi_fc0_w"].shape[0] > n + 3
    if needs_forecast:
        kwargs.update(forecaster=Forecaster.load(run / "forecasters" / f"{n}h.npz"), initial_power=profile[:POWER_MEMORY])
    if scenario == 4:
        kwargs.update(whole_forecast=True)
    return TCLClusterEnv(n, split, **kwargs, **settings)


def train(run: Path, n: int, scenario: int, timesteps: int = 1_000_000, seed: int = 0) -> str:
    """Train one agent on the 2015 weather; for scenario 1, also record its 2015 power profile."""
    path = agent_path(run, n, scenario)
    prepare_run(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".csv").open("w", buffering=1) as curve:  # learning curve: mean reward of each batch
        curve.write("timesteps,mean_reward\n")
        weights = train_trpo(make_env(run, n, scenario, "train"), timesteps, seed, lambda t, r: curve.write(f"{t},{r:.6f}\n"))
    np.savez(path, **weights)
    if scenario == 1:
        env = make_env(run, n, 1, "train")
        trajectory = rollout(env, load_policy(path, seed), env.n_steps, seed)
        profile = pd.DataFrame({"timestamp": trajectory["timestamp"], "power": trajectory["total_power"].round().astype(int)})
        (run / "profiles").mkdir(exist_ok=True)
        profile.to_csv(run / "profiles" / f"{n}h.csv.gz", index=False)

    return f"trained {path}"


def forecast(run: Path, n: int, seed: int = 0) -> str:
    """Fit the LSTM forecaster of the n-house cluster on its scenario-1 profile."""
    forecaster, stats = train_forecaster(load_weather("train")["features"], load_profile(run, n), seed=seed, log=lambda _: None)
    path = run / "forecasters" / f"{n}h.npz"
    forecaster.save(path)
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    return f"forecaster {path}: {stats['epochs']} epochs, test MAPE {stats['test_mape']:.2f} %"


def evaluate(run: Path, n: int, seed: int = 0, steps: int = TEST_STEPS) -> str:
    """Run available agents over the 2016 test period and save their trajectories."""
    (run / "results").mkdir(exist_ok=True)
    for scenario in SCENARIOS:
        if not agent_path(run, n, scenario).exists():
            continue
        env = make_env(run, n, scenario, "test")
        policy = load_policy(agent_path(run, n, scenario), seed)
        trajectory = rollout(env, policy, steps, seed)
        np.savez_compressed(run / "results" / f"trajectory_{n}h_s{scenario}.npz", **trajectory)
    return f"evaluated {n} house(s)"
