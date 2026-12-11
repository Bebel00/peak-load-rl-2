"""The experiment of section V, as stages that read and write a *run directory*:

    <run>/agents/{n}h_s{k}.npz       TRPO agent for n houses, scenario k   (stage ``train``)
    <run>/profiles/{n}h.csv.gz       2015 power profile of the scenario-1 agent (stage ``train``, k=1)
    <run>/forecasters/{n}h.npz       LSTM forecaster fitted on that profile (stage ``forecast``)
    <run>/results/                   test trajectories, tables and figure   (stage ``evaluate``)

``reference/`` is such a directory, holding the agents, profiles and forecasters produced in 2019.

Scenarios: 1 = temperature only, 2 = + power penalty, 3 = + power penalty and peak forecast.
The profile of scenario 1 defines the peak threshold and trains the forecaster, so scenario 1 must
be trained first, then the forecaster, then scenarios 2 and 3.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .agents import load_policy, rollout
from .env import STEPS_PER_DAY, TEST_STEPS, TCLClusterEnv, load_weather
from .forecaster import POWER_MEMORY, Forecaster, train_forecaster
from .trpo import train_trpo

CLUSTERS = (1, 2, 4, 6)
SCENARIOS = (1, 2, 3, 4, 5)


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


def _uses_peak_time(run: Path, n: int, scenario: int) -> bool:
    """Whether the scenario-3 observation includes the forecast peak time.

    True for new agents. An agent saved with one input fewer (the 2019 agents in ``reference/``) was
    trained on the original observation, peak gap only.
    """
    path = agent_path(run, n, scenario)
    return not (path.exists() and np.load(path)["pi_fc0_w"].shape[0] == n + 4)


def make_env(run: Path, n: int, scenario: int, split: str, reward_shape: str = "legacy") -> TCLClusterEnv:
    """Environment of scenario ``scenario``; every scenario, including 1, uses ``reward_shape``."""
    if scenario == 1:
        return TCLClusterEnv(n, split, reward_shape=reward_shape)
    profile = load_profile(run, n)
    kwargs = {"power_penalty": 1.0, "peak_threshold": peak_threshold(profile), "reward_shape": reward_shape}
    if scenario == 3 or scenario == 4:
        kwargs.update(forecaster=Forecaster.load(run / "forecasters" / f"{n}h.npz"), initial_power=profile[:POWER_MEMORY])
    if scenario == 3:
        kwargs.update(forecast_peak_time=_uses_peak_time(run, n, scenario))
    if scenario == 4:
        kwargs.update(whole_forecast=True)
    if scenario == 5:
        kwargs.update(observe_history=True)
    return TCLClusterEnv(n, split, **kwargs)


def train(run: Path, n: int, scenario: int, timesteps: int = 1_000_000, seed: int = 0, reward_shape: str = "legacy",
          center_returns: bool = True, normalize_returns: bool = True) -> str:
    """Train one agent on the 2015 weather; for scenario 1, also record its 2015 power profile.

    ``center_returns`` and ``normalize_returns`` control the return normalisation of ``train_trpo``.
    Besides the learning curve, one row per batch describing the value function is written to
    ``training_diagnostics/{n}h_s{scenario}.csv``.
    """
    path = agent_path(run, n, scenario)
    path.parent.mkdir(parents=True, exist_ok=True)
    (run / "training_diagnostics").mkdir(exist_ok=True)
    fields = ["timesteps", "mean_reward", "scaled_mean_reward", "value_mse", "value_explained_variance",
              "value_std", "target_std", "value_hidden_saturation_pct", "mean_action_std"]
    fields += ["return_scale"] * normalize_returns + ["reward_centre"] * center_returns
    with path.with_suffix(".csv").open("w", buffering=1) as curve, \
         (run / "training_diagnostics" / f"{n}h_s{scenario}.csv").open("w", buffering=1, newline="") as diagnostic:
        curve.write("timesteps,mean_reward\n")  # learning curve: mean raw reward of each batch
        writer = csv.DictWriter(diagnostic, fieldnames=fields)
        writer.writeheader()
        weights = train_trpo(make_env(run, n, scenario, "train", reward_shape), timesteps, seed, lambda t, r: curve.write(f"{t},{r:.6f}\n"),
                             center_returns=center_returns, normalize_returns=normalize_returns, diagnostics=writer.writerow)
    np.savez(path, **weights)
    if scenario == 1:
        env = make_env(run, n, 1, "train", reward_shape)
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


def evaluate(run: Path, n: int, seed: int = 0, steps: int = TEST_STEPS, reward_shape: str = "legacy") -> str:
    """Run the three agents of the n-house cluster over the 2016 test period and save the trajectories."""
    (run / "results").mkdir(exist_ok=True)
    for scenario in SCENARIOS:
        env = make_env(run, n, scenario, "test", reward_shape)
        policy = None
        try:
            policy = load_policy(agent_path(run, n, scenario), seed)
        except FileNotFoundError:
            print(f"Stopping evaluation at scenario {scenario} because its agent file was not found.")
            break
        trajectory = rollout(env, policy, steps, seed)
        np.savez_compressed(run / "results" / f"trajectory_{n}h_s{scenario}.npz", **trajectory)
    return f"evaluated {n} house(s)"
