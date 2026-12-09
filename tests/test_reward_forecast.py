"""Comfort penalty and forecast inputs used by the new runs."""

import numpy as np
import pytest

from peakrl.env import TCLClusterEnv
from peakrl.experiment import make_env, prepare_run
from peakrl.forecaster import HORIZON


def test_comfort_reward():
    env = TCLClusterEnv(1)
    reward = lambda error: env._reward(np.array([21.0 + error]), np.array([21.0]), 0)
    assert reward(0) == 1
    assert reward(0.5) == pytest.approx(0.95)
    assert reward(1) == pytest.approx(-0.2)
    assert reward(2) < reward(1) < reward(0.5)
    assert reward(-1) == reward(1)
    assert reward(0.5 + 1e-6) == pytest.approx(reward(0.5), abs=1e-6)
    cluster = TCLClusterEnv(4)
    assert cluster._reward(np.full(4, 22), np.full(4, 21), 0) == pytest.approx(reward(1))


@pytest.mark.parametrize("whole", [False, True])
def test_forecast_observation(whole):
    calls = []

    def forecast(features, history):
        calls.append(history.copy())
        return np.arange(HORIZON) * 1000.0 + history[-1]

    env = TCLClusterEnv(2, forecaster=forecast, whole_forecast=whole, peak_threshold=20000)
    obs, _ = env.reset(seed=0)
    expected = 2 + 3 + (HORIZON if whole else 2)
    assert obs.shape == env.observation_space.shape == (expected,)
    prediction = np.arange(HORIZON) * 1000.0 + env.initial_power[-1]
    if whole:
        np.testing.assert_allclose(obs[-HORIZON:], prediction / env.max_power)
    else:
        np.testing.assert_allclose(obs[-2:], [(20000 - prediction.max()) / env.max_power, 1])
    next_obs, *_ = env.step(np.zeros(2))
    assert next_obs.shape == obs.shape and np.isfinite(next_obs).all()
    assert len(calls) == 2 and not np.array_equal(calls[0], calls[1])
    assert not np.array_equal(obs[-(HORIZON if whole else 2):], next_obs[-(HORIZON if whole else 2):])


def test_scenario4_loads_forecaster(tmp_path):
    from pathlib import Path
    import shutil

    reference = Path(__file__).resolve().parents[1] / "reference"
    prepare_run(tmp_path)
    for directory, name in [("profiles", "2h.csv.gz"), ("forecasters", "2h.npz")]:
        (tmp_path / directory).mkdir()
        shutil.copyfile(reference / directory / name, tmp_path / directory / name)
    env = make_env(tmp_path, 2, 4, "test")
    assert env.forecaster is not None and env.whole_forecast
    obs, _ = env.reset(seed=0)
    assert obs.shape == (13,)
    assert np.any(obs[-HORIZON:] != 0)


def test_archived_scenario4_keeps_original_inputs():
    from pathlib import Path
    from peakrl.agents import load_policy, rollout
    from peakrl.experiment import agent_path

    run = Path(__file__).resolve().parents[1] / "previous_run_results/scenario4_testing/seed1"
    old = make_env(run, 2, 4, "test")
    assert old.forecaster is None and old.observation_space.shape == (5,)
    actual = rollout(old, load_policy(agent_path(run, 2, 4), seed=1), 20, seed=1)
    expected = rollout(make_env(run, 2, 2, "test"), load_policy(agent_path(run, 2, 2), seed=1), 20, seed=1)
    np.testing.assert_array_equal(actual["temperatures"], expected["temperatures"])
    np.testing.assert_array_equal(actual["total_power"], expected["total_power"])
