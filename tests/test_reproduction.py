"""Checks that this port behaves like the original 2019 code.

Fixtures (tests/fixtures):

* ``keras_golden.npz``: outputs of the four original Keras 2.2.4 LSTM files, computed by real
  Keras (TensorFlow 2.3) on a fixed input batch.
* ``env_golden.npz``: observations and rewards returned by the original, unmodified
  ``real_building_cc.py`` for fixed action sequences, with the non-HVAC noise switched off.
"""

from pathlib import Path

import numpy as np
import pytest

from peakrl.agents import load_policy, rollout
from peakrl.env import TCLClusterEnv, load_weather
from peakrl.experiment import CLUSTERS, SCENARIOS, agent_path, load_profile, make_env, peak_threshold
from peakrl.forecaster import HORIZON, POWER_MEMORY, Forecaster, forward, make_dataset, mape, select_lags, train_forecaster
from peakrl.trpo import train_trpo

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"
FIXTURES = Path(__file__).parent / "fixtures"

# Constants hard-coded in the original environment (peak_setpoints and scaling).
PEAK_SETPOINTS = {1: 10064, 2: 19728, 4: 39435, 6: 58977}
POWER_MEANS = {1: 5807.162310606061, 2: 11518.161856060606, 4: 23174.340378787878, 6: 34776.68450757576}

# (houses, split, scenario, steps skipped before recording), in the order the fixture was generated.
GOLDEN_CASES = [(4, "train", 1, 0), (1, "test", 2, 0), (6, "test", 3, 0), (4, "test", 3, 0), (2, "train", 3, 26300)]
GOLDEN_STEPS = 250


def golden_actions():
    """The action sequences fed to the original environment, one per golden case."""
    rng = np.random.RandomState(42)
    return [np.clip(0.45 + 0.35 * rng.standard_normal((skip + GOLDEN_STEPS, n)), -1, 1) for n, _, _, skip in GOLDEN_CASES]


@pytest.mark.parametrize("case", range(len(GOLDEN_CASES)))
def test_env_matches_original(case):
    n, split, scenario, skip = GOLDEN_CASES[case]
    golden = np.load(FIXTURES / "env_golden.npz")
    key = f"{n}_{split}_{int(scenario > 1)}_{int(scenario == 3)}_{skip}"
    env = make_env(REFERENCE, n, scenario, split)
    env.noise_std = 0.0
    obs, _ = env.reset()
    np.testing.assert_allclose(obs, golden[key + "_obs0"], atol=1e-6)
    observations, rewards = [], []
    for action in golden_actions()[case]:
        obs, reward, *_ = env.step(action)
        observations.append(obs)
        rewards.append(reward)
    np.testing.assert_allclose(observations[skip:], golden[key + "_obs"], atol=2e-6)
    np.testing.assert_allclose(rewards[skip:], golden[key + "_rewards"], atol=2e-6)


def test_thermal_step_matches_explicit_euler():
    """The closed-form control step equals the 1000 explicit sub-steps of the original."""
    env = TCLClusterEnv(3)
    room, wall, outdoor = np.array([21.0, 18.5, 24.0]), np.array([13.0, 13.0, 19.0]), -4.0
    heat = np.array([1.0, 0.3, -0.5]) * env.p.hvac_power
    inside, outside = env._convection(room, wall), env._convection(outdoor, wall)
    r, w = room.copy(), wall.copy()
    for _ in range(env.p.n_substeps):
        r, w = (
            r + env._k_envelope * (outdoor - r) + (w - r) * inside * env._k_air + heat * env._k_air,
            w + (outdoor - w) * outside * env._k_wall + (r - w) * inside * env._k_wall,
        )
    new_room, new_wall = env._thermal_step(room, wall, outdoor, heat)
    np.testing.assert_allclose(new_room, r, rtol=1e-10)
    np.testing.assert_allclose(new_wall, w, rtol=1e-10)


@pytest.mark.parametrize("n", CLUSTERS)
def test_forecaster_matches_keras(n):
    golden = np.load(FIXTURES / "keras_golden.npz")
    forecaster = Forecaster.load(REFERENCE / "forecasters" / f"{n}h.npz")
    np.testing.assert_allclose(forward(np, forecaster.weights, golden["x"]), golden[f"y{n}"], atol=2e-6)


@pytest.mark.parametrize("n", CLUSTERS)
def test_calibration_matches_original_constants(n):
    """Peak threshold and power scale derive from the 2015 scenario-1 profile exactly as hard-coded in 2019."""
    profile = load_profile(REFERENCE, n)
    assert peak_threshold(profile) == PEAK_SETPOINTS[n]
    assert Forecaster.load(REFERENCE / "forecasters" / f"{n}h.npz").scale == pytest.approx(1 + POWER_MEANS[n], rel=1e-12)


@pytest.mark.parametrize("n", CLUSTERS)
def test_reference_forecaster_accuracy(n):
    """The 2019 forecasters predict their own training profile within a few percent (paper: 5.47 % MAPE)."""
    forecaster = Forecaster.load(REFERENCE / "forecasters" / f"{n}h.npz")
    x, y = make_dataset(forecaster, load_weather("train")["features"], load_profile(REFERENCE, n))
    assert mape(forecaster, x[::20], y[::20]) < 6.5


@pytest.mark.parametrize("n", CLUSTERS)
@pytest.mark.parametrize("scenario", [s for s in SCENARIOS if agent_path(REFERENCE, 1, s).exists()])  # 2019: 1-3
def test_reference_agents_hold_temperature(n, scenario):
    """Every 2019 agent keeps the houses around 21 degC over the first (cold) two test days."""
    env = make_env(REFERENCE, n, scenario, "test")
    trajectory = rollout(env, load_policy(agent_path(REFERENCE, n, scenario)), 192)
    assert trajectory["temperatures"].shape == (192, n)
    assert 18.5 < trajectory["temperatures"][8:].mean() < 22.5


def test_selected_lags_fit_in_power_memory():
    """Lags come from the last day only, even when the profile correlates more strongly two days back."""
    t = np.arange(5000)
    power = 1000 + 100 * np.sin(2 * np.pi * t / 192) + np.random.default_rng(0).normal(0, 20, t.size)
    lags = select_lags(power)
    assert len(set(lags.tolist())) == 16 and lags.max() < POWER_MEMORY
    assert sorted(select_lags(load_profile(REFERENCE, 1)).tolist()) == [*range(8), *range(91, 99)]


def test_training_pipeline_smoke(tmp_path):
    """Two TRPO batches on scenario 3, a short forecaster fit, and save/load round trips."""
    curve = []
    weights = train_trpo(make_env(REFERENCE, 2, 3, "train"), 1024, log=lambda t, r: curve.append((t, r)), steps_per_batch=512)
    np.savez(tmp_path / "agent.npz", **weights)
    trajectory = rollout(make_env(REFERENCE, 2, 3, "test"), load_policy(tmp_path / "agent.npz"), 20)
    assert np.isfinite(trajectory["total_power"]).all()
    assert [t for t, _ in curve] == [512, 1024] and weights["pi_logstd"].shape == (1, 2)
    assert set(np.load(REFERENCE / "agents" / "2h_s3.npz").files) <= set(weights)

    features, power = load_weather("train")["features"][:1500], load_profile(REFERENCE, 2)[:1500]
    forecaster, stats = train_forecaster(features, power, max_epochs=2, log=lambda _: None)
    forecaster.save(tmp_path / "forecaster.npz")
    reloaded = Forecaster.load(tmp_path / "forecaster.npz")
    prediction = reloaded(features[200], power[101:201])
    assert prediction.shape == (HORIZON,) and np.isfinite(prediction).all()
    assert np.isfinite(stats["test_mape"]) and len(stats["lags"]) == 16
