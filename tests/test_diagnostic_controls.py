from pathlib import Path
import json
import numpy as np
import pytest
from peakrl.agents import load_policy, rollout
from peakrl.experiment import make_env, prepare_run

ROOT = Path(__file__).resolve().parents[1]


def test_mean_policy_is_independent_of_policy_seed():
    paths = ROOT / "reference/agents/1h_s1.npz"
    trajectories = []
    for seed in (0, 1):
        env = make_env(ROOT / "reference", 1, 1, "test")
        env.noise_std = 0
        trajectories.append(rollout(env, load_policy(paths, seed, deterministic=True), 20, seed))
    np.testing.assert_array_equal(trajectories[0]["temperatures"], trajectories[1]["temperatures"])


def test_rollout_accepts_truncation_only_on_last_requested_step():
    class ShortEnv:
        def reset(self, seed=None):
            self.t = 0
            return np.zeros(1), {}
        def step(self, action):
            self.t += 1
            return np.zeros(1), 0, False, self.t == 3, {"step": self.t}
    assert rollout(ShortEnv(), lambda obs: 0, 3)["step"].tolist() == [1, 2, 3]
    with pytest.raises(AssertionError):
        rollout(ShortEnv(), lambda obs: 0, 4)


def test_reward_coefficients_are_loaded_from_run_config(tmp_path):
    prepare_run(tmp_path)
    path = tmp_path / "config.json"
    config = json.loads(path.read_text())
    config["temperature_mse_weight"] = 1.0
    config["observation_schema"] = "temperature_history_clock"
    path.write_text(json.dumps(config))
    env = make_env(tmp_path, 2, 1, "train")
    assert env.observe_history and env.observation_space.shape == (11,)
    assert env._reward(np.full(2, 22), np.full(2, 21), 0) == pytest.approx(-1)


def test_temperature_encoding_does_not_change_physics_or_reward():
    from peakrl.env import TCLClusterEnv
    old = TCLClusterEnv(2)
    centered = TCLClusterEnv(2, room_temperature_center=21, room_temperature_scale=5)
    old.reset(seed=0)
    obs, _ = centered.reset(seed=0)
    np.testing.assert_array_equal(obs[:2], 0)
    for _ in range(20):
        a = old.step(np.array([.35, .4]))
        b = centered.step(np.array([.35, .4]))
        np.testing.assert_array_equal(a[4]["temperatures"], b[4]["temperatures"])
        assert a[1] == b[1]
        np.testing.assert_allclose(b[0][:2] * 5 + 21, b[4]["temperatures"], atol=2e-6)
        np.testing.assert_array_equal(a[0][2:], b[0][2:])


def test_integral_prior_with_control_history_and_forecast():
    from peakrl.env import TCLClusterEnv
    from peakrl.trpo import network, train_trpo
    env = TCLClusterEnv(2, observe_actions=True, room_temperature_center=21, room_temperature_scale=5,
                        forecaster=lambda features, history: np.full(8, 1000.), whole_forecast=True)
    kwargs = dict(initial_action_std=.005, residual_controller_gain=.02, residual_action_limit=.004,
                  reward_scale=.001, reward_offset=1.)
    initial = train_trpo(env, 0, **kwargs)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (15,)
    obs[:2] = [-.2, .4]
    obs[5:7] = [.3, -.1]
    np.testing.assert_allclose(network(np, initial, "pi", obs), [.32, -.14], atol=1e-6)
    shifted = {key: value.copy() for key, value in initial.items()}
    shifted["pi_b"][:] = [100, -100]
    np.testing.assert_allclose(network(np, shifted, "pi", obs), [.324, -.144], atol=1e-6)
    obs, _, _, _, info = env.step(np.array([.2, -.1]))
    np.testing.assert_allclose(obs[5:7], [.2, -.1])
    np.testing.assert_array_equal(obs, info["observation"])
    np.testing.assert_array_equal(info["forecast"], np.full(8, 1000.))
    diagnostics = []
    trained = train_trpo(env, 256, steps_per_batch=256, diagnostics=diagnostics.append, **kwargs)
    assert diagnostics[0]["scaled_mean_reward"] == pytest.approx((diagnostics[0]["mean_reward"] - 1) * .001)
    np.testing.assert_array_equal(trained["action_skip"], initial["action_skip"])
    assert all(np.isfinite(value).all() for value in trained.values())


def test_zero_reward_does_not_produce_invalid_policy_update():
    import gymnasium as gym
    from peakrl.trpo import train_trpo
    class ZeroEnv:
        observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
        def reset(self, seed=None):
            return np.zeros(2, np.float32), {}
        def step(self, action):
            return np.zeros(2, np.float32), 0., False, False, {}
    with np.errstate(divide="raise", invalid="raise"):
        weights = train_trpo(ZeroEnv(), 32, steps_per_batch=32, vf_batch=16)
    assert all(np.isfinite(value).all() for value in weights.values())
    np.testing.assert_array_equal(weights["pi_logstd"], 0)


def test_warm_start_preserves_saved_policy_with_extra_forecast_inputs():
    from peakrl.env import TCLClusterEnv
    from peakrl.trpo import network, train_trpo
    saved = dict(np.load(ROOT / "previous_run_results/scenario3_improved/seed0/agents/2h_s1.npz"))
    env = TCLClusterEnv(2, forecaster=lambda features, history: np.full(8, 1000.), whole_forecast=True)
    weights = train_trpo(env, 0, initial_weights=saved)
    obs, _ = env.reset(seed=0)
    np.testing.assert_allclose(network(np, weights, "pi", obs), network(np, saved, "pi", obs[:5]), atol=1e-7)
    np.testing.assert_array_equal(weights["pi_logstd"], saved["pi_logstd"])
    np.testing.assert_array_equal(weights["pi_fc0_w"][5:], 0)


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    from peakrl.env import TCLClusterEnv
    from peakrl.trpo import train_trpo
    kwargs = dict(seed=2, steps_per_batch=128, hidden=(8,), vf_iters=1, vf_batch=64, reward_scale=.001)
    full = train_trpo(TCLClusterEnv(1), 256, **kwargs)
    path = tmp_path / "resume.pt"
    train_trpo(TCLClusterEnv(1), 128, checkpoint_path=path, **kwargs)
    resumed = train_trpo(TCLClusterEnv(1), 256, checkpoint_path=path, **kwargs)
    for name in full:
        np.testing.assert_array_equal(resumed[name], full[name])
    with pytest.raises(ValueError, match="Checkpoint settings differ"):
        train_trpo(TCLClusterEnv(1, temperature_mse_weight=1), 384, checkpoint_path=path, **kwargs)


def test_experiment_resume_discards_logs_beyond_saved_checkpoint(tmp_path):
    import pandas as pd
    from peakrl.experiment import train
    train(tmp_path, 1, 1, 1, seed=0)
    curve = tmp_path / "agents/1h_s1.csv"
    diagnostic = tmp_path / "training_diagnostics/1h_s1.csv"
    with curve.open("a") as stream:
        stream.write("8192,999\n")
    with diagnostic.open("a") as stream:
        stream.write("8192,999\n")
    train(tmp_path, 1, 1, 4097, seed=0)
    for path in (curve, diagnostic):
        rows = pd.read_csv(path)
        assert rows.timesteps.tolist() == [4096, 8192]
        assert rows.mean_reward.iloc[-1] != 999


def test_history_records_previous_state_without_changing_physics():
    from peakrl.env import TCLClusterEnv
    forecast = lambda features, history: np.arange(8) * 1000.
    env = TCLClusterEnv(2, observe_history=True, room_temperature_center=21, room_temperature_scale=5,
                        forecaster=forecast, whole_forecast=True)
    base = TCLClusterEnv(2, observe_actions=True, room_temperature_center=21, room_temperature_scale=5)
    obs, _ = env.reset(seed=0)
    base.reset(seed=0)
    assert obs.shape == (19,)
    np.testing.assert_array_equal(obs[7:11], [0, 0, 0, 1])
    for step in range(2):
        previous = env.room.copy()
        action = np.array([.2, -.1])
        obs, reward, _, _, info = env.step(action)
        expected = base.step(action)
        np.testing.assert_array_equal(obs[:7], expected[0])
        assert reward == expected[1]
        np.testing.assert_allclose(obs[7:9] * 5 + 21, previous, atol=2e-6)
        angle = 2 * np.pi * (step + 1) / 96
        np.testing.assert_allclose(obs[9:11], [np.sin(angle), np.cos(angle)], atol=1e-7)
        np.testing.assert_allclose(obs[11:], np.arange(8) * 1000 / env.max_power, atol=1e-7)
