"""Return normalisation, reward shape of scenario 1, and the two scenario-3 observations."""

from pathlib import Path

import numpy as np
import pytest

import peakrl.trpo as trpo
from peakrl.env import TCLClusterEnv
from peakrl.experiment import make_env

REFERENCE = Path(__file__).resolve().parents[1] / "reference"
KW = dict(steps_per_batch=256, hidden=(8,))


def test_scenario_1_uses_the_requested_reward():
    assert make_env(REFERENCE, 1, 1, "train").reward_mode == "legacy"
    assert make_env(REFERENCE, 1, 1, "train", "quadratic").reward_mode == "quadratic"


def test_scenario_3_observation_follows_the_saved_agent(tmp_path):
    # The 2019 agents observe the peak gap only; a new run observes the peak time too.
    reference = make_env(REFERENCE, 2, 3, "test")
    assert reference.observation_space.shape == (2 + 4,) and reference.reset()[0].shape == (6,)
    new = tmp_path / "run"
    (new / "profiles").mkdir(parents=True)
    (new / "forecasters").mkdir()
    for path in ["profiles/2h.csv.gz", "forecasters/2h.npz"]:
        (new / path).write_bytes((REFERENCE / path).read_bytes())
    env = make_env(new, 2, 3, "test")
    obs, _ = env.reset()
    assert env.observation_space.shape == (2 + 5,) and obs.shape == (7,)
    for _ in range(20):  # the peak time is scaled to [0, 1]
        peak_time = env.step(np.zeros(2))[0][-1]
        assert 0 <= peak_time <= 1 and peak_time * 7 == pytest.approx(round(peak_time * 7))


def test_normalisation_off_is_the_original_algorithm(monkeypatch):
    # Without the normalisation the helpers are never called.
    for name in ("_running_reward_centre", "_running_return_scale"):
        monkeypatch.setattr(trpo, name, lambda *a, **k: pytest.fail("normalisation used"))
    trpo.train_trpo(TCLClusterEnv(1), 256, 0, center_returns=False, normalize_returns=False, **KW)


def test_popart_correction_is_exact_and_logged_reward_is_raw(monkeypatch):
    """V is not trained (vf_iters=0), so its output layer moves only by the PopArt correction."""
    centres, scales, raw = [], [], []
    centre, scale = trpo._running_reward_centre, trpo._running_return_scale

    def record_centre(rewards, mean, momentum=0.9):
        raw.append(float(np.mean(rewards)))
        out = centre(rewards, mean, momentum)
        centres.append(out[1])
        return out

    def record_scale(rewards, gamma, acc, var, momentum=0.9):
        out = scale(rewards, gamma, acc, var, momentum)
        scales.append(1 / np.sqrt(out[2] + 1e-8))
        return out

    monkeypatch.setattr(trpo, "_running_reward_centre", record_centre)
    monkeypatch.setattr(trpo, "_running_return_scale", record_scale)
    initial = trpo.train_trpo(TCLClusterEnv(1), 0, 3, vf_iters=0, **KW)
    logged = []
    weights = trpo.train_trpo(TCLClusterEnv(1), 256 * 6, 3, log=lambda t, r: logged.append(r), vf_iters=0, **KW)
    w, b = initial["vf_w"].astype(float), 0.0
    for m0, m1, s0, s1 in zip(centres, centres[1:], scales, scales[1:]):
        w, b = w * s1 / s0, b * s1 / s0 - (m1 - m0) * s1 / (1 - 0.99)
    assert abs(centres[-1] - centres[0]) > 1e-3 and abs(scales[-1] / scales[0] - 1) > 1e-3
    np.testing.assert_allclose(weights["vf_w"], w, rtol=1e-4)
    assert float(weights["vf_b"][0]) == pytest.approx(b, rel=1e-4, abs=1e-6)
    np.testing.assert_allclose(logged, raw, rtol=1e-5)


def test_running_return_scale_matches_vecnormalize():
    rng = np.random.default_rng(1)
    rewards = (0.7 + 0.1 * rng.standard_normal(4096 * 3)).astype(np.float32).reshape(3, 4096)
    state, acc, var = (0.0, None), 0.0, None
    for batch in rewards:
        scaled, *state = trpo._running_return_scale(batch, 0.99, *state)
        disc = np.empty(len(batch))
        for i, r in enumerate(batch):
            acc = 0.99 * acc + r
            disc[i] = acc
        var = disc.var() if var is None else 0.9 * var + 0.1 * disc.var()
        np.testing.assert_allclose(scaled, batch / np.sqrt(var + 1e-8), rtol=1e-5)


@pytest.mark.parametrize("normalised", [False, True])
def test_diagnostics_describe_the_value_function_without_changing_training(normalised):
    flags = dict(center_returns=normalised, normalize_returns=normalised)
    rows = []
    with_diagnostics = trpo.train_trpo(TCLClusterEnv(1), 512, 0, diagnostics=rows.append, **flags, **KW)
    without = trpo.train_trpo(TCLClusterEnv(1), 512, 0, **flags, **KW)
    assert all(np.array_equal(with_diagnostics[k], without[k]) for k in without)
    assert [row["timesteps"] for row in rows] == [256, 512]
    extra = {"return_scale", "reward_centre"} if normalised else set()
    assert set(rows[0]) == {"timesteps", "mean_reward", "scaled_mean_reward", "value_mse", "value_explained_variance",
                            "value_std", "target_std", "value_hidden_saturation_pct", "mean_action_std"} | extra
    assert all(0 <= row["value_hidden_saturation_pct"] <= 100 and row["value_mse"] >= 0 for row in rows)
    if not normalised:
        assert rows[0]["scaled_mean_reward"] == pytest.approx(rows[0]["mean_reward"])
