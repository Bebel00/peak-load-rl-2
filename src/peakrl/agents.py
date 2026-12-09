"""Acting with saved agents, retrained or from 2019 (same ``.npz`` format, see ``trpo.py``)."""

from __future__ import annotations

import numpy as np

from .trpo import network, sample_action


def load_policy(path, seed: int = 0, deterministic: bool = False):
    """Return ``act(observation) -> action`` for a saved agent.

    Actions are sampled from the Gaussian policy and clipped to [-1, 1], like ``model.predict(obs)``
    did in the 2019 notebooks (the learned standard deviations are a few percent of that range).
    """
    weights, rng = dict(np.load(path)), np.random.default_rng(seed)
    if deterministic:
        return lambda obs: np.clip(network(np, weights, "pi", obs), -1, 1)
    return lambda obs: np.clip(sample_action(weights, obs, rng), -1, 1)


def rollout(env, act, n_steps: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Run ``act`` in ``env`` for ``n_steps`` and return the recorded trajectory."""
    obs, _ = env.reset(seed=seed)
    records = []
    for step in range(n_steps):
        obs, _, _, truncated, info = env.step(act(obs))
        records.append(info)
        assert not truncated or step == n_steps - 1, "ran past the end of the weather data"
    return {key: np.array([r[key] for r in records]) for key in records[0]}
