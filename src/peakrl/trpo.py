"""Trust Region Policy Optimization, ported from stable-baselines 2.8 (``trpo_mpi``), the
implementation used for the paper, for a single never-ending environment.

Followed step by step: Gaussian policy with a state-independent log-std, separate policy and value
networks (tanh), GAE, Fisher-vector products on one sample in five, conjugate gradient, a
backtracking line search accepting KL <= 1.5 max_kl, and a value function fitted with Adam.
Networks are stored under the stable-baselines 2 variable names (``pi_fc0_w``, .., ``pi_logstd``),
so agents trained here and the converted 2019 agents share one file format.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


def network(xp, params, net: str, x):
    """Output of the ``pi`` (action mean) or ``vf`` (value) network; ``xp`` is numpy or torch."""
    inputs = x
    layer = 0
    while f"{net}_fc{layer}_w" in params:
        x = xp.tanh(x @ params[f"{net}_fc{layer}_w"] + params[f"{net}_fc{layer}_b"])
        layer += 1
    output = x @ params[f"{net}_w"] + params[f"{net}_b"]
    if net == "pi" and "action_skip" in params:
        if "residual_action_limit" in params:
            limit = params["residual_action_limit"]
            output = limit * xp.tanh(output / limit)
        output = output + inputs @ params["action_skip"] + params["action_skip_bias"]
    return output


def sample_action(params, obs, rng: np.random.Generator):
    """Draw an action from the Gaussian policy (numpy)."""
    mean = network(np, params, "pi", obs)
    return mean + np.exp(params["pi_logstd"][0]) * rng.standard_normal(mean.shape)


def _init(obs_dim: int, act_dim: int, hidden: tuple[int, ...]) -> dict[str, torch.Tensor]:
    """Orthogonal initialisation: gain sqrt(2) for hidden layers, 0.01 for the action mean, 1 for the value."""
    params = {}

    def linear(name, n_in, n_out, gain):
        params[f"{name}_w"] = torch.nn.init.orthogonal_(torch.empty(n_in, n_out), gain)
        params[f"{name}_b"] = torch.zeros(n_out)

    for net, n_out, gain in (("pi", act_dim, 0.01), ("vf", 1, 1.0)):
        n_in = obs_dim
        for layer, width in enumerate(hidden):
            linear(f"{net}_fc{layer}", n_in, width, 2**0.5)
            n_in = width
        linear(net, n_in, n_out, gain)
    params["pi_logstd"] = torch.zeros(1, act_dim)
    return {name: value.requires_grad_() for name, value in params.items()}


def _conjugate_gradient(matvec, b, iters: int, tol: float = 1e-10):
    x, r, p = torch.zeros_like(b), b.clone(), b.clone()
    rr = r @ r
    for _ in range(iters):
        z = matvec(p)
        alpha = rr / (p @ z)
        x += alpha * p
        r -= alpha * z
        rr, rr_old = r @ r, rr
        p = r + rr / rr_old * p
        if rr < tol:
            break
    return x


def _policy_step(params, pi_params, obs, actions, advantages, max_kl, cg_iters, cg_damping):
    """Move the policy along the natural gradient, to the edge of the trust region, with a line search."""
    with torch.no_grad():
        old_mean, old_logstd = network(torch, params, "pi", obs), params["pi_logstd"].clone()

    def log_prob(mean, logstd):
        return (-0.5 * ((actions - mean) / logstd.exp()) ** 2 - logstd).sum(1)

    def surrogate_and_kl(rows=slice(None)):
        mean, logstd = network(torch, params, "pi", obs), params["pi_logstd"]
        surrogate = ((log_prob(mean, logstd) - log_prob(old_mean, old_logstd)).exp() * advantages).mean()
        kl = (logstd - old_logstd + (old_logstd.exp() ** 2 + (old_mean - mean) ** 2) / (2 * logstd.exp() ** 2) - 0.5).sum(1)
        return surrogate, kl[rows].mean()

    def flat_grad(output, **kwargs):
        return torch.cat([g.reshape(-1) for g in torch.autograd.grad(output, pi_params, **kwargs)])

    def fisher_vector_product(vector):  # on one sample in five
        kl_grad = flat_grad(surrogate_and_kl(slice(None, None, 5))[1], create_graph=True)
        return flat_grad(kl_grad @ vector) + cg_damping * vector

    def set_policy(flat):  # in place: numpy views of the parameters stay valid
        start = 0
        for value in pi_params:
            value.copy_(flat[start : start + value.numel()].view_as(value))
            start += value.numel()

    surrogate_before, _ = surrogate_and_kl()
    gradient = flat_grad(surrogate_before)
    if not torch.isfinite(gradient).all() or gradient.norm() < 1e-12:
        return
    direction = _conjugate_gradient(fisher_vector_product, gradient, cg_iters)
    full_step = direction / torch.sqrt(0.5 * (direction @ fisher_vector_product(direction)).abs() / max_kl)
    before = torch.cat([value.detach().reshape(-1) for value in pi_params])
    with torch.no_grad():
        step_size = 1.0
        for _ in range(10):
            set_policy(before + step_size * full_step)
            surrogate, kl = surrogate_and_kl()
            if torch.isfinite(surrogate) and torch.isfinite(kl) and kl <= 1.5 * max_kl and surrogate >= surrogate_before:
                return
            step_size *= 0.5
        set_policy(before)


def train_trpo(
    env,
    total_timesteps: int = 1_000_000,
    seed: int = 0,
    log=None,
    *,
    steps_per_batch: int = 4096,  # the only non-default setting of the paper
    hidden: tuple[int, ...] = (32, 32),
    gamma: float = 0.99,
    lam: float = 0.98,
    max_kl: float = 0.01,
    cg_iters: int = 10,
    cg_damping: float = 0.01,
    vf_stepsize: float = 3e-4,
    vf_iters: int = 3,
    vf_batch: int = 128,
    reward_scale: float = 1.0,
    reward_offset: float = 0.0,
    diagnostics=None,
    initial_action_std: float = 1.0,
    residual_controller_gain: float = 0.0,
    residual_action_limit: float = 0.0,
    initial_weights: dict[str, np.ndarray] | None = None,
    checkpoint_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Train on ``env`` and return the network parameters. ``log(timesteps, mean_reward)`` is called per batch."""
    if not np.isfinite(reward_scale) or reward_scale <= 0:
        raise ValueError("reward_scale must be positive and finite")
    if not np.isfinite(reward_offset):
        raise ValueError("reward_offset must be finite")
    if not np.isfinite(initial_action_std) or initial_action_std <= 0:
        raise ValueError("initial_action_std must be positive and finite")
    if residual_controller_gain > 0 and not getattr(env, "observe_actions", False):
        raise ValueError("The integral-controller prior requires previous signed actions in the observation")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = _init(env.observation_space.shape[0], env.action_space.shape[0], hidden)
    with torch.no_grad():
        params["pi_logstd"].fill_(np.log(initial_action_std))
        if initial_weights is not None:
            for name, value in params.items():
                source = torch.as_tensor(initial_weights[name])
                if name.endswith("fc0_w") and source.shape[0] < value.shape[0] and source.shape[1] == value.shape[1]:
                    value.zero_()
                    value[:source.shape[0]].copy_(source)
                else:
                    if source.shape != value.shape:
                        raise ValueError(f"Warm-start shape mismatch for {name}: {source.shape} != {value.shape}")
                    value.copy_(source)
        if residual_controller_gain > 0:
            n = env.action_space.shape[0]
            skip = torch.zeros(env.observation_space.shape[0], n)
            index = torch.arange(n)
            skip[index, index] = -residual_controller_gain * env.room_temperature_scale
            skip[n + 3 + index, index] = 1.0
            params["action_skip"] = skip
            params["action_skip_bias"] = torch.tensor(
                residual_controller_gain * (env.setpoints[0] - env.room_temperature_center), dtype=torch.float32)
            if residual_action_limit > 0:
                params["residual_action_limit"] = torch.tensor(residual_action_limit, dtype=torch.float32)
            for name in ("pi_w", "pi_b", "vf_w", "vf_b"):
                params[name].zero_()
    weights = {name: value.detach().numpy() for name, value in params.items()}  # numpy views, for acting
    pi_params = [value for name, value in params.items() if name.startswith("pi")]
    vf_params = [value for name, value in params.items() if name.startswith("vf")]
    vf_optimiser = torch.optim.Adam(vf_params, lr=vf_stepsize, eps=1e-8)
    low, high = env.action_space.low, env.action_space.high

    obs, _ = env.reset(seed=seed)
    timesteps = 0
    signature = None
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        settings = ("n", "split", "p", "noise_std", "power_penalty", "peak_threshold", "reward_mode",
                    "temperature_mse_weight", "outside_mse_weight", "room_temperature_center",
                    "room_temperature_scale", "observe_actions")
        forecaster = getattr(env, "forecaster", None)
        forecast_hash = None if forecaster is None else hashlib.sha256(
            b"".join(v.tobytes() for _, v in sorted(forecaster.weights.items()))
            + forecaster.lags.tobytes() + repr(forecaster.scale).encode()).hexdigest()
        signature = (1, type(env).__qualname__, tuple((k, repr(getattr(env, k, None))) for k in settings),
                     forecast_hash, seed, hidden, steps_per_batch, gamma, lam, max_kl, cg_iters, cg_damping,
                     vf_stepsize, vf_iters, vf_batch, reward_scale, reward_offset, initial_action_std,
                     residual_controller_gain, residual_action_limit,
                     tuple((k, tuple(v.shape)) for k, v in params.items()))
        if checkpoint_path.exists():
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if saved["signature"] != signature:
                raise ValueError("Checkpoint settings differ; use a new run directory")
            with torch.no_grad():
                for name, value in params.items():
                    value.copy_(saved["params"][name])
            vf_optimiser.load_state_dict(saved["optimiser"])
            rng.bit_generator.state = saved["rng"]
            env.np_random.bit_generator.state = saved["env_rng"]
            torch.set_rng_state(saved["torch_rng"])
            for name, value in saved["environment"].items():
                setattr(env, name, value)
            obs, timesteps = saved["observation"], saved["timesteps"]
    while timesteps < total_timesteps:
        # Collect one batch with the current policy.
        observations = np.empty((steps_per_batch + 1, obs.size), np.float32)
        actions = np.empty((steps_per_batch, low.size), np.float32)
        rewards = np.empty(steps_per_batch, np.float32)
        for t in range(steps_per_batch):
            observations[t] = obs
            actions[t] = sample_action(weights, obs, rng)
            obs, rewards[t], *_ = env.step(np.clip(actions[t], low, high))
        observations[-1] = obs
        timesteps += steps_per_batch
        raw_mean_reward = float(rewards.mean())
        rewards = (rewards - reward_offset) * reward_scale

        # Generalised advantage estimation, bootstrapped with the value of the last observation.
        all_obs = torch.from_numpy(observations)
        with torch.no_grad():
            values = network(torch, params, "vf", all_obs)[:, 0].numpy()
        advantages = np.empty(steps_per_batch, np.float32)
        last = 0.0
        for t in reversed(range(steps_per_batch)):
            delta = rewards[t] + gamma * values[t + 1] - values[t]
            advantages[t] = last = delta + gamma * lam * last
        returns = torch.from_numpy(advantages + values[:-1])
        advantage_std = float(advantages.std())
        if advantage_std > 1e-8:
            policy_advantages = torch.from_numpy((advantages - advantages.mean()) / advantage_std)
            _policy_step(params, pi_params, all_obs[:-1], torch.from_numpy(actions), policy_advantages, max_kl, cg_iters, cg_damping)

        # Value function regression on the lambda-returns.
        for _ in range(vf_iters):
            order = rng.permutation(steps_per_batch)
            for start in range(0, steps_per_batch - vf_batch + 1, vf_batch):
                batch = order[start : start + vf_batch]
                vf_optimiser.zero_grad()
                ((network(torch, params, "vf", all_obs[batch])[:, 0] - returns[batch]) ** 2).mean().backward()
                vf_optimiser.step()

        if diagnostics:
            with torch.no_grad():
                hidden_values = all_obs[:-1]
                layer = 0
                while f"vf_fc{layer}_w" in params:
                    hidden_values = torch.tanh(hidden_values @ params[f"vf_fc{layer}_w"] + params[f"vf_fc{layer}_b"])
                    layer += 1
                prediction = (hidden_values @ params["vf_w"] + params["vf_b"])[:, 0]
                residual = prediction - returns
                target_var = returns.var(unbiased=False).clamp_min(1e-12)
                diagnostics({"timesteps": timesteps, "mean_reward": raw_mean_reward,
                             "scaled_mean_reward": float(rewards.mean()),
                             "value_mse": float((residual**2).mean()),
                             "value_explained_variance": float(1 - residual.var(unbiased=False) / target_var),
                             "value_std": float(prediction.std(unbiased=False)),
                             "target_std": float(returns.std(unbiased=False)),
                             "value_hidden_saturation_pct": float(100 * (hidden_values.abs() > .99).float().mean()),
                             "mean_action_std": float(np.exp(weights["pi_logstd"]).mean())})
        if log:
            log(timesteps, raw_mean_reward)
        if checkpoint_path is not None:
            saved = {"signature": signature, "params": {k: v.detach() for k, v in params.items()},
                     "optimiser": vf_optimiser.state_dict(), "rng": rng.bit_generator.state,
                     "env_rng": env.np_random.bit_generator.state, "torch_rng": torch.get_rng_state(),
                     "environment": {k: getattr(env, k) for k in ("t", "room", "wall", "power_memory")},
                     "observation": obs, "timesteps": timesteps}
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(saved, temporary)
            temporary.replace(checkpoint_path)
    return {name: value.copy() for name, value in weights.items()}
