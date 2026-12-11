"""Trust Region Policy Optimization, ported from stable-baselines 2.8 (``trpo_mpi``), the
implementation used for the paper, for a single never-ending environment.

Followed step by step: Gaussian policy with a state-independent log-std, separate policy and value
networks (tanh), GAE, Fisher-vector products on one sample in five, conjugate gradient, a
backtracking line search accepting KL <= 1.5 max_kl, and a value function fitted with Adam.
Networks are stored under the stable-baselines 2 variable names (``pi_fc0_w``, .., ``pi_logstd``),
so agents trained here and the converted 2019 agents share one file format.
"""

from __future__ import annotations

import numpy as np
import torch


def network(xp, params, net: str, x):
    """Output of the ``pi`` (action mean) or ``vf`` (value) network; ``xp`` is numpy or torch."""
    layer = 0
    while f"{net}_fc{layer}_w" in params:
        x = xp.tanh(x @ params[f"{net}_fc{layer}_w"] + params[f"{net}_fc{layer}_b"])
        layer += 1
    return x @ params[f"{net}_w"] + params[f"{net}_b"]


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
    direction = _conjugate_gradient(fisher_vector_product, flat_grad(surrogate_before), cg_iters)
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


def _running_reward_centre(rewards, mean: float | None, momentum: float = 0.9):
    """Subtract a running mean of the rewards, smoothed across batches.

    Returns the centred rewards, the updated mean and its change since the previous batch (0 for the
    first batch, whose own mean initialises it).
    """
    batch_mean = float(np.mean(rewards, dtype=np.float64))
    new = batch_mean if mean is None else momentum * mean + (1 - momentum) * batch_mean
    delta = 0.0 if mean is None else new - mean
    return (rewards - new).astype(np.float32), new, delta


def _running_return_scale(rewards, gamma: float, ret_acc: float, ret_var: float | None, momentum: float = 0.9):
    """Divide ``rewards`` by a running standard deviation of discounted reward sums.

    As stable-baselines3's ``VecNormalize(norm_reward=True)``: ``ret_acc`` accumulates past rewards
    (``gamma * ret_acc + r``), whose variance matches that of the returns for a roughly stationary
    signal; the variance of each batch is smoothed across batches. Returns the scaled rewards and the
    updated ``(ret_acc, ret_var)``.
    """
    disc = np.empty(len(rewards))
    for t, reward in enumerate(rewards):
        ret_acc = gamma * ret_acc + float(reward)
        disc[t] = ret_acc
    batch_var = float(disc.var())
    ret_var = batch_var if ret_var is None else momentum * ret_var + (1 - momentum) * batch_var
    return (rewards / np.sqrt(ret_var + 1e-8)).astype(np.float32), ret_acc, ret_var


def _value_diagnostics(params, obs, returns) -> dict[str, float]:
    """Fit of the value function on the batch's lambda-returns (in the units it learns), and the share of
    activations of its last hidden layer that are saturated (|tanh| > 0.99)."""
    with torch.no_grad():
        hidden_values, layer = obs, 0
        while f"vf_fc{layer}_w" in params:
            hidden_values = torch.tanh(hidden_values @ params[f"vf_fc{layer}_w"] + params[f"vf_fc{layer}_b"])
            layer += 1
        prediction = (hidden_values @ params["vf_w"] + params["vf_b"])[:, 0]
        residual = prediction - returns
        target_var = returns.var(unbiased=False).clamp_min(1e-12)
        return {"value_mse": float((residual**2).mean()),
                "value_explained_variance": float(1 - residual.var(unbiased=False) / target_var),
                "value_std": float(prediction.std(unbiased=False)),
                "target_std": float(returns.std(unbiased=False)),
                "value_hidden_saturation_pct": float(100 * (hidden_values.abs() > 0.99).float().mean())}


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
    center_returns: bool = True,
    normalize_returns: bool = True,
    diagnostics=None,
) -> dict[str, np.ndarray]:
    """Train on ``env`` and return the network parameters. ``log(timesteps, mean_reward)`` is called per batch.

    ``diagnostics(row)``, if given, is called once per batch, after the value function update, with a
    dict describing the value function (see ``_value_diagnostics``).

    With ``center_returns`` a running mean of the rewards is subtracted, and with ``normalize_returns``
    the rewards are divided by a running standard deviation of the returns, so that the value
    function learns returns of mean ~0 and standard deviation ~1 even though the reward scale changes
    by orders of magnitude during training. When the centre or the scale moves, the value function's
    output layer is corrected so that its predictions stay in the units of the new targets (PopArt).
    The logged mean reward is always the raw one.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = _init(env.observation_space.shape[0], env.action_space.shape[0], hidden)
    weights = {name: value.detach().numpy() for name, value in params.items()}  # numpy views, for acting
    pi_params = [value for name, value in params.items() if name.startswith("pi")]
    vf_params = [value for name, value in params.items() if name.startswith("vf")]
    vf_optimiser = torch.optim.Adam(vf_params, lr=vf_stepsize, eps=1e-8)
    low, high = env.action_space.low, env.action_space.high

    obs, _ = env.reset(seed=seed)
    timesteps = 0
    reward_mean, ret_acc, ret_var = None, 0.0, None  # running return normalisation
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

        # Return normalisation: centre, then scale, then keep V's predictions in the new units.
        shift, old_var = 0.0, ret_var
        if center_returns:
            rewards, reward_mean, shift = _running_reward_centre(rewards, reward_mean)
        if normalize_returns:  # centred first: the running variance is that of the returns actually learned
            rewards, ret_acc, ret_var = _running_return_scale(rewards, gamma, ret_acc, ret_var)
        if center_returns:
            # A scale change multiplies every return by ratio; the new centre then lowers it by
            # shift * scale / (1 - gamma). Applied before V is evaluated for GAE.
            scale = 1 / np.sqrt(ret_var + 1e-8) if normalize_returns else 1.0
            ratio = 1.0 if old_var is None or not normalize_returns else float(np.sqrt((old_var + 1e-8) / (ret_var + 1e-8)))
            with torch.no_grad():
                params["vf_w"] *= ratio
                params["vf_b"].mul_(ratio).sub_(shift * scale / (1 - gamma))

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
        advantages = torch.from_numpy((advantages - advantages.mean()) / advantages.std())

        _policy_step(params, pi_params, all_obs[:-1], torch.from_numpy(actions), advantages, max_kl, cg_iters, cg_damping)

        # Value function regression on the lambda-returns.
        for _ in range(vf_iters):
            order = rng.permutation(steps_per_batch)
            for start in range(0, steps_per_batch - vf_batch + 1, vf_batch):
                batch = order[start : start + vf_batch]
                vf_optimiser.zero_grad()
                ((network(torch, params, "vf", all_obs[batch])[:, 0] - returns[batch]) ** 2).mean().backward()
                vf_optimiser.step()

        if diagnostics:
            row = {"timesteps": timesteps, "mean_reward": raw_mean_reward, "scaled_mean_reward": float(rewards.mean()),
                   **_value_diagnostics(params, all_obs[:-1], returns),
                   "mean_action_std": float(np.exp(weights["pi_logstd"]).mean())}
            if normalize_returns:
                row["return_scale"] = float(1 / np.sqrt(ret_var + 1e-8))
            if center_returns:
                row["reward_centre"] = float(reward_mean)
            diagnostics(row)
        if log:
            log(timesteps, raw_mean_reward)
    return {name: value.copy() for name, value in weights.items()}
