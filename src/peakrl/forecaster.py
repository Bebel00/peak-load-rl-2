"""LSTM forecaster of the aggregated power, two hours (8 steps) ahead (section III of the paper).

The network is the one found in the 2019 Keras files: LSTM(64) -> LSTM(128) -> Dense(32) ->
Dense(8), all dense layers linear, hard-sigmoid LSTM gates (the Keras 2.2 default). Its input is a
sequence of 16 past aggregated powers, each tagged with the current weather and time of day.

The original training script was not archived, so ``train_forecaster`` is a reconstruction: the
architecture, features, scaling, loss, optimiser and batches per epoch are recovered from the
saved models; the split order and the early-stopping patience are guesses (see README).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

HORIZON = 8  # 2 hours
POWER_MEMORY = 100  # number of past aggregated powers available to the forecaster
N_LAGS = 16
LAYERS = (("lstm1", 6, 64), ("lstm2", 64, 128))
DENSE = (("dense1", 128, 32), ("dense2", 32, HORIZON))


def _lstm(xp, x, kernel, recurrent, bias):
    """Keras-layout LSTM (gates i, f, c, o) over x[batch, time, features]; returns all hidden states.

    Gates use the Keras "hard sigmoid", clip(0.2 z + 0.5, 0, 1).
    """
    units = recurrent.shape[0]
    h = c = xp.zeros((x.shape[0], units), dtype=x.dtype)
    from_input = x @ kernel + bias
    out = []
    for t in range(x.shape[1]):
        z = from_input[:, t] + h @ recurrent
        gates = xp.clip(0.2 * z + 0.5, 0, 1)
        i, f, o = gates[:, :units], gates[:, units : 2 * units], gates[:, 3 * units :]
        c = f * c + i * xp.tanh(z[:, 2 * units : 3 * units])
        h = o * xp.tanh(c)
        out.append(h)
    return xp.stack(out, 1)


def forward(xp, w, x):
    """Network output for a batch x[batch, 16, 6]; works on numpy arrays or torch tensors (``xp``)."""
    for name, _, _ in LAYERS:
        x = _lstm(xp, x, w[f"{name}_kernel"], w[f"{name}_recurrent_kernel"], w[f"{name}_bias"])
    x = x[:, -1]
    for name, _, _ in DENSE:
        x = x @ w[f"{name}_kernel"] + w[f"{name}_bias"]
    return x


def select_lags(power: np.ndarray, max_lag: int = POWER_MEMORY) -> np.ndarray:
    """The 16 past steps most correlated with the next value (auto-correlation analysis of the paper).

    Returned as offsets into the past, 0 being the latest known power, oldest first. Lags are
    searched within the power memory of the environment (about one day).
    """
    corr = [np.corrcoef(power[lag:], power[:-lag])[0, 1] for lag in range(1, max_lag + 1)]
    return np.sort(np.argsort(corr)[-N_LAGS:])[::-1]


class Forecaster:
    """Trained forecaster. ``lags`` are offsets into the past (0 = latest known power)."""

    def __init__(self, weights: dict[str, np.ndarray], lags, power_mean: float):
        self.weights = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.lags = np.asarray(lags, int)
        self.scale = 1.0 + float(power_mean)

    def inputs(self, features: np.ndarray, lagged_power: np.ndarray) -> np.ndarray:
        """Build x[batch, 16, 6] from weather features [batch, 5] and lagged powers [batch, 16] (W)."""
        tiled = np.repeat(features[:, None, :], N_LAGS, axis=1)
        return np.concatenate([tiled, lagged_power[:, :, None] / self.scale], axis=2).astype(np.float32)

    def __call__(self, features: np.ndarray, power_memory: np.ndarray) -> np.ndarray:
        """Predicted aggregated power (W) for the next 8 steps, given the powers up to now (oldest first)."""
        x = self.inputs(features[None], power_memory[::-1][self.lags][None])
        return forward(np, self.weights, x)[0].astype(float) * self.scale

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, lags=self.lags, power_mean=self.scale - 1.0, **self.weights)

    @classmethod
    def load(cls, path):
        data = dict(np.load(path))
        return cls(data, data.pop("lags"), data.pop("power_mean"))


def make_dataset(forecaster: Forecaster, features: np.ndarray, power: np.ndarray):
    """Supervised pairs from a power profile aligned with weather features: (x, scaled next 8 powers)."""
    now = np.arange(forecaster.lags.max(), len(power) - HORIZON)
    x = forecaster.inputs(features[now], power[now[:, None] - forecaster.lags])
    y = power[now[:, None] + 1 + np.arange(HORIZON)] / forecaster.scale
    return x, y.astype(np.float32)


def mape(forecaster: Forecaster, x: np.ndarray, y: np.ndarray) -> float:
    """Mean absolute percentage error (%) over all horizons."""
    return float(100 * np.mean(np.abs(forward(np, forecaster.weights, x) - y) / y))


def _keras_init(rng: torch.Generator) -> dict[str, torch.Tensor]:
    """Keras default initialisation: Glorot-uniform kernels, orthogonal recurrent, forget bias 1."""

    def glorot(n_in, n_out):
        limit = (6 / (n_in + n_out)) ** 0.5
        return (torch.rand(n_in, n_out, generator=rng) * 2 - 1) * limit

    w = {}
    for name, n_in, units in LAYERS:
        w[f"{name}_kernel"] = glorot(n_in, 4 * units)
        q, _ = torch.linalg.qr(torch.randn(4 * units, units, generator=rng))
        w[f"{name}_recurrent_kernel"] = q.T.contiguous()
        w[f"{name}_bias"] = torch.zeros(4 * units)
        w[f"{name}_bias"][units : 2 * units] = 1
    for name, n_in, n_out in DENSE:
        w[f"{name}_kernel"] = glorot(n_in, n_out)
        w[f"{name}_bias"] = torch.zeros(n_out)
    return w


def train_forecaster(
    features: np.ndarray,
    power: np.ndarray,
    lags=None,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 32,
    seed: int = 0,
    log=print,
) -> tuple[Forecaster, dict]:
    """Fit a forecaster on a scenario-1 power profile (W) and its aligned weather features.

    Chronological split: last 20 % for testing, then last 17 % of the rest for early stopping, which
    leaves the 546 training batches per epoch recorded in the 2019 optimiser states.
    """
    rng = torch.Generator().manual_seed(seed)
    forecaster = Forecaster({}, select_lags(power) if lags is None else lags, power.mean())
    x, y = (torch.from_numpy(a) for a in make_dataset(forecaster, features, power))
    n_test = int(0.2 * len(x))
    n_val = int(0.17 * (len(x) - n_test))
    n_train = len(x) - n_test - n_val
    val, test = slice(n_train, n_train + n_val), slice(n_train + n_val, None)

    w = {k: v.requires_grad_() for k, v in _keras_init(rng).items()}
    optimiser = torch.optim.Adam(w.values(), lr=1e-3, eps=1e-7)
    best_loss, best_w, stale = np.inf, None, 0
    for epoch in range(1, max_epochs + 1):
        for batch in torch.randperm(n_train, generator=rng).split(batch_size):
            optimiser.zero_grad()
            torch.mean((forward(torch, w, x[batch]) - y[batch]) ** 2).backward()
            optimiser.step()
        with torch.no_grad():
            val_loss = torch.mean((forward(torch, w, x[val]) - y[val]) ** 2).item()
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            best_w = {k: v.detach().clone() for k, v in w.items()}
        else:
            stale += 1
        log(f"epoch {epoch:3d}  val mse {val_loss:.5f}  best {best_loss:.5f}")
        if stale >= patience:
            break

    forecaster.weights = {k: v.numpy() for k, v in best_w.items()}
    stats = {
        "epochs": epoch,
        "lags": forecaster.lags.tolist(),
        "val_mape": mape(forecaster, x[val].numpy(), y[val].numpy()),
        "test_mape": mape(forecaster, x[test].numpy(), y[test].numpy()),
    }
    return forecaster, stats
