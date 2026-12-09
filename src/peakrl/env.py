"""Gymnasium environment: a cluster of electrically heated/cooled houses (section IV of the paper).

This is a port of ``gym_tcl/envs/real_building_cc.py`` (``Building-v1``) from the original 2019
code. The physics retains the quirks listed in the README. Archived agents use the legacy
reward and observations; new runs use a squared comfort penalty and normalized forecasts.
Two changes speed up the simulator:

* the 1000 explicit Euler sub-steps per house are evaluated in closed form (the sub-step is a
  linear map with constant coefficients), which is ~1000x faster and equal to round-off;
* weather and habits are indexed arrays instead of per-step pandas look-ups.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from .forecaster import POWER_MEMORY, HORIZON

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

STEP_SECONDS = 900  # 15 min control step
STEPS_PER_DAY = 96
TEMPERATURE_SCALE = 50.0  # observations are temperatures / 50

# First time step of each split (weather records are stamped hh:14, hh:29, hh:44, hh:59).
# Training loops over 2015-04-01 .. 2015-12-31; tests start on 2016-04-01.
SPLITS = {"train": ("2015-04-01 00:14:00", "2015-12-31 23:59:00"), "test": ("2016-04-01 00:14:00", None)}
SPLITS["validation"] = ("2016-03-01 00:14:00", "2016-03-31 23:59:00")
SPLITS["holdout"] = ("2016-12-01 00:14:00", "2016-12-24 23:59:00")
TEST_STEPS = 244 * STEPS_PER_DAY  # April 1st to November 30th 2016, the paper's test period


@dataclass(frozen=True)
class HouseParams:
    """One-room house. Defaults are the values used for the paper."""

    length: float = 10.0  # m
    width: float = 10.0  # m
    height: float = 3.5  # m
    wall_thickness: float = 0.3  # m
    air_density: float = 1.2  # kg/m3
    wall_density: float = 750.0  # kg/m3
    air_cp: float = 1000.0  # J/kg/K
    wall_cp: float = 2500.0  # J/kg/K
    wall_conductivity: float = 0.16  # W/m/K
    wall_initial_temperature: float = 13.0  # degC
    hvac_power: float = 13000.0  # W, maximum heating or cooling power
    hvac_share: float = 0.70  # share of the house consumption due to the HVAC
    comfort_band: float = 1.0  # degC, width of the tolerance interval around the set-point
    n_substeps: int = 1000  # Euler sub-steps per control step


@cache
def load_weather(split: str) -> dict[str, np.ndarray]:
    """Montreal weather for one split: outdoor temperature (degC) and raw forecaster features."""
    df = pd.read_csv(DATA_DIR / "weather_montreal.csv.gz", parse_dates=["timestamp"])
    start, end = SPLITS[split]
    df = df[(df.timestamp >= start) & (df.timestamp <= (end or df.timestamp.max()))]
    return {
        "timestamp": df.timestamp.to_numpy(),
        "temperature": ((df.temp_f - 32) * 5 / 9).to_numpy(float),
        # Features fed (unscaled, as in the original) to the LSTM forecaster:
        # Temp (degF), dew point (degF), relative humidity (%), hour of day, quarter-hour of day (1..96).
        "features": np.column_stack(
            [df.temp_f, df.dew_point_f, df.rel_humidity, df.timestamp.dt.hour, df.timestamp.dt.hour * 4 + df.timestamp.dt.minute // 15 + 1]
        ).astype(float),
    }


@cache
def load_habits() -> dict[str, np.ndarray]:
    """Daily occupant profiles (96 quarter-hours x 2 profiles): set-point and non-HVAC load factor."""
    df = pd.read_csv(DATA_DIR / "user_habits.csv")
    return {
        "setpoint": df[["setpoint_1", "setpoint_2"]].to_numpy(float),
        "load": df[["load_1", "load_2"]].to_numpy(float),
    }


class TCLClusterEnv(gym.Env):
    """A single agent sets the heating (+) / cooling (-) power of every house, every 15 minutes.

    Observation: ``[T_1/50, .., T_n/50, T_out/50, P_total/P_max, P_hvac/P_max]`` plus, when a
    ``forecaster`` is given, a peak margin and peak time (scenario 3) or eight scaled powers (4).
    Optional thermal history adds previous signed actions, previous indoor temperatures and
    a daily sine/cosine clock before the forecast features.
    Action: one value in [-1, 1] per house, the fraction of ``hvac_power`` used.
    The environment never terminates; in training the calendar loops over the 2015 split.
    """

    def __init__(
        self,
        n_houses: int = 4,
        split: str = "train",
        power_penalty: float = 0.0,
        peak_threshold: float = np.inf,
        forecaster=None,
        initial_power=None,
        params: HouseParams = HouseParams(),
        noise_std: float = 250.0,
        whole_forecast: bool = False,
        reward_mode: str = "quadratic",
        forecast_peak_time: bool = True,
        temperature_mse_weight: float = 0.2,
        outside_mse_weight: float = 4.0,
        room_temperature_center: float = 0.0,
        room_temperature_scale: float = TEMPERATURE_SCALE,
        observe_actions: bool = False,
        observe_history: bool = False,
    ):
        """
        power_penalty:  weight of the power term of the reward (0: scenario 1, 1: scenarios 2 and 3).
        peak_threshold: aggregated power (W) above which the cluster is in a peak period.
        forecaster:     callable ``(features[5], power_history[POWER_MEMORY]) -> 8 predicted powers``.
        initial_power:  the POWER_MEMORY aggregated powers assumed to precede the first step.
        noise_std:      std (W) of the Gaussian noise on each house's non-HVAC consumption.
        """
        self.n, self.p, self.split = n_houses, params, split
        self.power_penalty, self.peak_threshold = power_penalty, peak_threshold
        self.forecaster, self.noise_std = forecaster, noise_std
        self.whole_forecast = whole_forecast
        if reward_mode not in ("quadratic", "legacy"):
            raise ValueError(f"Unknown reward mode: {reward_mode}")
        self.reward_mode, self.forecast_peak_time = reward_mode, forecast_peak_time
        self.temperature_mse_weight = temperature_mse_weight
        self.outside_mse_weight = outside_mse_weight
        if room_temperature_scale <= 0:
            raise ValueError("room_temperature_scale must be positive")
        self.room_temperature_center, self.room_temperature_scale = room_temperature_center, room_temperature_scale
        self.observe_history = observe_history
        self.observe_actions = observe_actions or observe_history
        self.weather, habits = load_weather(split), load_habits()
        self.n_steps = len(self.weather["temperature"])

        # Heterogeneity: the first half of the houses follow habit profile 1, the others profile 2.
        profile = np.array([0 if i < n_houses / 2 else 1 for i in range(n_houses)])
        self.setpoints = habits["setpoint"][:, profile]
        self.base_load = habits["load"][:, profile] * (params.hvac_power / params.hvac_share - params.hvac_power)
        self.max_power = (params.hvac_power * 0.3 / 0.7 + 250 + params.hvac_power) * n_houses

        if initial_power is None:
            initial_power = np.full(POWER_MEMORY, n_houses * params.hvac_power / 2)
        self.initial_power = np.asarray(initial_power, float)
        assert self.initial_power.shape == (POWER_MEMORY,)

        p = params
        air_volume = (p.length - p.wall_thickness) * (p.width - p.wall_thickness) * (p.height - p.wall_thickness)
        air_capacity = p.air_density * air_volume * p.air_cp
        wall_capacity = p.wall_density * (p.length * p.width * p.height - air_volume) * p.wall_cp
        envelope_area = p.length * p.height * 4 + p.length * p.width
        # Kept as in the original code (see README): it is the inverse of the physical resistance.
        envelope_resistance = envelope_area / (p.wall_conductivity * p.wall_thickness)
        dt = STEP_SECONDS / p.n_substeps
        self._k_envelope = dt / (air_capacity * envelope_resistance)
        self._k_air = dt / air_capacity
        self._k_wall = dt / wall_capacity

        forecast_dim = HORIZON if whole_forecast else 1 + int(forecast_peak_time)
        obs_dim = (n_houses + 3 + n_houses * self.observe_actions + (n_houses + 2) * observe_history
                   + forecast_dim * (forecaster is not None))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n_houses,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.room = self.setpoints[0].copy()
        self.wall = np.full(self.n, self.p.wall_initial_temperature)
        self.power_memory = self.initial_power.copy()
        obs = np.concatenate([(self.room - self.room_temperature_center) / self.room_temperature_scale,
                              [-1.2 / TEMPERATURE_SCALE, 0, 0]])
        if self.observe_actions:
            obs = np.concatenate([obs, np.zeros(self.n)])
        if self.observe_history:
            obs = np.concatenate([obs, self._history_observation(self.room, 0)])
        if self.forecaster is not None:
            # Use the same causal history/feature construction at reset and after every step.
            if self.reward_mode == "legacy":
                obs = np.concatenate([obs, np.zeros(self.observation_space.shape[0] - obs.size)])
            else:
                obs = np.concatenate([obs, self._forecast_observation(0)])
        return obs.astype(np.float32), {}

    def _history_observation(self, previous_room, quarter):
        angle = 2 * np.pi * quarter / STEPS_PER_DAY
        return np.concatenate([(previous_room - self.room_temperature_center) / self.room_temperature_scale,
                               [np.sin(angle), np.cos(angle)]])

    def _forecast_observation(self, t):
        forecast = np.asarray(self.forecaster(self.weather["features"][t], self.power_memory), float)
        if forecast.shape != (HORIZON,) or not np.isfinite(forecast).all():
            raise ValueError("Forecaster must return eight finite powers in W")
        self.current_forecast = forecast
        if self.whole_forecast:
            return forecast / self.max_power
        summary = [(self.peak_threshold - forecast.max()) / self.max_power]
        if self.forecast_peak_time:
            divisor = 1 if self.reward_mode == "legacy" else HORIZON - 1
            summary.append(float(np.argmax(forecast)) / divisor)
        return np.asarray(summary)

    def step(self, action):
        action = np.asarray(action, float)
        quarter = self.t % STEPS_PER_DAY
        outdoor = self.weather["temperature"][self.t]
        setpoints = self.setpoints[quarter]
        other_power = self.base_load[quarter] + self.np_random.normal(0, self.noise_std, self.n)

        previous_room = self.room.copy() if self.observe_history else None
        self.room, self.wall = self._thermal_step(self.room, self.wall, outdoor, action * self.p.hvac_power)
        hvac_power = np.abs(action).sum() * self.p.hvac_power
        total_power = hvac_power + other_power.sum()
        self.power_memory = np.append(self.power_memory[1:], total_power)

        obs = np.concatenate(
            [(self.room - self.room_temperature_center) / self.room_temperature_scale,
             [outdoor / TEMPERATURE_SCALE, total_power / self.max_power, hvac_power / self.max_power]]
        )
        if self.observe_actions:
            obs = np.concatenate([obs, action])
        if self.observe_history:
            obs = np.concatenate([obs, self._history_observation(previous_room, (self.t + 1) % STEPS_PER_DAY)])
        if self.forecaster is not None:
            obs = np.concatenate([obs, self._forecast_observation(self.t)])

        info = {
            "timestamp": self.weather["timestamp"][self.t],
            "temperatures": self.room.copy(),
            "outdoor_temperature": outdoor,
            "total_power": total_power,
            "hvac_power": hvac_power,
            "actions": action.copy(),
            "observation": obs.astype(np.float32),
        }
        if self.forecaster is not None:
            info["forecast"] = self.current_forecast.copy()
        reward = self._reward(self.room, setpoints, total_power)
        info["reward"] = reward

        self.t += 1
        truncated = False
        if self.t == self.n_steps:
            if self.split == "train":
                self.t = 0  # loop over the training year; temperatures carry over
            else:
                truncated = True
        return info["observation"], reward, False, truncated, info

    def _reward(self, room, setpoints, total_power):
        """Soft in-band squared error plus a strong, smooth squared hinge outside comfort."""
        half_band = self.p.comfort_band / 2
        error = np.abs(room - setpoints)
        outside = np.maximum(error - half_band, 0)
        if self.reward_mode == "legacy":
            r_temperature = np.exp(-0.5 * error**2).sum() - 0.1 * outside.sum()
        else:
            r_temperature = (1.0 - self.temperature_mse_weight * error**2 - self.outside_mse_weight * outside**2).sum()
        peak_factor = 1.0 if total_power >= self.peak_threshold else 0.7
        r_power = -peak_factor * total_power * 5 * 10e-6  # sic: 5e-5, not the 5e-6 of the paper
        return float((r_temperature + self.power_penalty * r_power) / self.n)

    def _convection(self, fluid, wall):
        """Conductance (W/K) of turbulent natural convection along the four vertical walls."""
        p = self.p
        grashof = 9.81 * np.abs(wall - fluid) * p.height**3 / ((fluid + 273.15) * 1.0e-10)
        nusselt = 0.13 * (grashof * 0.71) ** (1 / 3)
        return nusselt * 0.023 / p.height * (p.height * p.length * 4)

    def _thermal_step(self, room, wall, outdoor, heat):
        """Advance room and wall temperatures by one control step (eq. 7-8, ``n_substeps`` Euler steps).

        The convection coefficients are frozen during the control step, so one Euler sub-step is the
        affine map x -> A x + b on x = (T_room, T_wall); its n-th iterate is a matrix power.
        """
        inside, outside = self._convection(room, wall), self._convection(outdoor, wall)
        a = inside * self._k_air  # wall -> room air
        b = inside * self._k_wall  # room air -> wall
        c = outside * self._k_wall  # outdoor air -> wall
        m = np.zeros((self.n, 3, 3))
        m[:, 0, 0] = 1 - self._k_envelope - a
        m[:, 0, 1] = a
        m[:, 0, 2] = self._k_envelope * outdoor + heat * self._k_air
        m[:, 1, 0] = b
        m[:, 1, 1] = 1 - b - c
        m[:, 1, 2] = c * outdoor
        m[:, 2, 2] = 1
        m = np.linalg.matrix_power(m, self.p.n_substeps)
        return m[:, 0, 0] * room + m[:, 0, 1] * wall + m[:, 0, 2], m[:, 1, 0] * room + m[:, 1, 1] * wall + m[:, 1, 2]
