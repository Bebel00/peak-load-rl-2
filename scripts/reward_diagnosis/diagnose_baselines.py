"""Replay saved policies and a privileged-state thermostat; no agent training."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
from peakrl.agents import load_policy, rollout
from peakrl.env import TCLClusterEnv, TEST_STEPS
from peakrl.experiment import make_env
from peakrl.report import metrics

if __name__ == "__main__":
    root = (Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
    repo = root.parents[1]
    pilot = repo / "runs/comfort_mse"
    rows = []
    for seed in (0, 1):
        for name, run in [("Gaussian", repo / f"previous_run_results/scenario3_improved/seed{seed}"),
                          ("initial_MSE", pilot / f"seed{seed}")]:
            for split in ("validation", "test"):
                for deterministic in (False, True):
                    env = make_env(run, 4, 1, split)
                    steps = env.n_steps if split == "validation" else TEST_STEPS
                    if split == "test" and not deterministic:
                        source = pilot / (f"legacy_control/seed{seed}" if name == "Gaussian" else f"seed{seed}")
                        trajectory = dict(np.load(source / "results/trajectory_4h_s1.npz"))
                    else:
                        trajectory = rollout(env, load_policy(run / "agents/4h_s1.npz", seed, deterministic), steps, seed)
                    label = f"{name}_seed{seed}_{split}_{'mean' if deterministic else 'sampled'}"
                    np.savez_compressed(root / f"{label}.npz", **trajectory)
                    row = {"controller": name, "seed": seed, "split": split,
                           "action_mode": "mean" if deterministic else "sampled", **metrics(trajectory, np.inf)}
                    rows.append(row)
                    print({k: row[k] for k in ("controller", "seed", "split", "action_mode", "comfort_pct", "temp_rmse_c", "std_temp")}, flush=True)
    for split in ("validation", "test"):
        env = TCLClusterEnv(4, split=split)
        def thermostat(obs):
            outdoor = env.weather["temperature"][env.t]
            zero, _ = env._thermal_step(env.room, env.wall, outdoor, np.zeros(4))
            full, _ = env._thermal_step(env.room, env.wall, outdoor, np.full(4, env.p.hvac_power))
            return np.clip((21.0 - zero) / (full - zero), -1, 1)
        trajectory = rollout(env, thermostat, env.n_steps if split == "validation" else TEST_STEPS, 0)
        np.savez_compressed(root / f"oracle_{split}.npz", **trajectory)
        row = {"controller": "oracle_wall_state", "seed": 0, "split": split,
               "action_mode": "mean", **metrics(trajectory, np.inf)}
        rows.append(row)
        print({k: row[k] for k in ("controller", "split", "comfort_pct", "temp_rmse_c", "min_temp_c", "max_temp_c")}, flush=True)
    pd.DataFrame(rows).to_csv(root / "baseline_diagnostics.csv", index=False)
