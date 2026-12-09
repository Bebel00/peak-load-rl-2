"""Controlled S1 calibration; select on March 2016, not the April-November benchmark."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import json
from pathlib import Path
import numpy as np
import pandas as pd
from peakrl import experiment
from peakrl.agents import load_policy, rollout
from peakrl.cli import _parallel
from peakrl.report import metrics
from peakrl.trpo import network

VARIANTS = {"scale_only": (0.2, .01), "edge_and_scale": (1.0, .01),
            "edge_and_small_scale": (1.0, .001), "centered_scale": (1.0, .01),
            "centered_small_scale": (1.0, .001)}
VARIANTS.update(history_only=(1.0, .001), pi_residual=(1.0, .001), pi_residual_more_noise=(1.0, .001))
VARIANTS.update(pi_residual_bounded=(1.0, .001))


def evaluate_candidate(run, seed):
    config = json.loads((run / "config.json").read_text())
    rows = []
    archive = Path(__file__).resolve().parents[2] / f"previous_run_results/scenario3_improved/seed{seed}"
    threshold = experiment.peak_threshold(experiment.load_profile(archive, 4))
    for split in ("train", "validation"):
        for deterministic in (False, True):
            env = experiment.make_env(run, 4, 1, split)
            if split == "train" and not deterministic:
                trajectory = dict(np.load(run / "profiles/4h_trajectory.npz"))
            else:
                trajectory = rollout(env, load_policy(run / "agents/4h_s1.npz", seed, deterministic), env.n_steps, seed)
            name = f"{split}_{'mean' if deterministic else 'sampled'}"
            (run / "validation").mkdir(exist_ok=True)
            np.savez_compressed(run / "validation" / f"{name}.npz", **trajectory)
            row = {"variant": run.parent.name, "seed": seed, "split": split,
                   "action_mode": "mean" if deterministic else "sampled", "mean_reward":float(trajectory["reward"].mean()),
                   **metrics(trajectory, threshold)}
            if not deterministic:
                w = dict(np.load(run / "agents/4h_s1.npz"))
                room = (trajectory["temperatures"] - env.room_temperature_center) / env.room_temperature_scale
                x = np.column_stack([room, trajectory["outdoor_temperature"] / 50,
                                     trajectory["total_power"] / env.max_power, trajectory["hvac_power"] / env.max_power]).astype(np.float32)
                if config.get("observe_actions", False):
                    x = np.column_stack([x, trajectory["actions"]]).astype(np.float32)
                prediction = network(np, w, "vf", x)[:, 0]
                reward = (trajectory["reward"] - config.get("training_reward_offset",0)) * config["training_reward_scale"]
                returns = np.empty(len(reward)); value = 0.
                for i in range(len(reward) - 1, -1, -1):
                    value = reward[i] + .99 * value; returns[i] = value
                target = returns[1:-1000]; prediction = prediction[:-1001]
                residual = prediction - target
                row.update(value_bias=residual.mean(), value_rmse=np.sqrt(np.mean(residual**2)),
                           value_explained_variance=1 - np.var(residual) / max(np.var(target), 1e-12),
                           predicted_value_std=np.std(prediction), observed_return_std=np.std(target))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(run / "validation/metrics.csv", index=False)
    return df[df.split == "validation"][["variant", "seed", "action_mode", "comfort_pct", "temp_rmse_c"]].to_string(index=False)


if __name__ == "__main__":
    root = (Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
    repo = root.parents[1]
    base = json.loads((repo / "runs/comfort_mse/seed0/config.json").read_text())
    tasks = []
    for name, (weight, scale) in VARIANTS.items():
        for seed in (0, 1):
            run = root / name / f"seed{seed}"
            run.mkdir(parents=True, exist_ok=True)
            config = {**base, "temperature_mse_weight": weight, "training_reward_scale": scale}
            if name.startswith("centered"):
                config.update(room_temperature_center=21.0, room_temperature_scale=5.0)
            if name.startswith("history") or name.startswith("pi_residual"):
                config.update(room_temperature_center=21.0, room_temperature_scale=5.0, observe_actions=True)
            if name.startswith("pi_residual"):
                config.update(residual_controller_gain=.02,
                              initial_action_std=.02 if name.endswith("more_noise") else .005)
            if name.endswith("bounded"):
                config.update(residual_action_limit=.004)
            path = run / "config.json"
            if path.exists() and json.loads(path.read_text()) != config:
                raise ValueError("Calibration settings changed")
            path.write_text(json.dumps(config, indent=2))
            if not experiment.agent_path(run, 4, 1).exists():
                tasks.append((run, 4, 1, 1_000_000, seed))
    if tasks:
        _parallel(6, experiment.train, tasks)
    cases = [(root / name / f"seed{seed}", seed) for name in VARIANTS for seed in (0, 1)]
    missing = [(run, seed) for run, seed in cases if not (run / "validation/metrics.csv").exists()]
    if missing:
        _parallel(3, evaluate_candidate, missing)
    df = pd.concat([pd.read_csv(run / "validation/metrics.csv") for run, seed in cases], ignore_index=True)
    df.to_csv(root / "calibration_metrics.csv", index=False)
    decisions = []
    for name in VARIANTS:
        val = df[(df.variant == name) & (df.split == "validation")]
        mean = val[val.action_mode == "mean"]
        sampled = val[val.action_mode == "sampled"]
        passed = bool((mean.comfort_pct >= 80).all() and (mean.temp_rmse_c <= .5).all()
                      and (abs(mean.mean_temp - 21) <= .2).all() and (sampled.comfort_pct >= 60).all())
        decisions.append({"variant": name, "passed": passed, "minimum_mean_comfort_pct": float(mean.comfort_pct.min()),
                          "mean_validation_rmse_c": float(mean.temp_rmse_c.mean())})
    selected = sorted([d for d in decisions if d["passed"]],
                      key=lambda d: (-d["minimum_mean_comfort_pct"], d["mean_validation_rmse_c"]))
    result = {"selection_split": "March 2016", "decisions": decisions,
              "selected": selected[0]["variant"] if selected else None,
              "holdout": "December 2016 remains unused"}
    (root / "selection.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
