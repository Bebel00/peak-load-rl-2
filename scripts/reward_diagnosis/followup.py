"""Expand only after validation, retaining every completed policy and evaluation."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from peakrl import experiment
from peakrl.agents import load_policy, rollout
from peakrl.cli import _parallel
from peakrl.env import load_weather, TEST_STEPS
from peakrl.forecaster import Forecaster, HORIZON, make_dataset, mape
from peakrl.report import metrics
from peakrl.trpo import network

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "runs/comfort_validated"


def ensure_forecaster(run, n, seed):
    target = run / "forecasters" / f"{n}h.npz"
    if target.exists():
        return f"existing forecaster {seed}/{n}h"
    power = experiment.load_profile(run, n)
    checks = []
    for family in ("previous_run_results/scenario3_improved", "pretrained", "runs/comfort_mse"):
        source = REPO / family / f"seed{seed}/forecasters/{n}h.npz"
        if not source.exists():
            continue
        f = Forecaster.load(source)
        x, y = make_dataset(f, load_weather("train")["features"], power)
        ntest = int(.2 * len(x)); nval = int(.17 * (len(x) - ntest))
        val = slice(len(x) - ntest - nval, len(x) - ntest)
        now = np.arange(f.lags.max(), len(power) - HORIZON)
        error = mape(f, x[val], y[val])
        persistence = float(100 * np.mean(np.abs(power[now[val], None] / f.scale - y[val]) / y[val]))
        checks.append(dict(source=str(source), val_mape=error, persistence_val_mape=persistence))
        if error <= 7.5 and error < persistence:
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, target)
            stats = dict(epochs=None, lags=f.lags.tolist(), val_mape=error,
                         test_mape=mape(f, x[-ntest:], y[-ntest:]), reused_from=str(source),
                         selection="2015 validation MAPE <= 7.5% and better than persistence", checks=checks)
            target.with_suffix(".json").write_text(json.dumps(stats, indent=2))
            return f"reused forecaster {seed}/{n}h, validation MAPE {error:.2f}%"
    message = experiment.forecast(run, n, seed)
    path = target.with_suffix(".json")
    stats = json.loads(path.read_text()); stats["reuse_checks"] = checks
    path.write_text(json.dumps(stats, indent=2))
    return message


def evaluate_case(run, n, s, seed, split, mode):
    out = run / "evaluation" / split / mode
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"trajectory_{n}h_s{s}.npz"
    if path.exists():
        return str(path)
    env = experiment.make_env(run, n, s, split)
    count = TEST_STEPS if split == "test" else env.n_steps
    trajectory = rollout(env, load_policy(experiment.agent_path(run, n, s), seed, mode == "mean"), count, seed)
    np.savez_compressed(path, **trajectory)
    return f"evaluated {split}/{mode}, seed{seed}, {n}h S{s}"


def thermostat_case(run, n, seed, split):
    path = run / "evaluation" / split / "thermostat" / f"trajectory_{n}h.npz"
    if path.exists():
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = experiment.make_env(run, n, 1, split)
    gain = json.loads((run / "config.json").read_text()).get("residual_controller_gain", .02)
    def act(obs):
        room = obs[:n] * env.room_temperature_scale + env.room_temperature_center
        return np.clip(obs[n + 3:n + 3 + n] + gain * (21 - room), -1, 1)
    count = TEST_STEPS if split == "test" else env.n_steps
    np.savez_compressed(path, **rollout(env, act, count, seed))
    return f"thermostat {split}, seed{seed}, {n}h"


def collect(cases, splits):
    rows, forecast_rows = [], []
    for run, n, seed in cases:
        cfg = json.loads((run / "config.json").read_text())
        threshold = experiment.peak_threshold(experiment.load_profile(run, n))
        for split in splits:
            for s in experiment.SCENARIOS:
                for mode in ("mean", "sampled", "thermostat"):
                    name = f"trajectory_{n}h.npz" if mode == "thermostat" else f"trajectory_{n}h_s{s}.npz"
                    path = run / "evaluation" / split / mode / name
                    if not path.exists():
                        continue
                    tr = dict(np.load(path))
                    error = np.abs(tr["temperatures"] - 21)
                    temperature = (1 - cfg["temperature_mse_weight"] * error**2
                                   - cfg["outside_mse_weight"] * np.maximum(error - .5, 0)**2).mean(1)
                    power = tr["total_power"]
                    penalty = np.where(power >= threshold, 1., .7) * power * 5e-5 / n if s > 1 else 0
                    row = dict(seed=seed, houses=n, scenario=s, split=split, action_mode=mode,
                               peak_threshold_w=threshold, mean_reward=float(np.mean(temperature - penalty)),
                               mean_house_temporal_std_c=float(np.std(tr["temperatures"], axis=0).mean()),
                               **metrics(tr, threshold))
                    if mode != "thermostat":
                        weights = dict(np.load(experiment.agent_path(run, n, s)))
                        obs = tr["observation"][::16]
                        mean = network(np, weights, "pi", obs)
                        row["mean_action_std"] = np.exp(weights["pi_logstd"]).mean()
                        if "action_skip" in weights:
                            base = obs[:, n+3:n+3+n] + cfg["residual_controller_gain"] * (21 - (obs[:, :n] * cfg["room_temperature_scale"] + cfg["room_temperature_center"]))
                            row["mean_abs_residual_action"] = np.abs(mean - base).mean()
                            row["residual_action_std"] = np.std(mean - base)
                        if s >= 3:
                            width = HORIZON if s == 4 else 1 + int(cfg.get("forecast_peak_time", True))
                            changed = obs.copy(); changed[:, -width:] = changed[::-1, -width:]
                            row["forecast_shuffle_action_change"] = np.abs(network(np, weights, "pi", changed) - mean).mean()
                            now = np.arange(0, len(power) - HORIZON, 16)
                            target = power[now[:, None] + 1 + np.arange(HORIZON)]
                            pred = tr["forecast"][now]
                            forecast_rows.append(dict(seed=seed, houses=n, scenario=s, split=split, action_mode=mode,
                                online_mape_pct=100*np.mean(np.abs(pred-target)/np.maximum(np.abs(target),1)),
                                persistence_mape_pct=100*np.mean(np.abs(power[now, None]-target)/np.maximum(np.abs(target),1)),
                                rmse_kw=np.sqrt(np.mean((pred-target)**2))/1000))
                    rows.append(row)
    df = pd.DataFrame(rows)
    for column in ("energy_kwh", "peak_energy_kwh", "excess_peak_energy_kwh"):
        base = df[df.scenario == 1].set_index(["seed", "houses", "split", "action_mode"])[column]
        denominator = np.array([base.loc[(r.seed,r.houses,r.split,r.action_mode)] for r in df.itertuples()])
        df[column + "_change_pct"] = 100 * (df[column]/np.where(denominator != 0, denominator, np.nan) - 1)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results/metrics_by_seed.csv", index=False)
    pd.DataFrame(forecast_rows).to_csv(ROOT / "results/forecast_diagnostics.csv", index=False)
    columns = ["comfort_pct", "temp_rmse_c", "std_temp", "mean_house_temporal_std_c", "mean_temp", "mean_reward",
               "energy_kwh", "peak_energy_kwh", "energy_kwh_change_pct", "peak_energy_kwh_change_pct"]
    df.groupby(["split","action_mode","houses","scenario"])[columns].agg(["mean","std"]).to_csv(ROOT / "results/metrics_summary.csv")
    return df


def validate(df, cases, stage):
    decisions = []
    for run, n, seed in cases:
        val = df[(df.seed == seed) & (df.houses == n) & (df.split == "validation")]
        mean = val[val.action_mode == "mean"]
        sampled = val[val.action_mode == "sampled"]
        passed = bool(len(mean) and (mean.comfort_pct >= 80).all() and (mean.temp_rmse_c <= .5).all()
                      and (abs(mean.mean_temp - 21) <= .2).all() and (sampled.comfort_pct >= 60).all())
        decisions.append(dict(seed=seed, houses=n, passed=passed,
                              worst_mean_comfort_pct=float(mean.comfort_pct.min()),
                              worst_mean_rmse_c=float(mean.temp_rmse_c.max())))
    result = dict(stage=stage, decisions=decisions, passed=all(r["passed"] for r in decisions))
    (ROOT / f"{stage}_gate.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result["passed"]


def evaluations(cases, splits):
    tasks = [(run,n,s,seed,split,mode) for run,n,seed in cases for split in splits
             for s in experiment.SCENARIOS if experiment.agent_path(run,n,s).exists() for mode in ("mean","sampled")]
    _parallel(4, evaluate_case, tasks)
    _parallel(4, thermostat_case, [(run,n,seed,split) for run,n,seed in cases for split in splits])


def train(cases, scenarios):
    tasks = [(run,n,s,1_000_000,seed) for run,n,seed in cases for s in scenarios
             if not experiment.agent_path(run,n,s).exists()]
    if tasks:
        _parallel(6, experiment.train, tasks)


def main():
    selection = json.loads((REPO / "runs/reward_diagnosis/selection.json").read_text())
    name = selection["selected"]
    if name is None:
        raise RuntimeError("No calibration passed; broad expansion remains stopped")
    source = REPO / "runs/reward_diagnosis" / name
    config = json.loads((source / "seed0/config.json").read_text())
    ROOT.mkdir(exist_ok=True)
    plan = dict(seeds=[0,1,2,3], houses=[1,2,4,6], scenarios=[1,2,3,4], timesteps=1_000_000,
                selected=name, method="bounded residual TRPO around integral thermostat", config=config)
    manifest = ROOT / "experiment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError("Frozen experiment configuration changed")
    manifest.write_text(json.dumps(plan, indent=2))
    for seed in range(4):
        run = ROOT / f"seed{seed}"
        run.mkdir(exist_ok=True)
        path = run / "config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError("Run configuration changed")
        path.write_text(json.dumps(config, indent=2))
        if seed < 2:
            for folder, pattern in (("agents", "4h_s1.*"), ("profiles", "4h*"), ("training_diagnostics", "4h_s1.csv")):
                for src in (source / f"seed{seed}" / folder).glob(pattern):
                    dest = run / folder / src.name
                    dest.parent.mkdir(exist_ok=True)
                    if not dest.exists():
                        shutil.copyfile(src, dest)
            for mode in ("mean", "sampled"):
                src = source / f"seed{seed}/validation/validation_{mode}.npz"
                dest = run / f"evaluation/validation/{mode}/trajectory_4h_s1.npz"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copyfile(src, dest)
    pilot = [(ROOT/f"seed{seed}",4,seed) for seed in (0,1)]
    _parallel(2, ensure_forecaster, pilot)
    train(pilot, [2,3,4])
    evaluations(pilot, ["validation"])
    df = collect(pilot,["validation"])
    if not validate(df, pilot, "pilot"):
        (ROOT / "STOPPED.txt").write_text("Pilot comfort gate failed. No additional houses or seeds were trained.\n")
        evaluations(pilot,["test","holdout"])
        collect(pilot,["validation","test","holdout"])
        return
    gains = []
    for s in (2,3,4):
        learned = df[(df.scenario == s) & (df.action_mode == "mean")].set_index("seed")
        basic = df[(df.scenario == s) & (df.action_mode == "thermostat")].set_index("seed")
        gain = learned.mean_reward - basic.mean_reward
        gains.append(dict(scenario=s, reward_gain_by_seed=gain.to_dict(),
                          passed=bool((gain > .0001).all() and (learned.comfort_pct >= 95).all())))
    (ROOT / "learning_value_gate.json").write_text(json.dumps(gains, indent=2))
    if not any(g["passed"] for g in gains):
        (ROOT / "STOPPED.txt").write_text("No power-penalized scenario beats the untrained thermostat reward in both seeds with >=95% comfort. Wider expansion is not justified.\n")
        evaluations(pilot,["test","holdout"])
        collect(pilot,["validation","test","holdout"])
        return
    more = [(ROOT/f"seed{seed}",n,seed) for seed in (0,1) for n in (1,2,6)]
    train(more,[1])
    evaluations(more,["validation"])
    cases = pilot + more
    if not validate(collect(cases,["validation"]), more, "other_baselines"):
        (ROOT / "STOPPED.txt").write_text("Other house sizes failed S1 validation. No extra-seed expansion.\n")
        return
    _parallel(6, ensure_forecaster, more)
    train(more,[2,3,4])
    evaluations(more,["validation"])
    if not validate(collect(cases,["validation"]), more, "other_scenarios"):
        (ROOT / "STOPPED.txt").write_text("Other scenarios failed validation. No extra-seed expansion.\n")
        return
    extra = [(ROOT/f"seed{seed}",n,seed) for seed in (2,3) for n in (1,2,4,6)]
    train(extra,[1])
    evaluations(extra,["validation"])
    cases += extra
    if not validate(collect(cases,["validation"]), extra, "extra_baselines"):
        (ROOT / "STOPPED.txt").write_text("Extra seeds failed S1 validation. No extra scenario expansion.\n")
        return
    _parallel(6, ensure_forecaster, extra)
    train(extra,[2,3,4])
    evaluations(extra,["validation"])
    validate(collect(cases,["validation"]), extra, "extra_scenarios")
    evaluations(cases,["test","holdout"])
    collect(cases,["validation","test","holdout"])
    (ROOT / "COMPLETE.txt").write_text("All planned training and evaluations complete.\n")


if __name__ == "__main__":
    main()
