"""Evaluate frozen diagnostic candidates without fitting or changing any model."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import followup
from peakrl import experiment
from peakrl.agents import load_policy, rollout
from peakrl.cli import _parallel
from peakrl.report import metrics

HERE = (Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
REPO = HERE.parents[1]


def original_holdout(name, run, seed, mode):
    path = HERE / f"{name}_seed{seed}_holdout_{mode}.npz"
    if not path.exists():
        env = experiment.make_env(run, 4, 1, "holdout")
        tr = rollout(env, load_policy(experiment.agent_path(run, 4, 1), seed, mode == "mean"), env.n_steps, seed)
        np.savez_compressed(path, **tr)
    return str(path)


def evaluate(run, n, s, seed, split, mode):
    if run.parent.name == "comfort_residual":
        import frozen_thermal
        frozen_thermal.configure(seed)
        return frozen_thermal.evaluate_case(run, n, s, seed, split, mode)
    return followup.evaluate_case(run, n, s, seed, split, mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("studies", nargs="+")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    manifest = HERE / "frozen_final_evaluation.json"
    models = []
    cases_by_study = {}
    for study in args.studies:
        root = REPO / "runs" / study
        cases = [(root / f"seed{seed}", 4, seed) for seed in (0, 1)]
        cases_by_study[study] = cases
        for run, n, seed in cases:
            for s in experiment.SCENARIOS:
                path = experiment.agent_path(run, n, s)
                if path.exists():
                    models.append(dict(path=str(path.relative_to(REPO)), seed=seed, scenario=s,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        config_sha256=hashlib.sha256((run / "config.json").read_bytes()).hexdigest()))
    originals = [(name, REPO / family / f"seed{seed}", seed, mode)
                 for name,family in [("Gaussian","previous_run_results/scenario3_improved"),
                                     ("initial_MSE","runs/comfort_mse")]
                 for seed in (0,1) for mode in ("mean","sampled")]
    for name,run,seed,mode in originals:
        if mode != "mean":continue
        path=experiment.agent_path(run,4,1)
        models.append(dict(path=str(path.relative_to(REPO)),seed=seed,scenario=1,
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(),control=name))
    record = dict(models=models, selection="March validation only; all candidates frozen before December evaluation",
                  periods=["validation", "test", "holdout"], further_training=False,
                  test="April–November 2016 exploratory", holdout="December 1–24 2016 final check")
    if manifest.exists() and json.loads(manifest.read_text()) != record:
        raise ValueError("The final candidate set has changed")
    manifest.write_text(json.dumps(record, indent=2))
    _parallel(args.jobs, original_holdout, originals)
    baseline_rows=[]
    for name,run,seed,mode in originals:
        tr=dict(np.load(HERE/f"{name}_seed{seed}_holdout_{mode}.npz"))
        threshold=experiment.peak_threshold(experiment.load_profile(run,4))
        baseline_rows.append(dict(controller=name,seed=seed,split="holdout",action_mode=mode,
            mean_house_temporal_std_c=float(tr["temperatures"].std(axis=0).mean()),
            peak_threshold_w=threshold,**metrics(tr,threshold)))
    pd.DataFrame(baseline_rows).to_csv(HERE/"original_holdout_metrics.csv",index=False)
    for study, cases in cases_by_study.items():
        followup.ROOT = REPO / "runs" / study
        tasks = [(run,n,s,seed,split,mode) for run,n,seed in cases
                 for split in ("test","holdout") for s in experiment.SCENARIOS
                 if experiment.agent_path(run,n,s).exists() for mode in ("mean","sampled")]
        _parallel(args.jobs, evaluate, tasks)
        _parallel(args.jobs, followup.thermostat_case,
                  [(run,n,seed,split) for run,n,seed in cases for split in ("test","holdout")])
        if study == "comfort_residual":
            import frozen_thermal
            frozen_thermal.configure(0)
        followup.collect(cases, ["validation","test","holdout"])
        print(f"Completed final evaluations: {study}", flush=True)


if __name__ == "__main__":
    sys.stdout = sys.stderr = (HERE / "final_evaluation.log").open("a", buffering=1)
    main()
