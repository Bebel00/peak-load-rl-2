"""Test reward centering once stable feedback removes the catastrophic initial actions."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import json
from pathlib import Path
import pandas as pd
from peakrl import experiment
from peakrl.cli import _parallel
from calibrate import evaluate_candidate

if __name__=="__main__":
    root=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
    base=json.loads((root/"pi_residual_bounded/seed0/config.json").read_text())
    config={**base,"training_reward_scale":1.,"training_reward_offset":1.}
    runs=[];tasks=[]
    for seed in (0,1):
        run=root/"pi_residual_bounded_centered_reward"/f"seed{seed}"
        run.mkdir(parents=True,exist_ok=True)
        path=run/"config.json"
        if path.exists() and json.loads(path.read_text())!=config:
            raise ValueError("Configuration changed")
        path.write_text(json.dumps(config,indent=2))
        runs.append((run,seed))
        if not experiment.agent_path(run,4,1).exists():
            tasks.append((run,4,1,1_000_000,seed))
    if tasks:
        _parallel(2,experiment.train,tasks)
    missing=[(run,seed) for run,seed in runs if not (run/"validation/metrics.csv").exists()]
    if missing:
        _parallel(2,evaluate_candidate,missing)
    df=pd.concat([pd.read_csv(run/"validation/metrics.csv") for run,seed in runs],ignore_index=True)
    df.to_csv(root/"centered_reward_metrics.csv",index=False)
    mean=df[(df.split=="validation")&(df.action_mode=="mean")]
    sampled=df[(df.split=="validation")&(df.action_mode=="sampled")]
    result=dict(variant="pi_residual_bounded_centered_reward",passed=bool((mean.comfort_pct>=80).all() and (mean.temp_rmse_c<=.5).all()
                and (abs(mean.mean_temp-21)<=.2).all() and (sampled.comfort_pct>=60).all()),
                minimum_mean_comfort_pct=float(mean.comfort_pct.min()),mean_validation_rmse_c=float(mean.temp_rmse_c.mean()),
                mean_validation_reward_by_seed=mean.set_index("seed").mean_reward.to_dict())
    (root/"centered_reward_selection.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
