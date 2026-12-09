"""Continue the same learner state; retain the one-million-step results separately."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import csv
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from thermal_history import HERE,SETTINGS,ThermalHistoryEnv
from peakrl.agents import load_policy,rollout
from peakrl.cli import _parallel
from peakrl.report import metrics
from peakrl.trpo import train_trpo


def continue_case(seed):
    torch.set_num_threads(1)
    source=HERE/"thermal_history"/f"seed{seed}"
    run=HERE/"thermal_history_2m"/f"seed{seed}"
    run.mkdir(parents=True,exist_ok=True)
    config={**json.loads((source/"config.json").read_text()),"continued_from":str(source),"requested_mse_training_steps":2_000_000}
    path=run/"config.json"
    if path.exists() and json.loads(path.read_text())!=config:raise ValueError("Settings changed")
    path.write_text(json.dumps(config,indent=2))
    for folder,name in (("checkpoints","4h_s1.pt"),("agents","4h_s1.csv"),("training_diagnostics","4h_s1.csv")):
        dest=run/folder/name;dest.parent.mkdir(exist_ok=True)
        if not dest.exists():shutil.copy2(source/folder/name,dest)
    checkpoint=run/"checkpoints/4h_s1.pt"
    path=run/"agents/4h_s1.npz"
    if not path.exists():
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        resume=saved["timesteps"]
        curve_path=path.with_suffix(".csv");diagnostic_path=run/"training_diagnostics/4h_s1.csv"
        for log_path in (curve_path,diagnostic_path):
            lines=log_path.read_text().splitlines(keepends=True)
            log_path.write_text(lines[0]+"".join(line for line in lines[1:] if line.strip() and int(line.split(",")[0])<=resume))
        fields=["timesteps","mean_reward","scaled_mean_reward","value_mse","value_explained_variance","value_std","target_std","value_hidden_saturation_pct","mean_action_std"]
        env=ThermalHistoryEnv(4,"train",**SETTINGS)
        with curve_path.open("a",buffering=1) as curve,diagnostic_path.open("a",buffering=1,newline="") as diagnostic:
            writer=csv.DictWriter(diagnostic,fieldnames=fields)
            weights=train_trpo(env,2_000_000,seed,lambda t,r:curve.write(f"{t},{r}\n"),
                initial_weights=dict(np.load(config["initial_agent"])),reward_scale=.01,reward_offset=1.,
                checkpoint_path=checkpoint,diagnostics=writer.writerow)
        np.savez(path,**weights)
    if not (run/"profiles/4h_trajectory.npz").exists():
        env=ThermalHistoryEnv(4,"train",**SETTINGS)
        tr=rollout(env,load_policy(path,seed),env.n_steps,seed)
        (run/"profiles").mkdir(exist_ok=True)
        np.savez_compressed(run/"profiles/4h_trajectory.npz",**tr)
        pd.DataFrame(dict(timestamp=tr["timestamp"],power=tr["total_power"].round().astype(int))).to_csv(run/"profiles/4h.csv.gz",index=False)
    rows=[];(run/"validation").mkdir(exist_ok=True)
    for mode in ("mean","sampled"):
        target=run/f"validation/validation_{mode}.npz"
        env=ThermalHistoryEnv(4,"validation",**SETTINGS)
        if not target.exists():
            tr=rollout(env,load_policy(path,seed,mode=="mean"),env.n_steps,seed)
            np.savez_compressed(target,**tr)
        else:tr=dict(np.load(target))
        rows.append(dict(variant="thermal_history_2m",seed=seed,split="validation",action_mode=mode,
                         mean_reward=float(tr["reward"].mean()),**metrics(tr,np.inf)))
    df=pd.DataFrame(rows);df.to_csv(run/"validation/metrics.csv",index=False)
    return df[["seed","action_mode","comfort_pct","temp_rmse_c","mean_temp"]].to_string(index=False)


if __name__=="__main__":
    sys.stdout=sys.stderr=(HERE/"thermal_history_2m.log").open("a",buffering=1)
    _parallel(2,continue_case,[(0,),(1,)])
    df=pd.concat([pd.read_csv(HERE/f"thermal_history_2m/seed{seed}/validation/metrics.csv") for seed in (0,1)],ignore_index=True)
    df.to_csv(HERE/"thermal_history_2m_metrics.csv",index=False)
    mean=df[df.action_mode=="mean"];sampled=df[df.action_mode=="sampled"]
    result=dict(variant="thermal_history_2m",passed=bool((mean.comfort_pct>=80).all() and (mean.temp_rmse_c<=.5).all()
                and (abs(mean.mean_temp-21)<=.2).all() and (sampled.comfort_pct>=60).all()),
                minimum_mean_comfort_pct=float(mean.comfort_pct.min()),mean_validation_rmse_c=float(mean.temp_rmse_c.mean()))
    (HERE/"thermal_history_2m_selection.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
