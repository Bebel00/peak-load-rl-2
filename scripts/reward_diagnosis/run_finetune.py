"""Separate thermal learning from power fine-tuning, with an equally trained S1 control."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import followup
import run_history_study as history
from peakrl import experiment
from peakrl.cli import _parallel
from peakrl.trpo import train_trpo

HERE=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
REPO=HERE.parents[1]
ROOT=REPO/"runs"/os.environ.get("FINE_RUN_NAME","comfort_finetune")
INSIDE=float(os.environ.get("FINE_INSIDE","1"))
OUTSIDE=float(os.environ.get("FINE_OUTSIDE","4"))


def setup():
    ROOT.mkdir(exist_ok=True)
    plan=dict(seeds=[0,1],houses=[4],scenarios=[1,2,3,4],fine_tuning_steps=1_000_000,
              gaussian_pretraining_steps=1_000_000,shared_thermal_pretraining_steps=2_000_000,
              initial_action_std=.005,selection="March 2016",holdout="December 2016 remains unused",
              control="All branches start from the same learned S1 actor and fresh critic. S1 receives the same fine-tuning budget as S2-S4.")
    manifest=ROOT/"experiment.json"
    if manifest.exists() and json.loads(manifest.read_text())!=plan:raise ValueError("Frozen study changed")
    manifest.write_text(json.dumps(plan,indent=2))
    cases=[]
    for seed in (0,1):
        source=REPO/f"runs/comfort_history/seed{seed}"
        run=ROOT/f"seed{seed}";run.mkdir(exist_ok=True)
        config=json.loads((source/"config.json").read_text())
        config.pop("requested_mse_training_steps",None)
        config.update(initial_agent=str(ROOT/"seed{seed}/initial_agents/{n}h.npz"),initial_action_std=.005,
                      temperature_mse_weight=INSIDE,outside_mse_weight=OUTSIDE,
                      fine_tuning_steps=1_000_000,shared_thermal_pretraining_steps=2_000_000,
                      gaussian_pretraining_steps=1_000_000,
                      initialization="learned thermal actor; initial std 0.005; fresh zero-output critic; appended forecast weights zero")
        path=run/"config.json"
        if path.exists() and json.loads(path.read_text())!=config:raise ValueError("Run configuration changed")
        path.write_text(json.dumps(config,indent=2))
        torch.set_num_threads(1)
        initial=train_trpo(experiment.make_env(run,4,1,"train"),0,seed)
        saved=dict(np.load(source/"agents/4h_s1.npz"))
        for name,value in saved.items():
            if name.startswith("pi"):initial[name]=value.copy()
        before=np.exp(initial["pi_logstd"]).mean()
        initial["pi_logstd"][:]=np.log(.005)
        initial["vf_w"][:]=0;initial["vf_b"][:]=0
        target=run/"initial_agents/4h.npz";target.parent.mkdir(exist_ok=True)
        if target.exists():
            existing=dict(np.load(target))
            for name in initial:np.testing.assert_array_equal(initial[name],existing[name])
        else:np.savez(target,**initial)
        for name in saved:
            if name.startswith("pi") and name!="pi_logstd":np.testing.assert_array_equal(initial[name],saved[name])
        record=dict(source=str(source/"agents/4h_s1.npz"),source_sha256=hashlib.sha256((source/"agents/4h_s1.npz").read_bytes()).hexdigest(),
                    initial_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),previous_mean_std=float(before),new_initial_std=.005,
                    actor_mean_preserved_exactly=True,critic="fresh hidden layers and zero output")
        target.with_suffix(".json").write_text(json.dumps(record,indent=2))
        cases.append((run,4,seed))
    return cases


def train_cases(cases,scenarios):
    tasks=[(run,n,s,1_000_000,seed) for run,n,seed in cases for s in scenarios if not experiment.agent_path(run,n,s).exists()]
    if tasks:_parallel(min(4,len(tasks)),experiment.train,tasks)


def main():
    followup.ROOT=ROOT;history.ROOT=ROOT
    cases=setup()
    train_cases(cases,[1])
    followup.evaluations(cases,["validation"])
    df=followup.collect(cases,["validation"])
    if not followup.validate(df,cases,"baseline"):
        (ROOT/"STOPPED.txt").write_text("Fine-tuned S1 control failed comfort validation. No power branches were trained.\n")
        return
    train_cases(cases,[2])
    _parallel(2,followup.evaluate_case,[(run,n,2,seed,"validation",mode) for run,n,seed in cases for mode in ("mean","sampled")])
    df=followup.collect(cases,["validation"])
    comfort=followup.validate(df,cases,"s2")
    useful=history.utility_gate(df,cases,scenarios=(2,),filename="utility_gate_s2.json")
    (ROOT/"s2_decision.json").write_text(json.dumps(dict(comfort_passed=comfort,useful_power_control=useful),indent=2))
    print(df[["seed","scenario","action_mode","comfort_pct","temp_rmse_c","mean_reward","energy_kwh_change_pct","peak_energy_kwh_change_pct"]].to_string(index=False),flush=True)
    if not comfort:
        (ROOT/"STOPPED.txt").write_text("Power fine-tuning failed comfort validation. Wider expansion stopped.\n")
        return
    _parallel(2,followup.ensure_forecaster,cases)
    train_cases(cases,[3,4])
    followup.evaluations(cases,["validation"])
    df=followup.collect(cases,["validation"])
    comfort=followup.validate(df,cases,"pilot")
    useful=history.utility_gate(df,cases)
    decision=dict(comfort_passed=comfort,useful_power_control=useful,allow_expansion=comfort and useful)
    (ROOT/"pilot_decision.json").write_text(json.dumps(decision,indent=2))
    print(json.dumps(decision),flush=True)


if __name__=="__main__":
    sys.stdout=sys.stderr=(HERE/("finetune.log" if ROOT.name=="comfort_finetune" else ROOT.name+".log")).open("a",buffering=1)
    main()
