"""Matched-budget power/forecast pilot using the validated plain-neural state."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import followup
from peakrl import experiment
from peakrl.cli import _parallel

HERE=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
REPO=HERE.parents[1]
ROOT=REPO/"runs/comfort_history"


def copy_checked(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Existing artifact differs: {dest}")
    else:shutil.copy2(src,dest)
    return dict(source=str(src),target=str(dest),sha256=digest)


def setup():
    selected=json.loads((HERE/"thermal_history_2m_selection.json").read_text())
    if not selected["passed"]:raise RuntimeError("S1 state gate failed")
    ROOT.mkdir(exist_ok=True)
    plan=dict(pilot_seeds=[0,1],pilot_houses=[4],planned_seeds=[0,1,2,3],planned_houses=[1,2,4,6],
              scenarios=[1,2,3,4],timesteps=2_000_000,gaussian_pretraining_steps=1_000_000,
              method="plain TRPO with previous signed actions, previous indoor temperatures and daily clock",
              initialization="same preserved Gaussian actor and fresh critic for all scenarios; zero initial weights on appended forecasts",
              selection_split="March 2016",final_check="December 2016, not used for tuning")
    path=ROOT/"experiment.json"
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError("Frozen study changed")
    path.write_text(json.dumps(plan,indent=2))
    cases=[]
    for seed in (0,1):
        source=HERE/f"thermal_history_2m/seed{seed}"
        run=ROOT/f"seed{seed}";run.mkdir(exist_ok=True)
        cfg=json.loads((source/"config.json").read_text())
        original_initial=Path(cfg["initial_agent"])
        cfg={k:v for k,v in cfg.items() if k not in ("continued_from","gaussian_source","initial_agent")}
        cfg["initial_agent"]=str(ROOT/"seed{seed}/initial_agents/{n}h.npz")
        path=run/"config.json"
        if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError("Run settings changed")
        path.write_text(json.dumps(cfg,indent=2))
        records=[copy_checked(original_initial,run/"initial_agents/4h.npz")]
        for folder,pattern in (("agents","4h_s1.*"),("profiles","4h*"),("training_diagnostics","4h_s1.csv")):
            for src in (source/folder).glob(pattern):records.append(copy_checked(src,run/folder/src.name))
        for mode in ("mean","sampled"):
            records.append(copy_checked(source/f"validation/validation_{mode}.npz",run/f"evaluation/validation/{mode}/trajectory_4h_s1.npz"))
        (run/"baseline_reuse.json").write_text(json.dumps(records,indent=2))
        cases.append((run,4,seed))
    return cases


def utility_gate(df,cases,scenarios=(2,3,4),filename="utility_gate.json"):
    decisions=[]
    for s in scenarios:
        rows=[]
        for run,n,seed in cases:
            tr=dict(np.load(run/f"evaluation/validation/mean/trajectory_{n}h_s1.npz"))
            learned=dict(np.load(run/f"evaluation/validation/mean/trajectory_{n}h_s{s}.npz"))
            threshold=experiment.peak_threshold(experiment.load_profile(run,n))
            power=tr["total_power"]
            baseline=tr["reward"]-np.where(power>=threshold,1.,.7)*power*5e-5/n
            gain=float(learned["reward"].mean()-baseline.mean())
            later=float(learned["reward"][96:].mean()-baseline[96:].mean())
            row=df[(df.seed==seed)&(df.houses==n)&(df.scenario==s)&(df.action_mode=="mean")].iloc[0]
            rows.append(dict(seed=seed,houses=n,reward_gain=gain,reward_gain_after_first_day=later,
                             energy_change_pct=float(row.energy_kwh_change_pct),peak_energy_change_pct=float(row.peak_energy_kwh_change_pct)))
        useful=all(r["reward_gain"]>1e-4 and r["reward_gain_after_first_day"]>0 for r in rows)
        useful=useful and (all(r["energy_change_pct"]<-.1 for r in rows) or all(r["peak_energy_change_pct"]<-1 for r in rows))
        decisions.append(dict(scenario=s,passed=bool(useful),results=rows))
    (ROOT/filename).write_text(json.dumps(decisions,indent=2))
    return any(d["passed"] for d in decisions)


def main():
    followup.ROOT=ROOT
    cases=setup()
    _parallel(2,followup.ensure_forecaster,cases)
    tasks=[(run,n,s,2_000_000,seed) for run,n,seed in cases for s in (2,3,4) if not experiment.agent_path(run,n,s).exists()]
    if tasks:_parallel(6,experiment.train,tasks)
    followup.evaluations(cases,["validation"])
    df=followup.collect(cases,["validation"])
    comfort=followup.validate(df,cases,"pilot")
    useful=utility_gate(df,cases)
    decision=dict(comfort_passed=comfort,useful_power_control=useful,allow_expansion=comfort and useful)
    (ROOT/"pilot_decision.json").write_text(json.dumps(decision,indent=2))
    print(json.dumps(decision),flush=True)


if __name__=="__main__":
    sys.stdout=sys.stderr=(HERE/"history_study.log").open("a",buffering=1)
    main()
