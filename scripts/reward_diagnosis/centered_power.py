"""Check S2 before spending time on another forecasting sweep."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import json
import shutil
from pathlib import Path
import followup
from peakrl import experiment
from peakrl.cli import _parallel

if __name__=="__main__":
    here=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
    selection=json.loads((here/"centered_reward_selection.json").read_text())
    if not selection["passed"]:
        raise RuntimeError("Centered S1 failed; do not expand")
    root=here.parent/"comfort_centered"
    root.mkdir(exist_ok=True)
    followup.ROOT=root
    source=here/selection["variant"]
    cases=[]
    for seed in (0,1):
        run=root/f"seed{seed}";run.mkdir(exist_ok=True)
        cfg=json.loads((source/f"seed{seed}/config.json").read_text())
        path=run/"config.json"
        if path.exists() and json.loads(path.read_text())!=cfg:
            raise ValueError("Frozen settings changed")
        path.write_text(json.dumps(cfg,indent=2))
        for folder,pattern in (("agents","4h_s1.*"),("profiles","4h*"),("training_diagnostics","4h_s1.csv")):
            for src in (source/f"seed{seed}"/folder).glob(pattern):
                dest=run/folder/src.name;dest.parent.mkdir(exist_ok=True)
                if not dest.exists():shutil.copyfile(src,dest)
        for mode in ("mean","sampled"):
            src=source/f"seed{seed}/validation/validation_{mode}.npz"
            dest=run/f"evaluation/validation/{mode}/trajectory_4h_s1.npz"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():shutil.copyfile(src,dest)
        cases.append((run,4,seed))
    tasks=[(run,n,2,1_000_000,seed) for run,n,seed in cases if not experiment.agent_path(run,n,2).exists()]
    if tasks:_parallel(2,experiment.train,tasks)
    _parallel(2,followup.evaluate_case,[(run,n,2,seed,"validation",mode) for run,n,seed in cases for mode in ("mean","sampled")])
    _parallel(2,followup.thermostat_case,[(run,n,seed,"validation") for run,n,seed in cases])
    df=followup.collect(cases,["validation"])
    learned=df[(df.scenario==2)&(df.action_mode=="mean")].set_index("seed")
    basic=df[(df.scenario==2)&(df.action_mode=="thermostat")].set_index("seed")
    gain=learned.mean_reward-basic.mean_reward
    passed=bool((gain>.0001).all() and (learned.comfort_pct>=95).all())
    result=dict(passed=passed,reward_gain_by_seed=gain.to_dict())
    (root/"power_gate.json").write_text(json.dumps(result,indent=2))
    print(df[["seed","scenario","action_mode","mean_reward","comfort_pct","temp_rmse_c","energy_kwh_change_pct","peak_energy_kwh_change_pct"]].to_string(index=False),flush=True)
    print(json.dumps(result),flush=True)
