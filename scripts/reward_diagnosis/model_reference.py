"""Privileged one-step reference: a feasibility/incentive check, not an RL competitor."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from peakrl.env import TCLClusterEnv
from peakrl.agents import rollout
from peakrl.experiment import load_profile,peak_threshold
from peakrl.report import metrics

HERE=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
REPO=HERE.parents[1]


def simulate(study,seed,greedy):
    run=REPO/f"runs/{study}/seed{seed}"
    config=json.loads((run/"config.json").read_text())
    threshold=peak_threshold(load_profile(run,4))
    env=TCLClusterEnv(4,"validation",power_penalty=1,peak_threshold=threshold,
        temperature_mse_weight=config["temperature_mse_weight"],outside_mse_weight=config["outside_mse_weight"])
    targets=np.linspace(20.5001,21.4999,501) if greedy else np.array([21.])
    def act(obs):
        outdoor=env.weather["temperature"][env.t]
        zero,_=env._thermal_step(env.room,env.wall,outdoor,np.zeros(4))
        full,_=env._thermal_step(env.room,env.wall,outdoor,np.full(4,env.p.hvac_power))
        b=full[0]-zero[0]
        action=np.clip((targets-zero[0])/b,-1,1)
        temp=zero[0]+b*action
        mean_power=env.base_load[env.t%96].sum()+4*env.p.hvac_power*np.abs(action)
        sigma=env.noise_std*2
        z=(mean_power-threshold)/sigma
        cdf=np.array([.5*(1+math.erf(float(v)/math.sqrt(2))) for v in z])
        pdf=np.exp(-.5*z*z)/math.sqrt(2*np.pi)
        expected_peak_power=mean_power*cdf+sigma*pdf
        expected_power_penalty=5e-5/4*(.7*mean_power+.3*expected_peak_power)
        error=np.abs(temp-21)
        score=1-config["temperature_mse_weight"]*error**2-config["outside_mse_weight"]*np.maximum(error-.5,0)**2-expected_power_penalty
        return np.full(4,action[np.argmax(score)])
    tr=rollout(env,act,env.n_steps,seed)
    name=f"{study}_seed{seed}_{'greedy' if greedy else 'hold21'}"
    np.savez_compressed(HERE/f"reference_{name}.npz",**tr)
    return dict(study=study,seed=seed,controller="one_step" if greedy else "hold21",
                mean_reward=float(tr["reward"].mean()),reward_after_day1=float(tr["reward"][96:].mean()),
                **metrics(tr,threshold))


if __name__=="__main__":
    rows=[]
    for study in ("comfort_finetune","comfort_band"):
        for seed in (0,1):
            for greedy in (False,True):
                row=simulate(study,seed,greedy);rows.append(row);print(row,flush=True)
    df=pd.DataFrame(rows)
    base=df[df.controller=="hold21"].set_index(["study","seed"])
    for name in ("energy_kwh","peak_energy_kwh"):
        df[name+"_change_pct"]=[100*(getattr(row,name)/base.loc[(row.study,row.seed),name]-1) for row in df.itertuples()]
    df.to_csv(HERE/"model_reference.csv",index=False)
    print(df[["study","seed","controller","comfort_pct","mean_reward","energy_kwh_change_pct","peak_energy_kwh_change_pct"]].to_string(index=False),flush=True)
