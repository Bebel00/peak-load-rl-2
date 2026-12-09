"""Read-only winter capacity checks after final selection; never fit or tune a policy."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import numpy as np
import pandas as pd
from peakrl import experiment
from peakrl.agents import load_policy,rollout
from peakrl.env import TCLClusterEnv,load_weather,TEST_STEPS
from peakrl.report import metrics

HERE=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
REPO=HERE.parents[1]


def main():
    weather=[]
    train=load_weather("train")["temperature"]
    for split in ("train","validation","test","holdout"):
        t=load_weather(split)["temperature"]
        if split=="test":t=t[:TEST_STEPS]
        weather.append(dict(split=split,quarter_hours=len(t),minimum_c=t.min(),p01_c=np.quantile(t,.01),
            mean_c=t.mean(),below_minus10_pct=100*np.mean(t < -10),
            below_training_minimum_pct=100*np.mean(t < train.min())))
    pd.DataFrame(weather).to_csv(HERE/"weather_coverage.csv",index=False)
    rows=[]
    for seed in (0,1):
        run=REPO/f"runs/comfort_history/seed{seed}"
        env=experiment.make_env(run,4,1,"holdout")
        act=load_policy(experiment.agent_path(run,4,1),seed,True)
        obs,_=env.reset(seed=seed)
        cold=warm=avoidable=limited=saturated_cold=0
        for _ in range(env.n_steps):
            outdoor=env.weather["temperature"][env.t]
            low,_=env._thermal_step(env.room,env.wall,outdoor,np.full(4,-env.p.hvac_power))
            high,_=env._thermal_step(env.room,env.wall,outdoor,np.full(4,env.p.hvac_power))
            action=act(obs)
            obs,_,_,_,info=env.step(action)
            t=info["temperatures"]
            cold+=int(np.sum(t<20.5));warm+=int(np.sum(t>21.5))
            feasible=(high>=20.5)&(low<=21.5)
            violation=(t<20.5)|(t>21.5)
            avoidable+=int(np.sum(violation&feasible))
            limited+=int(np.sum(violation&~feasible))
            saturated_cold+=int(np.sum((t<20.5)&(action>=.999)))
        rows.append(dict(controller="history_mean",seed=seed,house_intervals=env.n_steps*4,
            cold_house_intervals=cold,warm_house_intervals=warm,
            band_reachable_but_violated_house_intervals=avoidable,
            band_unreachable_at_visited_state_house_intervals=limited,
            full_heat_cold_house_intervals=saturated_cold))
    env=TCLClusterEnv(4,"holdout",temperature_mse_weight=1)
    def oracle(obs):
        outdoor=env.weather["temperature"][env.t]
        zero,_=env._thermal_step(env.room,env.wall,outdoor,np.zeros(4))
        full,_=env._thermal_step(env.room,env.wall,outdoor,np.full(4,env.p.hvac_power))
        return np.clip((21-zero)/(full-zero),-1,1)
    tr=rollout(env,oracle,env.n_steps,0)
    np.savez_compressed(HERE/"oracle_holdout.npz",**tr)
    result=dict(controller="oracle_wall_state",seed=0,
        full_heat_cold_house_intervals=int(np.sum((tr["temperatures"]<20.5)&(tr["actions"]>=.999))),
        **metrics(tr,np.inf))
    pd.DataFrame([result]).to_csv(HERE/"oracle_holdout_metrics.csv",index=False)
    pd.DataFrame(rows).to_csv(HERE/"winter_policy_diagnostics.csv",index=False)
    print(pd.DataFrame(weather).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print(result)


if __name__=="__main__":main()
