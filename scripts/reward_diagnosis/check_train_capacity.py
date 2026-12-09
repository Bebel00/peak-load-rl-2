"""Check cold training weather separately from the milder validation/test periods."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import numpy as np
import pandas as pd
from peakrl.env import TCLClusterEnv
from peakrl.agents import rollout
from peakrl.report import metrics

if __name__=="__main__":
    root=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
    rows=[]
    for name in ("integral","oracle_wall_state"):
        env=TCLClusterEnv(4,"train",temperature_mse_weight=1)
        previous=np.zeros(4)
        def act(obs):
            global previous
            if name=="integral":
                previous=np.clip(previous+.02*(21-env.room),-1,1)
                return previous
            outdoor=env.weather["temperature"][env.t]
            zero,_=env._thermal_step(env.room,env.wall,outdoor,np.zeros(4))
            full,_=env._thermal_step(env.room,env.wall,outdoor,np.full(4,env.p.hvac_power))
            return np.clip((21-zero)/(full-zero),-1,1)
        tr=rollout(env,act,env.n_steps,0)
        np.savez_compressed(root/f"{name}_train.npz",**tr)
        cold=np.any(tr["temperatures"]<20.5,axis=1)
        row=dict(controller=name,mean_reward=tr["reward"].mean(),
                 hvac_saturated_house_hours=float(np.sum(abs(tr["actions"])>=.999)/4),
                 cold_intervals=int(cold.sum()),**metrics(tr,np.inf))
        rows.append(row)
        worst=np.argmin(tr["temperatures"].min(1))
        print(row,flush=True)
        print(dict(worst_time=str(tr["timestamp"][worst]),outdoor=float(tr["outdoor_temperature"][worst]),
                   indoor=tr["temperatures"][worst].tolist(),actions=tr["actions"][worst].tolist()),flush=True)
    pd.DataFrame(rows).to_csv(root/"train_capacity.csv",index=False)
