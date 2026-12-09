import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import json
import numpy as np
import pandas as pd
from followup import ROOT
from peakrl.trpo import network

if __name__=="__main__":
    rows=[]
    for seed in (0,1):
        run=ROOT/f"seed{seed}"
        config=json.loads((run/"config.json").read_text())
        for s in (1,2,3,4):
            path=run/f"evaluation/validation/sampled/trajectory_4h_s{s}.npz"
            if not path.exists():
                continue
            tr=dict(np.load(path)); w=dict(np.load(run/f"agents/4h_s{s}.npz"))
            pred=network(np,w,"vf",tr["observation"])[:,0]
            reward=(tr["reward"]-config.get("training_reward_offset",0))*config["training_reward_scale"]
            target=np.empty(len(reward)); value=0.
            for i in range(len(reward)-1,-1,-1):
                value=reward[i]+.99*value;target[i]=value
            pred=pred[:-1001];target=target[1:-1000];error=pred-target
            rows.append(dict(seed=seed,scenario=s,bias=float(error.mean()),rmse=float(np.sqrt(np.mean(error**2))),
                             explained_variance=float(1-np.var(error)/max(np.var(target),1e-12)),
                             value_std=float(pred.std()),target_std=float(target.std())))
    df=pd.DataFrame(rows);df.to_csv(ROOT/"results/critic_diagnostics.csv",index=False)
    print(df.to_string(index=False))
