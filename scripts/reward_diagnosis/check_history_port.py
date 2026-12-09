import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import json
import numpy as np
from thermal_history import HERE,SETTINGS,ThermalHistoryEnv
from peakrl.agents import load_policy,rollout
from peakrl.experiment import make_env

rows=[]
for seed in (0,1):
    run=HERE/f"thermal_history_2m/seed{seed}"
    for mode in ("mean","sampled"):
        original=dict(np.load(run/f"validation/validation_{mode}.npz"))
        env=make_env(run,4,1,"validation")
        actual=rollout(env,load_policy(run/"agents/4h_s1.npz",seed,mode=="mean"),env.n_steps,seed)
        for key in ("temperatures","total_power","reward","observation"):
            np.testing.assert_array_equal(actual[key],original[key])
        rows.append(dict(seed=seed,action_mode=mode,compared_steps=env.n_steps,max_temperature_difference=0.,
                         max_observation_difference=0.,identical=True))
(HERE/"history_port_check.json").write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
