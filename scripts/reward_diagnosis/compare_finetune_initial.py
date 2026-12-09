"""Guard against apparent gains caused by weakening the extra-trained S1 control."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from peakrl import experiment
from peakrl.report import metrics

ROOT=(Path(__file__).resolve().parents[2] / "runs")/os.environ.get("FINE_RUN_NAME","comfort_finetune")

def compare(scenarios=(2,3,4)):
    rows=[]
    for seed in (0,1):
        run=ROOT/f"seed{seed}"
        initial=json.loads((run/"initial_agents/4h.json").read_text())
        original_run=Path(initial["source"]).parents[1]
        tr=dict(np.load(original_run/"evaluation/validation/mean/trajectory_4h_s1.npz"))
        threshold=experiment.peak_threshold(experiment.load_profile(run,4))
        config=json.loads((run/"config.json").read_text())
        power=tr["total_power"]
        error=np.abs(tr["temperatures"]-21)
        temperature=(1-config["temperature_mse_weight"]*error**2-config["outside_mse_weight"]*np.maximum(error-.5,0)**2).mean(1)
        original_reward=temperature-np.where(power>=threshold,1.,.7)*power*5e-5/4
        baseline=metrics(tr,threshold)
        for scenario in scenarios:
            path=run/f"evaluation/validation/mean/trajectory_4h_s{scenario}.npz"
            if not path.exists():continue
            current=dict(np.load(path));values=metrics(current,threshold)
            rows.append(dict(seed=seed,scenario=scenario,
                reward_gain_vs_initial=float(current["reward"].mean()-original_reward.mean()),
                reward_gain_vs_initial_after_day1=float(current["reward"][96:].mean()-original_reward[96:].mean()),
                energy_change_vs_initial_pct=100*(values["energy_kwh"]/baseline["energy_kwh"]-1),
                peak_energy_change_vs_initial_pct=100*(values["peak_energy_kwh"]/baseline["peak_energy_kwh"]-1)))
    df=pd.DataFrame(rows)
    if len(df):df.to_csv(ROOT/"results/initial_policy_comparison.csv",index=False)
    return df

if __name__=="__main__":print(compare().to_string(index=False))
