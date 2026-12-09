import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import followup
from run_history_study import ROOT,utility_gate
from peakrl.cli import _parallel
from peakrl.experiment import agent_path

if __name__=="__main__":
    followup.ROOT=ROOT
    cases=[(ROOT/f"seed{seed}",4,seed) for seed in (0,1)]
    if not all(agent_path(run,n,2).exists() for run,n,seed in cases):
        raise RuntimeError("S2 is not complete yet")
    _parallel(2,followup.evaluate_case,[(run,n,2,seed,"validation",mode) for run,n,seed in cases for mode in ("mean","sampled")])
    _parallel(2,followup.thermostat_case,[(run,n,seed,"validation") for run,n,seed in cases])
    df=followup.collect(cases,["validation"])
    comfort=followup.validate(df,cases,"interim_s2")
    useful=utility_gate(df,cases,scenarios=(2,),filename="utility_gate_s2_interim.json")
    print(df[["seed","scenario","action_mode","comfort_pct","temp_rmse_c","mean_reward","energy_kwh_change_pct","peak_energy_kwh_change_pct"]].to_string(index=False),flush=True)
    print(dict(comfort_passed=comfort,useful_power_control=useful),flush=True)
