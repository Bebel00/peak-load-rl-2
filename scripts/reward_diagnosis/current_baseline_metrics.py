from pathlib import Path
import followup

if __name__=="__main__":
    followup.ROOT=(Path(__file__).resolve().parents[2] / "runs")/"comfort_history"
    cases=[(followup.ROOT/f"seed{seed}",4,seed) for seed in (0,1)]
    print(followup.collect(cases,["validation"])[["seed","scenario","action_mode","comfort_pct","temp_rmse_c","std_temp"]].to_string(index=False))
