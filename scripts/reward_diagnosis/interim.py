from followup import ROOT, evaluate_case, thermostat_case, collect

if __name__ == "__main__":
    cases = [(ROOT / f"seed{seed}",4,seed) for seed in (0,1)]
    for run,n,seed in cases:
        for s in (1,2):
            for mode in ("mean","sampled"):
                print(evaluate_case(run,n,s,seed,"validation",mode),flush=True)
        print(thermostat_case(run,n,seed,"validation"),flush=True)
    df=collect(cases,["validation"])
    print(df[["seed","scenario","action_mode","comfort_pct","temp_rmse_c","mean_reward","energy_kwh_change_pct","peak_energy_kwh_change_pct"]].to_string(index=False),flush=True)
