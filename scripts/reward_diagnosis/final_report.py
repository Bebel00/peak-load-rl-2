"""Rebuild the overnight diagnosis from saved measurements only."""
from pathlib import Path
import json
import re
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = (Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
REPO = HERE.parents[1]
STUDIES = {"comfort_history": "History, +2M", "comfort_finetune": "Full fine-tuning, 1/4",
           "comfort_band": "Full fine-tuning, 0.2/40", "comfort_residual": "Frozen thermal network, 0.2/40"}


def table(df, columns, digits=3):
    frame = df.loc[:, columns].copy()
    for col in frame.select_dtypes(include="number"):
        if pd.api.types.is_integer_dtype(frame[col]):
            frame[col] = frame[col].astype(str)
        else:
            frame[col] = frame[col].map(lambda x: f"{x:.{digits}f}")
    return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |",
                      "|" + "---|" * len(frame.columns)] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None)])


def read_metrics():
    parts = []
    for name in STUDIES:
        path = REPO / "runs" / name / "results/metrics_by_seed.csv"
        if path.exists():
            data = pd.read_csv(path)
            data.insert(0, "study", name)
            parts.append(data)
    data = pd.concat(parts, ignore_index=True)
    data.to_csv(HERE / "final_metrics_by_seed.csv", index=False)
    return data


def inventory():
    rows = []
    for name in STUDIES:
        root = REPO / "runs" / name
        for seed in (0,1):
            for scenario in (1,2,3,4):
                run = root / f"seed{seed}"
                complete = (run / f"agents/4h_s{scenario}.npz").exists()
                curve = run / f"agents/4h_s{scenario}.csv"
                steps = int(pd.read_csv(curve).timesteps.max()) if curve.exists() and len(pd.read_csv(curve)) else 0
                rows.append(dict(study=name, seed=seed, houses=4, scenario=scenario,
                                 status="complete" if complete else "partial/deferred" if steps else "not trained",
                                 logged_steps=steps))
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "final_run_inventory.csv", index=False)
    return result


def common_objective(data):
    rows = []
    for (study,seed,split,mode), group in data[data.action_mode.isin(["mean","sampled"])].groupby(["study","seed","split","action_mode"]):
        run = REPO / "runs" / study / f"seed{seed}"
        base = dict(np.load(run / f"evaluation/{split}/{mode}/trajectory_4h_s1.npz"))
        threshold = group.peak_threshold_w.iloc[0]
        power = base["total_power"]
        objective = base["reward"] - np.where(power >= threshold, 1., .7) * power * 5e-5 / 4
        for row in group.itertuples():
            if row.scenario == 1:
                continue
            tr = dict(np.load(run / f"evaluation/{split}/{mode}/trajectory_4h_s{row.scenario}.npz"))
            rows.append(dict(study=study,seed=seed,split=split,action_mode=mode,scenario=row.scenario,
                             reward_gain=float(tr["reward"].mean()-objective.mean()),
                             reward_gain_after_day1=float(tr["reward"][96:].mean()-objective[96:].mean()),
                             energy_change_pct=row.energy_kwh_change_pct,
                             peak_energy_change_pct=row.peak_energy_kwh_change_pct))
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "final_paired_objectives.csv", index=False)
    return result


def per_house(data):
    rows=[]
    for row in data[data.action_mode.isin(["mean","sampled"])].itertuples():
        path=REPO/f"runs/{row.study}/seed{row.seed}/evaluation/{row.split}/{row.action_mode}/trajectory_4h_s{row.scenario}.npz"
        temperatures=np.load(path)["temperatures"]
        for house,t in enumerate(temperatures.T,1):
            error=abs(t-21)
            rows.append(dict(study=row.study,seed=row.seed,scenario=row.scenario,split=row.split,
                action_mode=row.action_mode,house=house,mean_temp_c=t.mean(),bias_c=t.mean()-21,
                temporal_std_c=t.std(),comfort_pct=100*np.mean(error<=.5),rmse_c=np.sqrt(np.mean(error**2)),
                outside_degree_hours=.25*np.maximum(error-.5,0).sum(),min_temp_c=t.min(),max_temp_c=t.max()))
    pd.DataFrame(rows).to_csv(HERE/"final_metrics_by_house.csv",index=False)


def plot_pilots(data):
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    colors = ["#39729a", "#a86f34", "#5b8b54", "#8e609e"]
    for (study,label),color,offset in zip(STUDIES.items(),colors,[-.18,-.06,.06,.18]):
        part = data[(data.study==study)&(data.split=="validation")&(data.action_mode=="mean")]
        for seed,marker in [(0,"o"),(1,"^")]:
            rows = part[part.seed==seed].sort_values("scenario")
            for ax,col in zip(axes.flat,["comfort_pct","temp_rmse_c","energy_kwh_change_pct","peak_energy_kwh_change_pct"]):
                ax.plot(rows.scenario+offset,rows[col],marker=marker,ls=":" if seed else "-",color=color,alpha=.85,label=label if seed==0 else None)
    for ax,title in zip(axes.flat,["Comfort (%)", "Temperature RMSE (°C)", "Energy change vs matched S1 (%)", "Peak energy change vs matched S1 (%)"]):
        ax.set(xticks=[1,2,3,4],xlabel="Scenario",ylabel=title);ax.grid(alpha=.2)
    axes[0,0].set_ylim(0,102);axes[0,0].legend(fontsize=8)
    axes[1,0].axhline(0,color="grey",lw=.7);axes[1,1].axhline(0,color="grey",lw=.7)
    fig.suptitle("March pilot: 4 houses; circles seed 0, triangles seed 1\nWithin-study comparisons; histories and budgets differ across studies")
    fig.savefig(HERE/"power_pilots.png",dpi=150);plt.close(fig)


def reward_plot():
    e=np.linspace(-1.5,1.5,601); h=np.maximum(abs(e)-.5,0)
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    ax.axvspan(-.5,.5,color="grey",alpha=.12)
    for reward,label in [(np.exp(-.5*e**2)-.1*h,"Original Gaussian"),(1-.2*e**2-4*h**2,"Initial MSE: 0.2 / 4"),
                         (1-e**2-4*h**2,"Thermal learning: 1 / 4"),(1-.2*e**2-40*h**2,"Band-focused trial: 0.2 / 40")]:
        ax.plot(21+e,reward,label=label)
    ax.set(xlabel="Indoor temperature (°C)",ylabel="Temperature reward per house",ylim=(-2,1.1))
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.savefig(HERE/"reward_curves.png",dpi=150);plt.close(fig)


def learning_plot():
    studies=["comfort_finetune","comfort_band","comfort_residual"]
    fig,axes=plt.subplots(3,4,figsize=(15,9),layout="constrained")
    for i,study in enumerate(studies):
        for j,scenario in enumerate((1,2,3,4)):
            ax=axes[i,j];found=False
            for seed,style in [(0,"-"),(1,"--")]:
                path=REPO/f"runs/{study}/seed{seed}/agents/4h_s{scenario}.csv"
                if not path.exists():continue
                curve=pd.read_csv(path)
                if not len(curve):continue
                found=True
                ax.plot(curve.timesteps/1e6,curve.mean_reward.rolling(10,min_periods=1).mean(),ls=style,label=f"seed {seed}")
            if not found:ax.text(.5,.5,"Not trained",ha="center",va="center",transform=ax.transAxes)
            ax.set_title(f"S{scenario}");ax.grid(alpha=.2)
            if j==0:ax.set_ylabel(STUDIES[study]+"\nRaw reward")
            if i==2:ax.set_xlabel("Additional steps (millions)")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Fine-tuning curves: ten-batch average, physical reward before learner scaling\nTraining weather changes through time; these curves are not held-out performance")
    fig.savefig(HERE/"finetune_learning.png",dpi=150);plt.close(fig)


def holdout_plot(data):
    if "holdout" not in data.split.values:
        return
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for seed in (0,1):
        run=REPO/f"runs/comfort_history/seed{seed}"
        for mode,color in [("mean","#39729a"),("sampled","#b36e35")]:
            path=run/f"evaluation/holdout/{mode}/trajectory_4h_s1.npz"
            if not path.exists():continue
            tr=dict(np.load(path));days=np.arange(min(7*96,len(tr["reward"])))/96
            temperatures=tr["temperatures"][:len(days)]
            axes[0,seed].fill_between(days,temperatures.min(1),temperatures.max(1),color=color,alpha=.13)
            axes[0,seed].plot(days,temperatures.mean(1),color=color,label=mode,lw=.8)
            axes[1,seed].plot(days,tr["total_power"][:len(days)]/1000,color=color,lw=.7)
        axes[0,seed].axhspan(20.5,21.5,color="#93b987",alpha=.2)
        axes[0,seed].set(title=f"Seed {seed}",ylabel="Mean indoor temperature (°C)")
        axes[1,seed].set(xlabel="Days since December 1",ylabel="Cluster power (kW)")
        for ax in axes[:,seed]:ax.grid(alpha=.2)
    axes[0,0].legend();fig.suptitle("Frozen thermal policy: first week of the final December check\nStartup included; lines average four houses, shaded ranges span the houses")
    fig.savefig(HERE/"holdout_thermal_week.png",dpi=150);plt.close(fig)


def generalization(data):
    baseline=pd.read_csv(HERE/"baseline_diagnostics.csv")
    path=HERE/"original_holdout_metrics.csv"
    if path.exists():baseline=pd.concat([baseline,pd.read_csv(path)],ignore_index=True)
    baseline=baseline[baseline.controller.eq("Gaussian")]
    learned=data[data.study.eq("comfort_history")&data.scenario.eq(1)&data.action_mode.isin(["mean","sampled"])]
    columns=["comfort_pct","temp_rmse_c","mean_temp"]
    result=learned.merge(baseline,on=["seed","split","action_mode"],suffixes=("_history","_gaussian"))
    selected=["seed","split","action_mode"]+[f"{c}_{method}" for c in columns for method in ("gaussian","history")]
    result[selected].to_csv(HERE/"temperature_generalization.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for i,mode in enumerate(("mean","sampled")):
        for j,metric in enumerate(("comfort_pct","temp_rmse_c")):
            ax=axes[i,j]
            for method,color,offset in [("gaussian","#7c8ca2",-.12),("history","#39729a",.12)]:
                for seed,marker in [(0,"o"),(1,"^")]:
                    rows=result[result.action_mode.eq(mode)&result.seed.eq(seed)].set_index("split")
                    periods=[s for s in ("validation","test","holdout") if s in rows.index]
                    x=np.array([("validation","test","holdout").index(s) for s in periods])+offset
                    ax.plot(x,rows.loc[periods,f"{metric}_{method}"],color=color,marker=marker,
                        ls="-" if seed==0 else ":",label=method if seed==0 else None)
            ax.set(xticks=[0,1,2],xticklabels=["March\nselection","Apr–Nov\nexploratory","December\nfinal check"],
                   ylabel=f"{mode} actions: "+("Comfort (%)" if j==0 else "RMSE (°C)"));ax.grid(alpha=.2)
            if j==0:ax.set_ylim(0,103)
    axes[0,0].legend();fig.suptitle("Saved Gaussian vs retained thermal policy: circles seed 0, triangles seed 1\nFour houses; history has 2M additional steps and a changed observation")
    fig.savefig(HERE/"temperature_generalization.png",dpi=150);plt.close(fig)
    return result[selected]


def main():
    data=read_metrics(); counts=inventory(); paired=common_objective(data);per_house(data)
    plot_pilots(data);reward_plot();learning_plot();holdout_plot(data);general=generalization(data)
    calibrations=json.loads((HERE/"selection.json").read_text())["decisions"]
    for name in ("warm_start","centered_reward","thermal_history","thermal_history_2m"):
        path=HERE/f"{name}_selection.json"
        if path.exists():calibrations.append(json.loads(path.read_text()))
    calibration=pd.DataFrame(calibrations)
    calibration.to_csv(HERE/"calibration_attempts.csv",index=False)
    lines=["# Reward and training diagnosis", "",
           "The initial MSE recipe was stopped. Thermal control improved strongly on March and April–November with a better observation and additional training, but the fresh December check exposed remaining cold-weather weakness. Power/forecast training failed repeatable paired checks, so wider house-count/seed expansion was stopped. Completed results and failed trials are retained separately.", "",
           "## What was wrong", "",
           "1. **The first reward was weak near the comfort boundary.** With error `e=T−21` and `h=max(abs(e)−0.5,0)`, the old temperature reward was `exp(−0.5*e²)−0.1*h`. The initial replacement was `1−0.2*e²−4*h²`. At 21.6 °C those give 0.8253 and 0.8880 respectively, so the new reward tolerated that small violation more readily. At 22 °C they give 0.5565 and −0.2. A larger penalty far outside the band did not imply a larger penalty at its edge.", "",
           "2. **The critic was poorly conditioned.** In the failed four-house seed-0 MSE policy, the saved critic was almost constant (value std about 0.000012) and its last hidden layer was fully saturated at absolute activations above 0.99. Numerical reward scaling improved fitting diagnostics but did not restore satisfactory control. This is evidence of an optimization problem, not proof that reward scale alone caused the failure.", "",
           "3. **The original state omitted useful thermal history.** It observed individual indoor temperatures, outdoor temperature and aggregate powers, but no previous signed house actions or indoor temperatures. Hidden wall temperatures can require very different actions for the same room temperature. In a constructed example at room 21 °C/outdoor 0 °C, holding 21 °C requires an action of 0.320 with 13 °C walls and 0.088 with 18 °C walls. This establishes possible state ambiguity, not its frequency.", "",
           "4. **The old scenario 4 was effectively scenario 2.** Archived S4 weights matched S2 and did not receive a forecaster. Corrected S4 now loads the LSTM and observes eight normalized powers over the next two hours. S3 observes peak margin and timing. Current indoor temperatures remain separate for every house in every scenario; there is no scenario 5.", "",
           "5. **Extra power training can weaken a good controller.** Full-network fine-tuning sometimes worsened temperature control or raised consumption. Comparisons therefore include an equally trained S1 control and the unchanged starting thermal policy. Improvement against a weakened S1 alone is insufficient.", "",
           "Lower variation does not guarantee comfort: persistent house-specific biases matter too. The frozen-network trial's seed-0 cluster mean was 21.005 °C, but one house averaged +0.573 °C above setpoint. Its comfort fell to 81.14% even with the base network frozen. `temperature_error_decomposition.csv` separates within-house variance from squared house biases; `final_metrics_by_house.csv` exposes each house rather than hiding it in the cluster mean.", "",
           "The later tightly controlled fine-tuning runs had final training-batch critic explained variance around 0.94–0.97. Their lack of power improvement therefore cannot simply be attributed to the original collapsed-critic symptom. The privileged reference's objective gain is only about 0.0007 with `(1,4)` and 0.0037 with `(0.2,40)`; ordinary temperature-control errors can easily outweigh that opportunity. This is a measured scale comparison, not a proof of a unique optimizer failure.", "",
           "A simple integral thermostat achieved 99.8% March comfort and 99.97% April–November comfort. A wall-state oracle reached 100% in those periods. The cold 2015 training period had 65 quarter-hours at full heating below 20.5 °C (0.25%, minimum 19.46 °C for the greedy oracle). Limited cold-weather capacity cannot explain the original broad failure. Simulator physics and capacity were retained.", "",
           "## Reward and training changes", "",
           "All quadratic variants use `mean(1−a*e²−b*h²)`. This is continuous with a continuous first derivative at the comfort edges; the squared hinge has zero extra slope exactly at the edge and increases curvature outside. Negative rewards are allowed. Tested `(a,b)` pairs were `(0.2,4)` initially, `(1,4)` for thermal learning, and `(0.2,40)` to allow in-band flexibility while sharply penalizing excursions. They are distinct recorded configurations, not silently changed historical results.", "",
           "![Reward curves](reward_curves.png)", "",
           "The power term remains `−factor*P*5e−5/n`, with factor 1 above the training-profile threshold and 0.7 below it. S1 has no power penalty. S2–S4 share the power penalty; only S3/S4 receive forecasts. Learning on `(raw_reward−1)*0.01` improves numerical conditioning without changing the optimal continuing discounted objective. Reported rewards are unscaled.", "",
           "The successful thermal policy observes current/previous indoor temperatures, previous signed actions, outdoor temperature, powers and a daily sine/cosine clock. Indoor temperatures are encoded as `(T−21)/5`. It starts from the saved Gaussian actor with an affine input conversion, zero weights on new features and a fresh critic, then receives two million additional requested steps. The neural architecture remains two 32-unit hidden layers. No wall-state input or fixed feedback controller is used by this policy. Its gains combine state, initialization, conditioning and more training; this is not a reward-only causal comparison.", "",
           "The prototype-to-library port reproduced every March observation, temperature, power and reward exactly for both seeds and both action modes. Resuming from per-batch checkpoints also matches uninterrupted training exactly. Checkpoints include actor, critic, optimizer, random generators, simulator state and observation.", "",
           "### Calibration record", "",
           "All candidates used four houses and seeds 0/1. `passed` below means the March comfort gate only. Thermostat-based candidates inherited a hand-coded prior and did not pass the later power-benefit check. Most candidates used 1M requested steps; history +2M is a continuation to 2M. Gaussian warm starts also have the saved model's earlier 1M. These are sequential diagnostic trials, not independent confirmatory comparisons.", "",
           table(calibration,["variant","passed","minimum_mean_comfort_pct","mean_validation_rmse_c"]), "",
           "## Temperature recovery", "",
           "March 2016 only." + (REPO/"docs/reports/temperature_recovery.md").read_text(encoding="utf-8").split("March 2016 only.",1)[-1], "",
           "The reduction in per-house temporal standard deviation averages about 63% for mean actions and 42% for sampled actions on March, relative to the reused Gaussian policies. Lower within-house variation is established here; these percentages include all the changes and extra training above.", "",
           "## Power/forecast pilot", "",
           "`comfort_history` starts every branch from the same prepared Gaussian policy for a matched +2M budget; S3/S4 were deferred after unconvincing S2 results. The two full fine-tuning studies instead share the completed +2M thermal actor, use a fresh critic and initial action std 0.005, and give every scenario a further 1M steps including S1. The frozen-network prototype retains the learned thermal actor and trains a bounded ±0.02 neural mean correction. It changes the policy parameterization and remains an experimental runner unless explicitly promoted. Its frozen weights are checked exactly.", "",
           "![Power pilots](power_pilots.png)", "",
           "![Fine-tuning learning curves](finetune_learning.png)", "",
           "March mean-action measurements, four houses. Changes use the same study/seed S1 and its threshold. Different studies have different S1 profiles, so peak percentages are not directly comparable across studies.", ""]
    mean=data[(data.split=="validation")&(data.action_mode=="mean")]
    lines.append(table(mean,["study","seed","scenario","comfort_pct","temp_rmse_c","mean_temp","energy_kwh_change_pct","peak_energy_kwh_change_pct"]))
    lines += ["", "The same power-penalized objective is applied to S1 when comparing reward. Raw S1 temperature-only reward cannot be directly compared to S2–S4 reward. Positive gains must survive excluding the first day as well as including startup. See `final_paired_objectives.csv` and each fine-tuning study's `results/initial_policy_comparison.csv`.", "",
              "The March comfort gate requires each seed to have mean-action comfort ≥80%, RMSE ≤0.5 °C, absolute mean-temperature bias ≤0.2 °C, and sampled comfort ≥60%. Expansion also requires at least one power scenario to improve the common objective on both seeds, including after day one, and reduce energy by >0.1% or peak energy by >1% on both. These are engineering pilot gates, not significance tests. Passing against the extra-trained control must also withstand the unchanged-initial-policy comparison.", "",
              "## Forecast delivery and quality", ""]
    forecasts=[]
    for name in STUDIES:
        path=REPO/"runs"/name/"results/forecast_diagnostics.csv"
        if path.exists() and path.stat().st_size>2:
            frame=pd.read_csv(path);frame.insert(0,"study",name);forecasts.append(frame)
    if forecasts:
        forecast=pd.concat(forecasts,ignore_index=True);forecast.to_csv(HERE/"final_forecast_diagnostics.csv",index=False)
        part=forecast[(forecast.split=="validation")&(forecast.action_mode=="mean")]
        lines += [table(part,["study","seed","scenario","online_mape_pct","persistence_mape_pct"]), "",
                  "Online errors compare each eight-step forecast against the subsequent realized closed-loop power. Persistence repeats the current power. Action changes when forecast inputs are shuffled demonstrate that trained S4 uses those inputs; this is a sensitivity diagnostic, not evidence of control benefit. The forecast load distribution also changes with the controller.", ""]
    lines += ["Forecasters were reused only after new 2015-profile validation achieved MAPE ≤7.5% and beat persistence; source/checks are in each forecaster JSON. No 2016 data fitted a forecaster. As in the existing implementation, lag selection and scaling use the full 2015 profile, so the 2015 validation split is not a completely isolated preprocessing holdout.", "",
              "## Feasibility reference", "",
              "A separate model-based one-step reference uses privileged wall state and the exact simulator. It chooses a common next temperature within 20.5–21.5 °C, accounts for load-noise distribution without observing future noise, and compares with holding 21 °C. On March it keeps 100% comfort. With `(1,4)`, peak energy falls 3.56–3.75%; with `(0.2,40)`, it falls 12.41–12.69% and energy falls about 0.43%. These are peak-energy reductions, not peak-power reductions. This establishes room for improvement in this simulator/objective, and is neither a fair RL competitor nor an optimal-control bound. See `model_reference.csv`.", "",
              "## Final frozen evaluations", ""]
    final=data[(data.split=="holdout")&(data.action_mode.isin(["mean","sampled"]))]
    if len(final):
        lines += ["All candidates and configurations were hashed in `frozen_final_evaluation.json` before December evaluation. No further tuning used this period. December 1–24 2016 includes startup and is a final generalization check; April–November results remain exploratory because they had already been viewed.", "",
                  "The retained thermal S1 policy achieved mean-action comfort **71.06%/85.81%** in December, versus **21.10%/3.88%** for the saved Gaussian models. Its RMSE was **0.645/0.491 °C**, versus **1.843/1.723 °C**. This is substantial improvement, but it fails the March engineering gates in winter; it is not an all-season solution. Sampled comfort was **60.28%/74.60%**. No extra training was launched to fit this final check.", "",
                  "![Temperature generalization](temperature_generalization.png)", "",
                  table(final,["study","seed","scenario","action_mode","comfort_pct","temp_rmse_c","mean_house_temporal_std_c","energy_kwh_change_pct","peak_energy_kwh_change_pct"]),"",
                  "![December thermal-policy week](holdout_thermal_week.png)", ""]
        winter=HERE/"winter_policy_diagnostics.csv"
        if winter.exists():
            lines += ["### Winter diagnosis without retraining", "",
                      "December is much colder: 20.83% of intervals are below −10 °C, versus 1.15% in the April–December 2015 training period and 2.15% in March. Its minimum is −24.9 °C, below the training minimum −21.8 °C. This establishes a colder regime and some extrapolation, not a complete causal explanation.", "",
                      "A separate wall-state oracle achieved 96.27% December comfort, with 344 full-heating cold house-intervals and minimum 19.03 °C. Capacity matters, but is not sufficient to explain the learned-policy gap. At the learned policy's visited states, 2,294 of seed 0's 2,667 violations and 947 of seed 1's 1,308 violations had a feasible one-step action into the comfort band, using exact physics and current weather. The remaining 373/361 violations were one-step infeasible at those visited states. This privileged counterfactual does not prove that earlier preheating could not avoid them. The learned policy has substantial control error beyond immediate heating limits.", "",
                      "Weather coverage, replay classification and the oracle trajectory are saved in `weather_coverage.csv`, `winter_policy_diagnostics.csv`, `oracle_holdout_metrics.csv` and `oracle_holdout.npz`. These checks explain the final evaluation; they did not change the policy or select a new method.", ""]
    else:lines += ["Final frozen evaluations are not complete. No December result is claimed here.",""]
    lines += ["## Decisions and coverage", ""]
    decision=HERE/"final_decision.json"
    if decision.exists():
        record=json.loads(decision.read_text())
        lines += [record["decision"],"",record["reason"],""]
    else:lines += ["The wider matrix remains stopped pending the last diagnostic pilot. This report contains only completed policies.",""]
    coverage=counts.groupby(["study","status"]).size().rename("policies").reset_index()
    lines += [table(coverage,["study","status","policies"],0), "",
              "The revised-method diagnostic uses **four houses, seeds 0 and 1**. The requested 1/2/6-house and additional-seed expansion was not silently completed. Earlier initial-MSE runs at other sizes are preserved under `comfort_mse_all_houses` but are not validation of the repaired method. Partial/deferred curves are not completed scenario results. `final_run_inventory.csv` records exact completed artifacts and logged steps.", "",
              "## Reuse, reproducibility and limits", "",
              "The two earlier Gaussian S1 controls were unnecessarily rerun; their actor/critic arrays match the existing four-house archives bit-for-bit. Later diagnostics replayed those saved policies rather than retraining them. Existing files/configurations were preserved. A runtime reload interrupted unfinished weaker-feedback S3/S4 near 885k steps; those partial files were archived and that failed recipe retired. New training has atomic exact-resume checkpoints. Detailed source changes and the final test result are recorded in `docs/reward_diagnosis.md`. Reports, figures and summary measurements are versioned; full checkpoints and trajectories remain local.", "",
              "Validation was used repeatedly and may favor selected methods. Two seeds support diagnosis, not a robust scenario ranking. Mean actions and sampled actions are reported separately; the historical CLI default remains sampled. Full-period comfort counts all houses/intervals and includes cold-wall startup. Per-house temporal std excludes persistent between-house differences. Peak energy includes the whole load during threshold-exceeding intervals; excess peak energy counts only power above threshold. Maximum/P95 power, outside-band degree-hours, extrema, total energy and peak duration are in the metric CSVs. Physics retains the original model's documented resistance quirk, so these are simulator results.", "",
              "Rebuild this document and figures with `.venv/Scripts/python.exe scripts/reward_diagnosis/final_report.py`. It reads saved artifacts and never trains a model. `final_metrics_by_seed.csv`, `final_metrics_by_house.csv`, `final_paired_objectives.csv`, `final_forecast_diagnostics.csv`, per-run configs, learning curves and saved trajectories provide the underlying measurements."]
    lines[1:1] = ["", "[Documentation index](../README.md) · [Diagnosis summary](../reward_diagnosis.md)", "",
                  "Figures and [measurement tables](measurements/) are included with this report. Full model checkpoints and raw trajectories remain in the local `runs/` directories."]
    destination = REPO / "docs/reports/reward_diagnosis.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figures = destination.parent / "figures"
    figures.mkdir(exist_ok=True)
    document = "\n".join(lines) + "\n"
    for name in re.findall(r"!\[[^\]]*\]\((?:figures/)?([^/()]+\.png)\)", document):
        shutil.copyfile(HERE / name, figures / name)
    document = re.sub(r"(!\[[^\]]*\]\()([^/()]+\.png)(\))", r"\1figures/\2\3", document)
    measurements = destination.parent / "measurements"
    measurements.mkdir(exist_ok=True)
    names = ["final_metrics_by_seed.csv", "final_metrics_by_house.csv", "final_paired_objectives.csv",
             "final_forecast_diagnostics.csv", "final_run_inventory.csv", "calibration_attempts.csv",
             "calibration_metrics.csv", "baseline_diagnostics.csv", "original_holdout_metrics.csv",
             "recovery_metrics.csv", "recovery_summary.csv", "temperature_generalization.csv",
             "temperature_error_decomposition.csv", "model_reference.csv", "weather_coverage.csv",
             "winter_policy_diagnostics.csv", "oracle_holdout_metrics.csv", "final_decision.json",
             "winter_check_decision.json", "final_verification.json", "frozen_final_evaluation.json"]
    for name in names:
        shutil.copyfile(HERE / name, measurements / name)
    destination.write_text(document, encoding="utf-8")
    print(destination)


if __name__=="__main__":main()
