"""Temperature-only comparison using cached trajectories, with no new training or rollouts."""
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from peakrl.report import metrics

HERE=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
METHODS=[("Gaussian",None),("initial_MSE",None),("thermal_history","+1M history"),("thermal_history_2m","+2M history")]

rows=[]
for method,label in METHODS:
    for seed in (0,1):
        for mode in ("mean","sampled"):
            path=HERE/f"{method}_seed{seed}_validation_{mode}.npz" if label is None else HERE/f"{method}/seed{seed}/validation/validation_{mode}.npz"
            tr=dict(np.load(path));values=metrics(tr,np.inf)
            rows.append(dict(controller=method,seed=seed,action_mode=mode,
                mean_house_temporal_std_c=float(tr["temperatures"].std(axis=0).mean()),
                **{k:values[k] for k in ("comfort_pct","temp_rmse_c","mean_temp","std_temp","outside_degree_hours_per_house","min_temp_c","max_temp_c")}))
df=pd.DataFrame(rows);df.to_csv(HERE/"recovery_metrics.csv",index=False)
cols=["comfort_pct","temp_rmse_c","mean_house_temporal_std_c","mean_temp","std_temp"]
df.groupby(["controller","action_mode"])[cols].agg(["mean","std"]).to_csv(HERE/"recovery_summary.csv")
fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
labels=["Saved\nGaussian","Initial\nMSE","History\n+1M","History\n+2M"]
colors=["#4267a0","#dd8452","#55a868","#9370b0"]
for row,mode in enumerate(("mean","sampled")):
    for ax,column,title in zip(axes[row],["comfort_pct","mean_house_temporal_std_c"],["Comfort (%)","Mean per-house temporal std (°C)"]):
        for i,((method,_),color) in enumerate(zip(METHODS,colors)):
            values=df[(df.controller==method)&(df.action_mode==mode)].sort_values("seed")[column]
            ax.bar(i,values.mean(),color=color,alpha=.6)
            ax.scatter([i-.07,i+.07],values,color="black",s=25,zorder=3)
        ax.set(xticks=range(4),xticklabels=labels,ylabel=title,title=f"{mode.capitalize()} actions")
        ax.grid(axis="y",alpha=.2)
fig.suptitle("Four-house S1: March validation, seeds 0 and 1; startup included")
fig.savefig(HERE/"comfort_recovery.png",dpi=150);plt.close(fig)
text=["## Temperature recovery", "", "March 2016 only. Each row is mean ± sample standard deviation over seeds 0 and 1. "
      "The Gaussian models are reused. History candidates add state features, reset the critic and fine-tune those models; "
      "their extra budgets are shown, so this is not a reward-only comparison. All startup intervals are included.","",
      "| Method | Actions | Comfort (%) | RMSE (°C) | Per-house temporal std (°C) |",
      "|---|---|---|---|---|"]
for method,label in METHODS:
    for mode in ("mean","sampled"):
        part=df[(df.controller==method)&(df.action_mode==mode)]
        cells=[f"{part[c].mean():.3f} ± {part[c].std():.3f}" for c in ("comfort_pct","temp_rmse_c","mean_house_temporal_std_c")]
        text.append(f"| {label or method} | {mode} | "+" | ".join(cells)+" |")
text += ["", "![Temperature recovery](figures/comfort_recovery.png)","",
         "Per-house temporal standard deviation measures variation within each house before averaging; "
         "it does not mix persistent temperature differences between houses into the variation metric."]
text[1:1] = ["", "[Documentation index](../README.md) · [Diagnosis summary](../reward_diagnosis.md)", "",
             "Figures and [measurement tables](measurements/) are included with this report. Full model checkpoints and raw trajectories remain in the local `runs/` directories."]
destination=Path(__file__).resolve().parents[2]/"docs/reports"
(destination/"figures").mkdir(parents=True,exist_ok=True)
shutil.copyfile(HERE/"comfort_recovery.png",destination/"figures/comfort_recovery.png")
(destination/"temperature_recovery.md").write_text("\n".join(text)+"\n",encoding="utf-8")
print(df.to_string(index=False))
