from pathlib import Path
import csv
import json
import shutil

root=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
repo=root.parents[1]
backup=root/"interrupted_20261209_0118"
rows=[]
for family,scenarios in ((repo/"runs/comfort_validated",(3,4)),(root/"thermal_history",(1,))):
    for seed in (0,1):
        for scenario in scenarios:
            run=family/f"seed{seed}"
            curve=run/f"agents/4h_s{scenario}.csv"
            if not curve.exists():continue
            for src in (curve,run/f"training_diagnostics/4h_s{scenario}.csv",run/"config.json"):
                dest=backup/src.relative_to(repo)
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():shutil.copy2(src,dest)
            with curve.open() as stream:data=list(csv.DictReader(stream))
            rows.append(dict(run=str(run.relative_to(repo)),scenario=scenario,
                             last_logged_step=int(data[-1]["timesteps"]),saved_agent=(run/f"agents/4h_s{scenario}.npz").exists(),
                             decision="restart with checkpoints" if scenario==1 else "retire weaker recipe; do not repeat unfinished training"))
(backup/"interruption.json").write_text(json.dumps(rows,indent=2))
(repo/"runs/comfort_validated/STOPPED.txt").write_text("Execution-runtime reload interrupted S3/S4 before final checkpoints existed. Partial curves were preserved. S1/S2 and forecasters are complete. The recipe failed its S2 learning-value check, and stronger numerical/state candidates are under test, so the interrupted forecasting runs were not repeated. No other houses or seeds were trained.\n")
print(json.dumps(rows,indent=2))
