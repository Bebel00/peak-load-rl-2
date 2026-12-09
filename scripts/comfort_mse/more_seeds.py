"""After seeds 0/1, run seeds 2/3 and combine the saved results without retraining 0/1."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __name__ == "__main__":
    pilot = (Path(__file__).resolve().parents[2] / "runs/comfort_mse")
    repo = pilot.parents[1]
    first = repo / "runs/comfort_mse_all_houses"
    more = repo / "runs/comfort_mse_more_seeds"
    combined = repo / "runs/comfort_mse_four_seeds"
    while not (first / "results/report.md").exists():
        if "Traceback (most recent call last)" in (pilot / "full_sweep.log").read_text(errors="replace"):
            raise RuntimeError("Seeds 0/1 failed; check the sweep log")
        time.sleep(10)

    from peakrl import experiment
    from peakrl.cli import _parallel
    reference = json.loads((first / "seed0/config.json").read_text())
    runs = [(more / f"seed{s}", s) for s in (2, 3)]
    for run, seed in runs:
        experiment.prepare_run(run)
        if json.loads((run / "config.json").read_text()) != reference:
            raise ValueError("Reward settings changed; keep the experiments separate")
    tasks = [(run, n, 1, 1_000_000, seed) for run, seed in runs for n in (1, 2, 4, 6)
             if not experiment.agent_path(run, n, 1).exists()]
    if tasks:
        _parallel(6, experiment.train, tasks)
    (more / "baselines_ready.txt").write_text("complete\n")
    subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("check_forecasters.py")), "--run", str(more),
                    "--seeds", "2", "3", "--houses", "1", "2", "4", "6"], check=True)
    subprocess.run([sys.executable, "-u", "scripts/run_seeds.py", "--run", str(more),
                    "--seeds", "2", "3", "--houses", "1", "2", "4", "6",
                    "--timesteps", "1000000", "--jobs", "6"], check=True)

    settings = json.loads((first / "experiment.json").read_text())
    other = json.loads((more / "experiment.json").read_text())
    for key in ("houses", "scenarios", "timesteps", "test_steps"):
        if settings[key] != other[key]:
            raise ValueError(f"Experiments differ in {key}")
    for source in (first, more):
        for run in sorted(source.glob("seed*")):
            shutil.copytree(run, combined / run.name, dirs_exist_ok=True)
    settings["seeds"] = [0, 1, 2, 3]
    (combined / "experiment.json").write_text(json.dumps(settings, indent=2))
    sys.path.insert(0, str(repo / "scripts"))
    from summarize_runs import summarize
    summarize(combined)
    print(f"Four-seed report: {combined / 'results/report.md'}", flush=True)
