"""Finish the four-house pilot, then reuse it in the full cluster-size comparison."""
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __name__ == "__main__":
    pilot = (Path(__file__).resolve().parents[2] / "runs/comfort_mse")
    root = pilot.parent / "comfort_mse_all_houses"
    while not (pilot / "results" / "report.md").exists() or not (root / "forecasters_checked.txt").exists():
        if "Traceback (most recent call last)" in (pilot / "run.log").read_text(errors="replace"):
            raise RuntimeError("The pilot failed; check its log before continuing")
        if (root / "baselines.log").exists() and "Traceback (most recent call last)" in (root / "baselines.log").read_text(errors="replace"):
            raise RuntimeError("The extra baselines failed; check their log")
        if (root / "forecaster_reuse.log").exists() and "Traceback (most recent call last)" in (root / "forecaster_reuse.log").read_text(errors="replace"):
            raise RuntimeError("Forecaster validation failed; check its log")
        time.sleep(10)
    for seed in (0, 1):
        source = pilot / f"seed{seed}"
        target = root / f"seed{seed}"
        for name in ("agents", "profiles", "forecasters", "results"):
            shutil.copytree(source / name, target / name, dirs_exist_ok=True)
        shutil.copyfile(source / "config.json", target / "config.json")
    shutil.copyfile(pilot / "git_commit.txt", root / "git_commit.txt")
    subprocess.run([sys.executable, "-u", "scripts/run_seeds.py", "--run", str(root),
                    "--seeds", "0", "1", "--houses", "1", "2", "4", "6",
                    "--timesteps", "1000000", "--jobs", "6"], check=True)
    for name in ("legacy_baseline_metrics.csv", "baseline_comfort_by_house.csv", "reward_curve.png"):
        shutil.copyfile(pilot / "results" / name, root / "results" / name)
