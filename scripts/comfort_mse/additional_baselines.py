"""Train the other cluster baselines while the four-house pilot finishes."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
from pathlib import Path
from peakrl import experiment
from peakrl.cli import _parallel

if __name__ == "__main__":
    root = (Path(__file__).resolve().parents[2] / "runs") / "comfort_mse_all_houses"
    runs = [(root / f"seed{s}", s) for s in (0, 1)]
    for run, seed in runs:
        experiment.prepare_run(run)
    tasks = [(run, n, 1, 1_000_000, seed) for run, seed in runs for n in (1, 2, 6)
             if not experiment.agent_path(run, n, 1).exists()]
    if tasks:
        _parallel(2, experiment.train, tasks)
    (root / "baselines_ready.txt").write_text("complete\n")
