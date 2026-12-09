"""Run the same experiment for a few seeds; keep each seed in its own directory."""

import argparse
import json
import os
from pathlib import Path

# Set before numpy/torch imports, including in spawned workers.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

from peakrl import experiment
from peakrl.cli import _parallel
from peakrl.report import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--houses", nargs="+", type=int, default=[1, 2, 4, 6])
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    settings = {"seeds": args.seeds, "houses": args.houses, "timesteps": args.timesteps,
                "scenarios": list(experiment.SCENARIOS), "test_steps": experiment.TEST_STEPS}
    manifest = args.run / "experiment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Run settings changed; choose a new output directory")
    manifest.write_text(json.dumps(settings, indent=2))
    runs = [(args.run / f"seed{seed}", seed) for seed in args.seeds]
    for run, _ in runs:
        experiment.prepare_run(run)

    for scenarios in ([1], [2, 3, 4]):
        tasks = [(run, n, s, args.timesteps, seed) for run, seed in runs for n in args.houses
                 for s in scenarios if not experiment.agent_path(run, n, s).exists()]
        if tasks:
            _parallel(args.jobs, experiment.train, tasks)
        if scenarios == [1]:
            tasks = [(run, n, seed) for run, seed in runs for n in args.houses
                     if not (run / "forecasters" / f"{n}h.npz").exists()]
            if tasks:
                _parallel(args.jobs, experiment.forecast, tasks)
    _parallel(args.jobs, experiment.evaluate, [(run, n, seed) for run, seed in runs for n in args.houses])
    for run, _ in runs:
        report(run)
    from summarize_runs import summarize
    summarize(args.run)


if __name__ == "__main__":
    main()
