"""Command line: ``peakrl reproduce | train | forecast | evaluate`` (see README)."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from . import experiment
from .env import TEST_STEPS


def _worker_init():
    import torch

    torch.set_num_threads(1)  # one core per job: the networks are tiny


def _parallel(jobs: int, function, tasks: list[tuple]):
    """Run ``function(*task)`` for every task, ``jobs`` at a time, printing each result."""
    with ProcessPoolExecutor(min(jobs, len(tasks)), mp_context=get_context("spawn"), initializer=_worker_init) as pool:
        for future in as_completed([pool.submit(function, *task) for task in tasks]):
            print(future.result(), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="peakrl", description=__doc__)
    parser.add_argument("command", choices=["reproduce", "train", "forecast", "evaluate"])
    parser.add_argument("--run", type=Path, default=Path("runs/default"), help="run directory (use 'reference' for the 2019 agents)")
    parser.add_argument("--houses", type=int, nargs="+", default=list(experiment.CLUSTERS), help="cluster sizes")
    parser.add_argument("--scenarios", type=int, nargs="+", default=list(experiment.SCENARIOS), choices=experiment.SCENARIOS)
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="training steps per agent")
    parser.add_argument("--test-steps", type=int, default=TEST_STEPS, help="length of the test (15-min steps from 2016-04-01)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="parallel processes")
    parser.add_argument("--reward", type=str, default="legacy", help="'legacy' or 'quadratic', for the reward shape (see README.md and NewScenarios.md)")
    parser.add_argument("--center-returns", action=argparse.BooleanOptionalAction, default=True,
                        help="subtract a running mean of the training rewards (default: on)")
    parser.add_argument("--normalize-returns", action=argparse.BooleanOptionalAction, default=True,
                        help="divide the training rewards by a running std of the returns (default: on)")
    args = parser.parse_args(argv)
    run, houses = args.run, args.houses

    def train(scenarios):
        _parallel(args.jobs, experiment.train, [(run, n, s, args.timesteps, args.seed, args.reward, args.center_returns, args.normalize_returns)
                                                  for s in scenarios for n in houses])

    def forecast():
        _parallel(args.jobs, experiment.forecast, [(run, n, args.seed) for n in houses])

    def evaluate():
        from .report import report

        _parallel(args.jobs, experiment.evaluate, [(run, n, args.seed, args.test_steps, args.reward) for n in houses])
        print(report(run))
        print(f"Results written to {run / 'results'}")

    if args.command == "reproduce":
        train([1])
        forecast()
        # to take in account args passed
        train([s for s in args.scenarios if s != 1])
        evaluate()
    elif args.command == "train":
        train(args.scenarios)
    elif args.command == "forecast":
        forecast()
    else:
        evaluate()


if __name__ == "__main__":
    main()
