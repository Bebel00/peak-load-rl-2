# peakrl

Reinforcement learning for heating control and peak-load reduction in residential houses,
based on Taboga, Bellahsen and Dagdougui (2020).

**Start with the [documentation index](docs/README.md).** It links every guide and saved report.

## Where things belong

| Folder | Purpose |
|---|---|
| [docs/](docs/README.md) | Explanations, project map, experiment conclusions and report links |
| [src/peakrl/](src/peakrl) | Simulator, agents, training, forecasting and evaluation |
| [scripts/](scripts) | Experiment and reporting commands; historical diagnostic runners |
| [tests/](tests) | Regression tests and original-code comparison fixtures |
| [data/](data) | Weather and occupant inputs |
| [reference/](reference) | Original 2019 models and paper comparison results |
| [pretrained/](pretrained) | Models retrained with this implementation, seeds 0–2 |
| [previous_run_results/](previous_run_results) | Earlier scenario experiments |
| [runs/](runs) | Local experiment outputs and frozen checkpoints; ignored by Git |

See the [file guide](docs/project_structure.md) for each module, experiment and artifact type.

## Quick start

Run these commands from the repository root:

```bash
uv sync
uv run peakrl --help
uv run pytest
```

To evaluate saved paper agents: `uv run peakrl evaluate --run reference`.
For training commands, methodology, results and citation, see [Reproduction](docs/reproduction.md).

## Current result

The retained thermal-history S1 policies improved comfort on four houses, seeds 0 and 1.
Power/forecast pilots did not establish a consistent benefit, and the final winter check
still failed the comfort gates. See the [diagnosis summary](docs/reward_diagnosis.md)
and [full report](docs/reports/reward_diagnosis.md).
