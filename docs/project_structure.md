# Project structure and file guide

[Documentation index](README.md)

Run commands from the repository root. Explanations live in `docs/`; executable source
lives in `src/` and `scripts/`. Generated tables stay beside the measurements they describe.
The [documentation index](README.md#saved-result-tables-and-reports) links those tables.

## Source and entry points

| File | Responsibility |
|---|---|
| `src/peakrl/__init__.py` | Python package marker |
| `src/peakrl/env.py` | Thermal simulator, observations and reward |
| `src/peakrl/agents.py` | Load policies and collect rollouts |
| `src/peakrl/trpo.py` | TRPO optimization and resumable training |
| `src/peakrl/forecaster.py` | LSTM training and NumPy inference |
| `src/peakrl/experiment.py` | Configure and run training, forecasting and evaluation stages |
| `src/peakrl/report.py` | Metrics, result tables and plots |
| `src/peakrl/cli.py` | The `peakrl` command and parallel cluster jobs |
| `scripts/run_seeds.py` | Run the initial MSE recipe across seeds; historical recipe, not the retained policy |
| `scripts/summarize_runs.py` | Compare completed seed runs and generate their report |
| `scripts/convert_original.py` | Convert the original archive into `data/` and `reference/`; needs the optional convert group |
| `scripts/reward_diagnosis/` | Preserved diagnostic studies and final report generators; see the [script guide](scripts.md) |
| `scripts/comfort_mse/` | Historical launchers for the stopped initial sweep; see the [script guide](scripts.md) |

The diagnostic source was previously inside ignored run directories. Its output paths still
point to the same experiments, so saved configurations and frozen model hashes remain valid.

## Inputs and saved baselines

| Location | Contents and meaning |
|---|---|
| `data/weather_montreal.csv.gz` | Compressed 2015–2016 weather |
| `data/user_habits.csv` | Daily occupant load profiles |
| `reference/` | Converted original 2019 agents, forecasters and baseline profiles |
| `reference/paper_tables.csv` | Published values used for comparisons |
| `pretrained/seed0/`, `seed1/`, `seed2/` | Three retraining seeds using this implementation |
| `previous_run_results/scenario3_improved/` | Earlier scenario experiments, including the `h8seed0` eight-house run |
| `previous_run_results/scenario4_testing/` | Old scenario-4 experiments; their policy inputs did not contain the corrected forecasts |

These model collections have different provenance and are retained for comparisons. They are
not interchangeable copies. Original reference and retrained models use the historical reward.

## Local experiment outputs

`runs/` is ignored by Git. Reports, exported figures and summary measurements are versioned
under `docs/reports/`. Full revised-policy checkpoints and raw trajectories still require
the corresponding run directories. Preserve those outputs when backing up the full study.

| Folder under `runs/` | Purpose and status |
|---|---|
| `comfort_mse/` | Initial MSE pilot; comfort worsened and the wider sweep was stopped |
| `comfort_mse_all_houses/` | Partial expansion of the initial recipe; not validation of the repaired method |
| `comfort_validated/` | Earlier feedback-based recipe; failed S2 benefit check; interrupted S3/S4 preserved |
| `comfort_centered/` | Reward-centering and S2 diagnostic study |
| `comfort_history/` | Retained +2M thermal-history S1 policies for four houses, seeds 0/1; wider power expansion stopped |
| `comfort_finetune/` | Matched full-network power pilot with reward weights 1/4; failed benefit checks |
| `comfort_band/` | Matched power pilot with weights 0.2/40; failed benefit checks |
| `comfort_residual/` | Rejected bounded-correction prototype; requires its custom loader |
| `reward_diagnosis/` | Measurements, plots, decisions and intermediate calibration candidates supporting the full diagnosis |

Within `reward_diagnosis/`, `scale_*`, `edge_*`, `centered_*`, `history_only/`,
`pi_residual*/` and `warm_start/` preserve calibration candidates.
`thermal_history/` and `thermal_history_2m/` preserve prototype stages.
`interrupted_20261209_0118/` contains unfinished training evidence, not completed results.
Selection JSONs and the [full report](reports/reward_diagnosis.md) explain their outcomes.

The prototype in `comfort_residual/` requires
[specific loading instructions](../runs/comfort_residual/POLICY_FORMAT.txt). The ordinary CLI
cannot load those rejected experimental policies.

## How to read a run

| Name or pattern | Meaning |
|---|---|
| `seed0/`, `seed1/` | Random-seed-specific models and measurements |
| `config.json` | Frozen reward, observations and initialization settings |
| `experiment.json` | Requested seeds, cluster sizes, scenarios and training budget |
| `agents/4h_s1.npz` | Saved policy for four houses, scenario 1 |
| `agents/4h_s1.csv` | Training curve for that policy |
| `forecasters/4h.npz` and `4h.json` | Forecast weights and fitting/reuse metadata |
| `profiles/4h.csv.gz` | Compressed baseline power profile used to fit a forecaster |
| `initial_agents/` | Starting policies retained for matched comparisons |
| `checkpoints/` | Resumable training state; optimizer and simulator state can be included |
| `results/` | Tables, metrics and plots for a run or seed aggregate |
| `evaluation/validation/` | March 2016 selection measurements |
| `evaluation/test/` | April–November 2016 exploratory measurements |
| `evaluation/holdout/` | December 1–24 final frozen check |
| `trajectory_*.npz` | Saved per-step observations, actions, temperatures and powers |
| `*.png` | Plots generated from measurements |
| `*.log` | Historical execution or test output |
| `STOPPED.txt` | Why the experiment was stopped; partial curves are not complete models |
| `*selection.json`, `*decision.json` | Recorded selection criteria and decisions |
| `running*.json`, `process_state.txt` | Historical process snapshots; not a live job-status service |
| `frozen_final_evaluation.json` | Pre-evaluation hashes of model files and configurations |

The filename `4h` means **four houses**, not a four-hour forecast.
The forecast horizon here is two hours (eight 15-minute steps).
`s1` is thermal control; `s2` adds a power penalty; `s3` adds forecast peak features;
corrected `s4` uses the full forecast vector. Old S4 artifacts retain their old semantics.

## Tests and environment files

| Location | Purpose |
|---|---|
| `tests/test_reproduction.py` | Agreement with the original simulator, networks and reporting |
| `tests/test_reward_forecast.py` | Revised rewards, forecast observations and compatibility |
| `tests/test_diagnostic_controls.py` | Diagnostic controls, observations and training recovery |
| `tests/fixtures/*.npz` | Reference outputs from the original environment/Keras models |
| `pyproject.toml` | Dependencies, package entry point and tool configuration |
| `uv.lock` | Reproducible dependency versions |
| `.python-version` | Requested Python interpreter version |
| `.gitignore` | Local environments, caches and generated-output exclusions |
| `LICENSE` | Project license |
| `.git/` | Version history |
| `.venv/` | Installed local Python environment; recreate with `uv sync` |
| `.uv-cache/` | Local dependency downloads and tooling; not project source |
| `__pycache__/`, `.pytest_cache/` | Disposable caches recreated by Python/pytest |

## Keeping the structure clear

Put new explanations in `docs/` and link them from its index. Put runnable code in `scripts/`
or `src/peakrl/`. Give new experiments descriptive names under `runs/` and preserve their
configuration and stop/selection decisions. Keep generated tables with the data they describe
and add a link to the index when a result is worth retaining.

The cleanup removed the disposable `report_smoke/` experiment, Python/pytest caches,
zero-byte diagnostic logs, the completed keep-awake helper and its status/log files, and
the redundant `make_report.py` wrapper. Use `scripts/reward_diagnosis/final_report.py` directly.
Scientific artifacts, partial training evidence, input data and test fixtures were retained.
