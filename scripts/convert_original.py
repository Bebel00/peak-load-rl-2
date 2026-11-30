"""Rebuild ``data/`` and ``reference/`` from the original 2019 archive (RL_tcl_control-master.zip).

Only needed once (the outputs are committed); kept to document where every file comes from.

    uv run --group convert python scripts/convert_original.py /path/to/RL_tcl_control-master.zip

    data/weather_montreal.csv.gz    <- data/Building4.csv (weather columns only)
    data/user_habits.csv            <- data/user_habit_cst.csv
    reference/agents/{n}h_s{k}.npz  <- baselines_tcl/saved_model_loads/{n}_trpo[_power[_pred]].zip
    reference/forecasters/{n}h.npz  <- baselines_tcl/saved_model_loads/{n}_trpo.hdf5
    reference/profiles/{n}h.csv.gz  <- baselines_tcl/Profiles/{n}_profil.csv
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "RL_tcl_control-master/"
CLUSTERS = (1, 2, 4, 6)
SCENARIO_SUFFIX = {1: "", 2: "_power", 3: "_power_pred"}
# ``self.scaling`` of the original environment: offsets into the reversed power memory.
LAGS = {
    1: [97, 96, 95, 94, 93, 92, 91, 90, 7, 6, 5, 4, 3, 2, 1, 0],
    2: [97, 96, 95, 94, 93, 92, 91, 90, 7, 6, 5, 4, 3, 2, 1, 0],
    4: [97, 96, 95, 94, 93, 92, 91, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    6: [97, 96, 95, 94, 93, 92, 91, 90, 7, 6, 5, 4, 3, 2, 1, 0],
}


def main(archive_path):
    archive = zipfile.ZipFile(archive_path)

    def member(name):
        return io.BytesIO(archive.read(PREFIX + name))

    (ROOT / "data").mkdir(exist_ok=True)
    for sub in ("agents", "forecasters", "profiles"):
        (ROOT / "reference" / sub).mkdir(parents=True, exist_ok=True)

    # Weather. The five BuildingN.csv files share the same weather; the experiments used Building4.
    df = pd.read_csv(member("data/Building4.csv"), parse_dates=["Timestamp"])
    assert (df.Hour_of_Day == df.Timestamp.dt.hour).all()
    assert (df.quarter_hour_ID == df.Timestamp.dt.hour * 4 + df.Timestamp.dt.minute // 15 + 1).all()
    weather = df.rename(
        columns={"Timestamp": "timestamp", "Temp (°F)": "temp_f", "Dew Point Temp (°F)": "dew_point_f", "Rel Hum (%)": "rel_humidity"}
    )[["timestamp", "temp_f", "dew_point_f", "rel_humidity"]]
    weather.to_csv(ROOT / "data/weather_montreal.csv.gz", index=False)

    habits = pd.read_csv(member("data/user_habit_cst.csv"), index_col=0)
    habits.columns = ["time", "setpoint_1", "setpoint_2", "load_1", "load_2"]
    habits.to_csv(ROOT / "data/user_habits.csv", index=False)

    for n in CLUSTERS:
        # TRPO agents (stable-baselines 2 format): keep the policy network only.
        for scenario, suffix in SCENARIO_SUFFIX.items():
            sb2 = zipfile.ZipFile(member(f"baselines_tcl/saved_model_loads/{n}_trpo{suffix}.zip"))
            hyper = json.loads(sb2.read("data"))
            assert hyper["timesteps_per_batch"] == 4096 and hyper["policy_kwargs"] == {}
            params = np.load(io.BytesIO(sb2.read("parameters")), allow_pickle=False)
            keep = {k.split("/", 1)[1].replace("/", "_").removesuffix(":0"): params[k] for k in params.files if k.startswith("model/pi")}
            np.savez(ROOT / f"reference/agents/{n}h_s{scenario}.npz", **keep)

        # Keras 2.2.4 LSTM forecaster: weights only.
        with h5py.File(member(f"baselines_tcl/saved_model_loads/{n}_trpo.hdf5"), "r") as f:
            config = json.loads(f.attrs["model_config"])["config"]["layers"]
            assert [layer["class_name"] for layer in config] == ["LSTM", "LSTM", "Dense", "Dense"]
            assert all(layer["config"]["recurrent_activation"] == "hard_sigmoid" for layer in config[:2])
            assert all(layer["config"]["activation"] == "linear" for layer in config[2:])
            weights = {}
            for layer, name in zip(config, ("lstm1", "lstm2", "dense1", "dense2")):
                group = f["model_weights"][layer["config"]["name"]][layer["config"]["name"]]
                for key in group:
                    weights[f"{name}_{key.removesuffix(':0')}"] = group[key][()]

        profile = pd.read_csv(member(f"baselines_tcl/Profiles/{n}_profil.csv"))
        profile = profile.rename(columns={"Timestamp": "timestamp", "Target": "power"})[["timestamp", "power"]]
        profile.to_csv(ROOT / f"reference/profiles/{n}h.csv.gz", index=False)
        np.savez(ROOT / f"reference/forecasters/{n}h.npz", lags=LAGS[n], power_mean=profile.power.mean(), **weights)
        print(f"{n} house(s): 3 agents, forecaster ({len(weights)} arrays), profile ({len(profile)} steps)")


if __name__ == "__main__":
    main(sys.argv[1])
