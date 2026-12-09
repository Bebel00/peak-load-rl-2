"""Prepare the same Gaussian warm start for any cluster size; do not train policies here."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from peakrl import experiment
from peakrl.trpo import train_trpo,network

REPO=Path(__file__).resolve().parents[2]


def gaussian_source(n,seed):
    paths=[REPO/f"{family}/seed{seed}/agents/{n}h_s1.npz" for family in
           ("previous_run_results/scenario3_improved","pretrained","runs/gaussian_initialization")]
    source=next((p for p in paths if p.exists()),None)
    if source is None:raise FileNotFoundError(f"No Gaussian S1 checkpoint for seed {seed}, {n} houses")
    return source


def prepare_initial(run,n,seed):
    torch.set_num_threads(1)
    source=gaussian_source(n,seed)
    old=dict(np.load(source))
    if old["pi_fc0_w"].shape[0]!=n+3:raise ValueError("Expected the archived Gaussian state layout")
    env=experiment.make_env(run,n,1,"train")
    initial=train_trpo(env,0,seed)
    for name in old:
        if name.startswith("pi") and name!="pi_fc0_w":initial[name]=old[name].copy()
    initial["pi_fc0_w"][:]=0
    initial["pi_fc0_w"][:n+3]=old["pi_fc0_w"]
    initial["pi_fc0_w"][:n]*=env.room_temperature_scale/50
    initial["pi_fc0_b"]+=env.room_temperature_center/50*old["pi_fc0_w"][:n].sum(0)
    initial["vf_w"][:]=0;initial["vf_b"][:]=0
    rng=np.random.default_rng(0)
    x=rng.uniform(-.5,.8,size=(100,n+3)).astype(np.float32)
    x[:,:n]=rng.uniform(18,24,size=(100,n))/50
    y=rng.uniform(-.5,.8,size=(100,env.observation_space.shape[0])).astype(np.float32)
    y[:,:n+3]=x
    y[:,:n]=(x[:,:n]*50-env.room_temperature_center)/env.room_temperature_scale
    a=network(np,old,"pi",x);b=network(np,initial,"pi",y)
    np.testing.assert_allclose(a,b,atol=2e-6,rtol=1e-5)
    target=run/f"initial_agents/{n}h.npz";target.parent.mkdir(exist_ok=True)
    if target.exists():
        existing=dict(np.load(target))
        for key in initial:np.testing.assert_array_equal(existing[key],initial[key])
    else:np.savez(target,**initial)
    record=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                prepared_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                maximum_initial_mean_difference=float(np.max(abs(a-b))),
                initialization="Gaussian actor preserved; appended weights zero; fresh zero-output critic")
    target.with_suffix(".json").write_text(json.dumps(record,indent=2))
    return record
