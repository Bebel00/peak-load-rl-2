"""Prototype a bounded correction around the learned thermal network, without library changes."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import json
from pathlib import Path
import sys
import numpy as np
import torch
import followup
import run_history_study as history
from peakrl import agents,experiment,trpo
from peakrl.cli import _parallel

HERE=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
REPO=HERE.parents[1]
ROOT=REPO/"runs/comfort_residual"
BASE_NETWORK=trpo.network
BASE_INIT=trpo._init
LIMIT=.02


def residual_network(xp,params,net,x):
    output=BASE_NETWORK(xp,params,net,x)
    if net=="pi" and "base_pi_w" in params:
        limit=params["residual_action_limit"]
        core=params["base_pi_fc0_w"].shape[0]
        output=limit*xp.tanh(output/limit)+BASE_NETWORK(xp,params,"base_pi",x[...,:core])
    return output


def configure(seed):
    thermal=dict(np.load(REPO/f"runs/comfort_history/seed{seed}/agents/4h_s1.npz"))
    def init(obs_dim,act_dim,hidden):
        params=BASE_INIT(obs_dim,act_dim,hidden)
        with torch.no_grad():
            for name in ("pi_w","pi_b","vf_w","vf_b"):params[name].zero_()
        for name,value in thermal.items():
            if name.startswith("pi") and name!="pi_logstd":params["base_"+name]=torch.as_tensor(value).detach().clone()
        params["residual_action_limit"]=torch.tensor(LIMIT,dtype=torch.float32)
        return params
    trpo._init=init
    trpo.network=residual_network
    agents.network=residual_network
    followup.network=residual_network


def setup():
    ROOT.mkdir(exist_ok=True)
    plan=dict(seeds=[0,1],houses=[4],scenarios=[1,2,3,4],fine_tuning_steps=1_000_000,
              gaussian_pretraining_steps=1_000_000,shared_thermal_pretraining_steps=2_000_000,
              policy="frozen learned thermal network plus bounded neural correction",residual_action_limit=LIMIT,
              initial_std=.005,selection="March 2016",holdout="December remains unused")
    path=ROOT/"experiment.json"
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError("Frozen study changed")
    path.write_text(json.dumps(plan,indent=2))
    cases=[]
    for seed in (0,1):
        run=ROOT/f"seed{seed}";run.mkdir(exist_ok=True)
        cfg=json.loads((REPO/f"runs/comfort_band/seed{seed}/config.json").read_text())
        cfg.update(initial_agent=str(ROOT/"seed{seed}/initial_agents/{n}h.npz"),
                   residual_action_limit=LIMIT,experimental_policy="frozen_thermal_residual",
                   initialization="frozen learned thermal network; zero bounded correction; fresh critic")
        path=run/"config.json"
        if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError("Run settings changed")
        path.write_text(json.dumps(cfg,indent=2))
        configure(seed)
        torch.set_num_threads(1)
        env=experiment.make_env(run,4,1,"train")
        initial=trpo.train_trpo(env,0,seed,initial_action_std=.005,residual_action_limit=LIMIT)
        thermal=dict(np.load(REPO/f"runs/comfort_history/seed{seed}/agents/4h_s1.npz"))
        obs,_=env.reset(seed=seed)
        np.testing.assert_array_equal(residual_network(np,initial,"pi",obs),BASE_NETWORK(np,thermal,"pi",obs))
        path=run/"initial_agents/4h.npz";path.parent.mkdir(exist_ok=True)
        if path.exists():
            existing=dict(np.load(path))
            for name in initial:np.testing.assert_array_equal(initial[name],existing[name])
        else:np.savez(path,**initial)
        path.with_suffix(".json").write_text(json.dumps(dict(source=str(REPO/f"runs/comfort_history/seed{seed}/agents/4h_s1.npz"),
            actor_mean_preserved_exactly=True,learned_correction_limit=LIMIT,thermal_parameters_frozen=True),indent=2))
        cases.append((run,4,seed))
    return cases


def train_case(run,n,s,steps,seed):
    configure(seed)
    result=experiment.train(run,n,s,steps,seed)
    saved=dict(np.load(experiment.agent_path(run,n,s)))
    base=dict(np.load(REPO/f"runs/comfort_history/seed{seed}/agents/{n}h_s1.npz"))
    for name in base:
        if name.startswith("pi") and name!="pi_logstd":np.testing.assert_array_equal(saved["base_"+name],base[name])
    return result+"; thermal parameters unchanged"


def evaluate_case(run,n,s,seed,split,mode):
    configure(seed)
    result=followup.evaluate_case(run,n,s,seed,split,mode)
    tr=dict(np.load(run/f"evaluation/{split}/{mode}/trajectory_{n}h_s{s}.npz"))
    w=dict(np.load(experiment.agent_path(run,n,s)))
    x=tr["observation"][::16]
    base=BASE_NETWORK(np,w,"base_pi",x[:,:17]);mean=residual_network(np,w,"pi",x)
    assert np.max(abs(mean-base))<=LIMIT+1e-6
    return result


def evaluate(cases):
    tasks=[(run,n,s,seed,"validation",mode) for run,n,seed in cases for s in (1,2,3,4)
           if experiment.agent_path(run,n,s).exists() for mode in ("mean","sampled")]
    _parallel(2,evaluate_case,tasks)
    _parallel(2,followup.thermostat_case,[(run,n,seed,"validation") for run,n,seed in cases])


def main():
    if (ROOT/"RETIRED.json").exists():
        raise RuntimeError("This prototype was retired after worsening thermal control; see RETIRED.json")
    followup.ROOT=ROOT;history.ROOT=ROOT
    cases=setup()
    for scenarios in ([1],[2]):
        tasks=[(run,n,s,1_000_000,seed) for run,n,seed in cases for s in scenarios if not experiment.agent_path(run,n,s).exists()]
        if tasks:_parallel(2,train_case,tasks)
        evaluate(cases)
        configure(0)
        df=followup.collect(cases,["validation"])
        if not followup.validate(df,cases,"baseline" if scenarios==[1] else "s2"):
            (ROOT/"STOPPED.txt").write_text("Prototype failed comfort gate; no wider training.\n")
            return
    useful=history.utility_gate(df,cases,scenarios=(2,),filename="utility_gate_s2.json")
    (ROOT/"s2_decision.json").write_text(json.dumps(dict(comfort_passed=True,useful_power_control=useful),indent=2))
    print(df[["seed","scenario","action_mode","comfort_pct","temp_rmse_c","mean_reward","energy_kwh_change_pct","peak_energy_kwh_change_pct"]].to_string(index=False),flush=True)


if __name__=="__main__":
    sys.stdout=sys.stderr=(HERE/"frozen_thermal.log").open("a",buffering=1)
    main()
