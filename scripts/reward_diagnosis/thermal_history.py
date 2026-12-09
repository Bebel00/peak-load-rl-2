"""Prototype observable thermal memory; keep it out of the library until validated."""
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"
import csv
import json
import sys
from pathlib import Path
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from peakrl.agents import load_policy,rollout
from peakrl.cli import _parallel
from peakrl.env import TCLClusterEnv,STEPS_PER_DAY
from peakrl.report import metrics
from peakrl.trpo import train_trpo,network

HERE=(Path(__file__).resolve().parents[2] / "runs/reward_diagnosis")
REPO=HERE.parents[1]
SETTINGS=dict(temperature_mse_weight=1.,outside_mse_weight=4.,room_temperature_center=21.,
              room_temperature_scale=5.,observe_actions=True)


class ThermalHistoryEnv(TCLClusterEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        size=self.observation_space.shape[0]+self.n+2
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(size,),np.float32)

    def extend(self,obs,previous,quarter):
        core=2*self.n+3
        angle=2*np.pi*quarter/STEPS_PER_DAY
        history=(previous-self.room_temperature_center)/self.room_temperature_scale
        return np.concatenate([obs[:core],history,[np.sin(angle),np.cos(angle)],obs[core:]]).astype(np.float32)

    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs)
        return self.extend(obs,self.room,0),info

    def step(self,action):
        previous=self.room.copy()
        obs,reward,done,truncated,info=super().step(action)
        obs=self.extend(obs,previous,self.t%STEPS_PER_DAY)
        info["observation"]=obs
        return obs,reward,done,truncated,info


def check_physics():
    a=TCLClusterEnv(4,**SETTINGS);b=ThermalHistoryEnv(4,**SETTINGS)
    a.reset(seed=0);b.reset(seed=0)
    rng=np.random.default_rng(0)
    for _ in range(100):
        previous=b.room.copy();action=np.clip(.3+.1*rng.normal(size=4),-1,1)
        x=a.step(action);y=b.step(action)
        np.testing.assert_array_equal(x[0],y[0][:11])
        np.testing.assert_array_equal(x[4]["temperatures"],y[4]["temperatures"])
        np.testing.assert_allclose(y[0][11:15]*5+21,previous,atol=2e-6)
        assert x[1]==y[1]


def train_case(seed):
    torch.set_num_threads(1)
    run=HERE/"thermal_history"/f"seed{seed}"
    run.mkdir(parents=True,exist_ok=True)
    source=REPO/f"previous_run_results/scenario3_improved/seed{seed}/agents/4h_s1.npz"
    config=dict(reward_mode="quadratic",forecast_peak_time=True,**SETTINGS,
                training_reward_scale=.01,training_reward_offset=1.,observation_schema="temperature_history_clock",
                initial_agent=str(run/"initial_agent.npz"),initial_value_scale=1.,gaussian_source=str(source),
                initialization="preserve Gaussian actor under affine input encoding; append zero feature weights; fresh zero-output critic")
    config_path=run/"config.json"
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError("Frozen settings changed")
    config_path.write_text(json.dumps(config,indent=2))
    env=ThermalHistoryEnv(4,"train",**SETTINGS)
    initial_path=run/"initial_agent.npz"
    if not initial_path.exists():
        saved=dict(np.load(source))
        initial=train_trpo(env,0,seed)
        for name in saved:
            if name.startswith("pi") and name!="pi_fc0_w":
                initial[name]=saved[name].copy()
        initial["pi_fc0_w"][:]=0
        initial["pi_fc0_w"][:7]=saved["pi_fc0_w"]
        initial["pi_fc0_w"][:4]*=.1
        initial["pi_fc0_b"]+=.42*saved["pi_fc0_w"][:4].sum(0)
        initial["vf_w"][:]=0;initial["vf_b"][:]=0
        tr=dict(np.load(HERE/f"Gaussian_seed{seed}_validation_sampled.npz"))
        old=np.column_stack([tr["temperatures"]/50,tr["outdoor_temperature"]/50,
                             tr["total_power"]/env.max_power,tr["hvac_power"]/env.max_power]).astype(np.float32)[::16]
        new=np.zeros((len(old),17),np.float32);new[:,:7]=old;new[:,:4]=(old[:,:4]*50-21)/5
        oldmean=network(np,saved,"pi",old);newmean=network(np,initial,"pi",new)
        np.testing.assert_allclose(oldmean,newmean,atol=2e-6,rtol=1e-5)
        np.savez(initial_path,**initial)
        (run/"initialization_check.json").write_text(json.dumps(dict(max_action_mean_difference=float(np.max(abs(oldmean-newmean)))),indent=2))
    path=run/"agents/4h_s1.npz"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        diagnostics=run/"training_diagnostics/4h_s1.csv";diagnostics.parent.mkdir(exist_ok=True)
        checkpoint=run/"checkpoints/4h_s1.pt"
        resume=torch.load(checkpoint,map_location="cpu",weights_only=False)["timesteps"] if checkpoint.exists() else 0
        for log_path in (path.with_suffix(".csv"),diagnostics):
            if resume and log_path.exists():
                lines=log_path.read_text().splitlines(keepends=True)
                log_path.write_text(lines[0]+"".join(line for line in lines[1:] if line.strip() and int(line.split(",")[0])<=resume))
        fields=["timesteps","mean_reward","scaled_mean_reward","value_mse","value_explained_variance","value_std","target_std","value_hidden_saturation_pct","mean_action_std"]
        with path.with_suffix(".csv").open("a" if resume else "w",buffering=1) as curve,diagnostics.open("a" if resume else "w",buffering=1,newline="") as log:
            writer=csv.DictWriter(log,fieldnames=fields)
            if not resume:
                curve.write("timesteps,mean_reward\n");writer.writeheader()
            weights=train_trpo(env,1_000_000,seed,lambda t,r:curve.write(f"{t},{r}\n"),
                               initial_weights=dict(np.load(initial_path)),reward_scale=.01,reward_offset=1.,diagnostics=writer.writerow,
                               checkpoint_path=checkpoint)
        np.savez(path,**weights)
        tr=rollout(env,load_policy(path,seed),env.n_steps,seed)
        (run/"profiles").mkdir(exist_ok=True)
        np.savez_compressed(run/"profiles/4h_trajectory.npz",**tr)
        pd.DataFrame(dict(timestamp=tr["timestamp"],power=tr["total_power"].round().astype(int))).to_csv(run/"profiles/4h.csv.gz",index=False)
    rows=[]
    (run/"validation").mkdir(exist_ok=True)
    for mode in ("mean","sampled"):
        target=run/f"validation/validation_{mode}.npz"
        env=ThermalHistoryEnv(4,"validation",**SETTINGS)
        if not target.exists():
            tr=rollout(env,load_policy(path,seed,mode=="mean"),env.n_steps,seed)
            np.savez_compressed(target,**tr)
        else:tr=dict(np.load(target))
        rows.append(dict(variant="thermal_history",seed=seed,split="validation",action_mode=mode,
                         mean_reward=float(tr["reward"].mean()),**metrics(tr,np.inf)))
    df=pd.DataFrame(rows);df.to_csv(run/"validation/metrics.csv",index=False)
    return df[["seed","action_mode","comfort_pct","temp_rmse_c","mean_temp"]].to_string(index=False)


if __name__=="__main__":
    sys.stdout=sys.stderr=(HERE/"thermal_history_restart.log").open("a",buffering=1)
    check_physics()
    _parallel(2,train_case,[(0,),(1,)])
    df=pd.concat([pd.read_csv(HERE/f"thermal_history/seed{seed}/validation/metrics.csv") for seed in (0,1)],ignore_index=True)
    df.to_csv(HERE/"thermal_history_metrics.csv",index=False)
    mean=df[df.action_mode=="mean"];sampled=df[df.action_mode=="sampled"]
    result=dict(variant="thermal_history",passed=bool((mean.comfort_pct>=80).all() and (mean.temp_rmse_c<=.5).all()
                and (abs(mean.mean_temp-21)<=.2).all() and (sampled.comfort_pct>=60).all()),
                minimum_mean_comfort_pct=float(mean.comfort_pct.min()),mean_validation_rmse_c=float(mean.temp_rmse_c.mean()))
    (HERE/"thermal_history_selection.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
