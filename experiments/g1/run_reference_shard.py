#!/usr/bin/env python3
"""DECIDE G1 feasibility diagnostic. Plan-only default; explicit --execute required.
Run with the upstream MuJoCo Playground environment activated. No pod API or git pushes.
"""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

PIN = "012c30810c4a5d4d062327b96c2cbea06c0a1410"
HERE = Path(__file__).resolve().parent
FAMILIES = {
    "healthy": (1.,1.), "motor_070": (.70,1.), "sensor_070": (1.,.70),
    "motor_055": (.55,1.), "sensor_055": (1.,.55),
}
ACTIONS = {"w000": (0.,1.), "w025": (.25,1.), "w050": (.5,1.),
           "w075": (.75,1.), "w100": (1.,1.), "derate50": (0.,.5), "stop": (0.,0.)}
DELAYS = (0,2,5,10,20)
BASELINES = ("none","estimated_inverse","heuristic_gate","alias_minimax","wm_cautious","oracle")
DT = .02
STEPS = 300

def git(root, *args):
    return subprocess.check_output(["git","-C",str(root),*args], text=True).strip()

def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)

def digest(path):
    h = hashlib.sha256()
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode()+b"\0")
            with p.open("rb") as f:
                for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def cells(stage, extended=False, adapted=False):
    fam = dict(FAMILIES)
    if extended:
        fam.update({"sensor_040": (1.,.40), "motor_040": (.40,1.)})
    if stage == "smoke":
        return [(f,m,d) for f in ("healthy","motor_055","sensor_055")
                for m,d in (("none",-1),("w000",0),("w100",0),("derate50",0),("w100",5))]
    delays = DELAYS if stage == "timing" else (0,)
    scheduled = [(f,a,d) for f in fam for a in ACTIONS for d in delays]
    refs = [(f,m,-1) for f in fam for m in BASELINES]
    if adapted: refs += [(f,m,-1) for f in fam for m in ("finetuned_none","history_none")]
    return scheduled + refs

def read_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True, help="separate clean checkout at PIN")
    p.add_argument("--out", type=Path, required=True, help="new output directory, never overwritten")
    p.add_argument("--stage", choices=("smoke","screen","timing"), default="smoke")
    p.add_argument("--episodes", type=int)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=61050, help="new paired development seed; use 62050 only after fresh registration")
    p.add_argument("--impl", choices=("jax","warp"), default="jax")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--extended", action="store_true", help="add .40 stress families, not calibrated hardware faults")
    p.add_argument("--adapted", action="store_true", help="include existing fine-tuned/history checkpoints")
    p.add_argument("--max-minutes", type=float, default=20)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    a=p.parse_args()
    a.episodes = a.episodes or (2 if a.stage=="smoke" else 8)
    if a.episodes<1 or a.batch<1 or a.max_minutes<=0 or a.seed<0:
        p.error("episodes, batch, ceiling positive; seed nonnegative")
    if a.stage=="smoke" and (a.extended or a.adapted): p.error("smoke is a fixed diagnostic")
    if a.impl=="warp" and a.allow_cpu: p.error("CPU diagnostic must use --impl jax")
    return a

def write_rows(path, rows):
    if not rows: return
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)

def run(a, out, planned):
    import numpy as np
    root=a.upstream.resolve()
    if git(root,"rev-parse","HEAD")!=PIN: raise RuntimeError("wrong upstream HEAD; expected "+PIN)
    if git(root,"status","--porcelain","--untracked-files=no"): raise RuntimeError("tracked upstream changes; use a clean separate worktree")
    # Put the pinned simulator first; no source edits in upstream.
    sys.path.insert(0,str(root))
    import jax
    import jax.numpy as jp
    from foresight.adaptive import estimation as E, sensing as S, conference_baselines as CB, world_model as WM
    from foresight.adaptive.actuator_env import AdaptiveJoystick
    from foresight.envs.g1_impact import default_config
    from foresight.eval import rollout as R
    import gate_bench as B
    devs=jax.devices()
    if not a.allow_cpu and not any(x.platform=="gpu" for x in devs):
        raise RuntimeError("GPU not present; explicit --allow-cpu for CPU diagnostics")
    if abs(B.DT-DT)>1e-9: raise RuntimeError("control tick drift")
    heur=root/"results/tune_heuristic_dev_cpu_v0/heuristic.json"
    tuned=json.loads(heur.read_text())
    rls=E.RLSConfig(**tuned.get("rls",{})); heuristic=E.HeuristicConfig(**tuned.get("heuristic",{}))
    checkpoints={"nominal":R.latest_checkpoint(root/"checkpoints/nominal_s1")}
    if a.adapted:
        checkpoints.update(finetuned=R.latest_checkpoint(root/"checkpoints/finetune_dr_055"),
                           history=R.latest_checkpoint(root/"checkpoints/memory_dr_055"))
    weights=root/"results/wm1_v0/weights.npz"
    wm_params=WM.load_params(weights) if any(m=="wm_cautious" for _,m,_ in planned) else None
    families=dict(FAMILIES)
    if a.extended: families.update({"sensor_040": (1.,.40),"motor_040": (.40,1.)})
    manifest={"status":"registered_before_physics","protocol":"DECIDE diagnostic v1, reference-only shard of seed61050 screen",
              "split":"development" if a.seed==61050 else "new_seed_exploratory_not_independent_test",
              "source_commit":PIN,"runner_sha256":digest(Path(__file__)),"bench_sha256":digest(HERE/"gate_bench.py"),
              "research_commit":git(HERE,"rev-parse","HEAD"),"seed":a.seed,"episodes":a.episodes,"batch":a.batch,
              "steps":STEPS,"dt_s":DT,"stage":a.stage,"families":families,"actions":ACTIONS,"cells":planned,
              "impl":a.impl,"devices":[str(x) for x in devs],"max_minutes":a.max_minutes,
              "checkpoint_sha256":{k:digest(v) for k,v in checkpoints.items()},"heuristic_sha256":digest(heur),
              "wm_sha256":digest(weights) if wm_params is not None else None,
              "rls":rls._asdict(),"heuristic":heuristic._asdict(),"telemetry":S.DECLARED._asdict(),
              "correction_limit_rad":.2,"slew_limit_rad_s":2.,
              "loss":"original planar velocity command; cap 4; terminated ticks charged 4",
              "scheduled_arms":"privileged onset only, no fault type or severity passed to correction",
              "versions":{}}
    for name in ("jax","mujoco","mujoco-mjx","brax","warp-lang"):
        try: manifest["versions"][name]=md.version(name)
        except md.PackageNotFoundError: manifest["versions"][name]=None
    atomic_json(out/"manifest.json",manifest)
    cache={}
    def setup(kind):
        if kind not in cache:
            cfg=default_config()
            cfg.impact.resample_on_autoreset=False;cfg.impact.miss_fraction=0.;cfg.impact.reset_perturb=1.
            cfg.push_config.enable=False;cfg.episode_length=STEPS;cfg.history_len=5 if kind=="history" else 1
            env=AdaptiveJoystick(config=cfg,config_overrides={"impl":a.impl},telemetry=True)
            if abs(env.dt-DT)>1e-7: raise RuntimeError("env tick mismatch")
            pol=R.load_policy(checkpoints[kind],deterministic=True)
            cache[kind]=(env,pol,jax.jit(jax.vmap(env.reset)))
        return cache[kind]
    rows=[];started=time.monotonic()
    for f,m,d in planned:
        kind={"finetuned_none":"finetuned","history_none":"history"}.get(m,"nominal")
        env,pol,reset=setup(kind); g,s=families[f]
        fam=B.ScenarioFamily(f,gain=g)
        # One seed for all families; upstream draw algorithm does not otherwise depend on family.name.
        scenario=B.draw_scenarios(fam,a.seed,a.episodes,env)
        # Canonical cross-family pair ID. All families use same onset, speed, resets and noise draws.
        scenario["ids"]=[f"seed{a.seed}_env{i:05d}" for i in range(a.episodes)]
        schedule=B.WALK_TURN_STOP_RESUME
        if m in ACTIONS:
            w,c=ACTIONS[m]; spec=B.METHODS["estimated_inverse"]._replace(rls=rls,heuristic=heuristic)
        elif m=="alias_minimax":
            w,c=1.,1.;spec=B.MethodSpec(m,True,False,rls,heuristic,
                CB.make(m,env.mj_model.actuator_gainprm[:,0],env.leg_actuator_mask))
        elif m=="wm_cautious":
            w,c=1.,1.;spec=B.MethodSpec(m,True,False,rls,heuristic,
                WM.make(wm_params,env.leg_actuator_mask,env.mj_model.actuator_gainprm[:,0],mode=m))
        else:
            w,c=1.,1.;spec=B.METHODS["none" if m.endswith("_none") else m]._replace(rls=rls,heuristic=heuristic)
        execute=B.build_bench_rollout(env,pol,spec,S.DECLARED,schedule,STEPS,trace=True,
              sensor_scale=s,scheduled=m in ACTIONS,weight=w,command_scale=c,delay_ticks=max(d,0))
        arm=f"{f}__{m}__d{d}"
        t0=time.monotonic()
        for i in range(0,a.episodes,a.batch):
            j=min(i+a.batch,a.episodes)
            keys=jax.vmap(lambda k:jax.random.fold_in(jax.random.PRNGKey(a.seed),k))(jp.arange(i,j,dtype=jp.int32))
            initial=reset(keys)
            initial=R.set_scenario(env,initial,launch=False,command=jp.zeros((j-i,3),jp.float32))
            sub={k:jp.asarray(v[i:j]) for k,v in scenario.items() if k!="ids"}
            result=jax.device_get(execute(initial,sub))
            trace=result.pop("trace")
            np.savez_compressed(out/f"{arm}__b{i:04d}.npz",onset=scenario["onset"][i:j],
                 scenario_id=np.asarray(scenario["ids"][i:j]),**{k:np.asarray(v) for k,v in trace.items()})
            part={k:v[i:j] for k,v in scenario.items()}
            for row in B.episode_rows(result,part,fam,m,"declared","development",phase=a.stage):
                row.update(delay_ticks=d,sensor_scale=s,policy=kind,scheduled=m in ACTIONS,
                           correction_weight=w if m in ACTIONS else -1.,command_scale=c)
                rows.append(row)
            write_rows(out/"episodes.csv",rows)
            if time.monotonic()-started>=a.max_minutes*60: raise TimeoutError("worker ceiling")
        print(f"{arm}: {a.episodes} episodes; {time.monotonic()-t0:.1f}s",flush=True)
    atomic_json(out/"completion.json",{"complete":True,"rows":len(rows),"expected_rows":len(planned)*a.episodes,
                                         "elapsed_s":time.monotonic()-started})

def main():
    a=read_args()
    if (a.stage,a.seed,a.episodes,a.batch,a.adapted,a.extended,a.impl) != ("screen",61050,8,8,True,False,"jax"):
        raise SystemExit("Reference shard is registered only for core seed 61050, JAX, adapted baselines and eight paired episodes.")
    planned=list(reversed([x for x in cells(a.stage,a.extended,a.adapted) if x[2]==-1]))
    out=a.out.resolve()
    plan={"stage":a.stage,"cells":len(planned),"episodes":len(planned)*a.episodes,
          "seed":a.seed,"upstream_pin":PIN,"output":str(out),"cell_list":planned}
    if not a.execute: print(json.dumps(plan,indent=2));return
    if a._worker:
        try: run(a,out,planned)
        except BaseException:
            (out/"worker_error.txt").write_text(traceback.format_exc());raise
        return
    out.mkdir(parents=True,exist_ok=False)
    atomic_json(out/"plan.json",plan)
    t0=time.monotonic()
    status={"complete":False}
    try:
        # Supervisory wall-clock cap includes setup and compilation; does not stop paid pod billing.
        p=subprocess.run([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--_worker"],
                         timeout=a.max_minutes*60)
        status["exit_code"]=p.returncode
        status["complete"]=p.returncode==0 and (out/"completion.json").exists()
    except subprocess.TimeoutExpired: status["reason"]="wall_clock_ceiling"
    finally:
        status["elapsed_s"]=time.monotonic()-t0;atomic_json(out/"status.json",status)
    if not status["complete"]: raise SystemExit("Incomplete diagnostic; preserve partial outputs and inspect status.json")

if __name__=="__main__": main()
