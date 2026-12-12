#!/usr/bin/env python3
"""Read-only DECIDE artifact recovery. No physics, JAX, model loading or training."""
import csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20), b""): h.update(b)
    return h.hexdigest()

def check(run):
    m=json.loads((run/"manifest.json").read_text())
    status=json.loads((run/"status.json").read_text()) if (run/"status.json").exists() else {}
    with (run/"episodes.csv").open() as f: rows=list(csv.DictReader(f))
    errors=[]; seen=set(); trace_seen=set(); traces=[]; by={}; pairs={}; bounds=0
    dt=float(m["dt_s"]); steps=m["steps"]; expected=set(tuple(x) for x in m["cells"])
    key=lambda r:(r["family"],r["method"],int(r["delay_ticks"]),r["scenario_id"])
    for r in rows:
        k=key(r)
        if k in by: errors.append("duplicate CSV "+str(k))
        by[k]=r
        if k[:3] not in expected:errors.append("unregistered cell "+str(k))
        p=(r["onset_step"],r["return_step"],r["speed_cmd_mps"])
        if pairs.setdefault(k[3],p)!=p:errors.append("paired metadata "+str(k))
        if r["nonfinite"]!="False" or r["pre_fault_failed"]!="False":errors.append("nonfinite/pre-fault "+str(k))
        if not (0<=float(r["postfault_loss"])<=4.00001):errors.append("loss range "+str(k))
        if float(r["max_correction_rad"])>.20001 or float(r["max_slew_rad_s"])>2.0001:errors.append("CSV bounds "+str(k))
    inventory={p.name:{"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(run.iterdir()) if p.is_file()}
    checksum_errors=[]
    if (run/"SHA256SUMS").exists():
        for line in (run/"SHA256SUMS").read_text().splitlines():
            if not line.strip():continue
            want,name=line.split(maxsplit=1);name=name.lstrip("*").removeprefix("./")
            if name not in inventory or inventory[name]["sha256"]!=want:checksum_errors.append(name)
    else:checksum_errors.append("SHA256SUMS missing")
    max_loss_delta=0.;max_tick_delta=0.;max_offset_delta=0.;max_slew_delta=0.;max_amplitude_delta=0.
    cells={}
    for file in sorted(run.glob("*__b*.npz")):
        f,a,d=file.stem.rsplit("__b",1)[0].split("__");d=int(d[1:])
        with np.load(file,allow_pickle=False) as z:
            ids=z["scenario_id"];onset=z["onset"];loss=z["loss"];t=np.arange(steps)
            if len(ids)!=len(onset) or loss.shape!=(steps,len(ids)):errors.append("shape "+file.name);continue
            for j,sid in enumerate(ids):
                sid=str(sid);k=(f,a,d,sid)
                if k in trace_seen: errors.append("duplicate trace "+str(k))
                trace_seen.add(k)
                if k not in by:errors.append("orphan trace "+str(k));continue
                r=by[k];o=int(onset[j]);rr=int(r["return_step"]);ret=steps+1 if rr<0 else rr
                if o!=int(r["onset_step"]) or not 0<=o<steps:errors.append("onset "+str(k));continue
                observed=z["alive"][:,j].astype(bool);term=z["terminal"][:,j].astype(bool)
                termids=np.flatnonzero(term);actual_term=int(termids[0]) if len(termids) else -1
                if len(termids)>1 or actual_term!=int(r["termination_step"]) or bool(len(termids))!=(r["fell"]=="True"):errors.append("termination "+str(k))
                cmd=z["command"][:,j];vel=z["velocity"][:,j]
                # Independently reconstruct requested task schedule, and failure-inclusive loss.
                speed=float(r["speed_cmd_mps"])
                nominal=np.zeros((steps,3));nominal[:100,0]=speed;nominal[100:200,0]=.6*speed;nominal[100:200,2]=.5;nominal[275:,0]=speed
                if not np.allclose(cmd,nominal,atol=2e-6):errors.append("original command "+str(k))
                active=(t>=o+d) if d>=0 else np.ones(steps,bool)
                c=float(r["command_scale"])
                if not np.allclose(z["policy_command"][:,j],cmd*np.where(active[:,None],c,1),atol=2e-6):errors.append("policy command "+str(k))
                leg=z["leg_mask"][:,j].astype(bool);window=((t>=o)&(t<ret))[:,None]&leg
                g,s=m["families"][f]
                if not np.allclose(z["physical_gain"][:,j],np.where(window,g,1.)) or not np.allclose(z["sensor_scale"][:,j],np.where(window,s,1.)):errors.append("fault schedule "+str(k))
                good=observed&~term
                v=np.minimum(np.sum((vel-cmd[:,:2])**2,axis=-1),4.)
                recon=np.where(good,v,4.)
                td=float(np.max(np.abs(recon-loss[:,j])))
                ld=abs(float(np.mean(recon[o:],dtype=np.float64))-float(r["postfault_loss"]))
                max_tick_delta=max(max_tick_delta,td);max_loss_delta=max(max_loss_delta,ld)
                if not math.isfinite(td) or td>2e-5 or ld>2e-5:errors.append("trace loss "+str(k))
                delta=z["requested"][:,j];effective=z["effective"][:,j]
                amp=float(np.max(np.abs(delta[observed]),initial=0))
                slew=float(np.max(np.abs(np.diff(delta,axis=0,prepend=np.zeros_like(delta[:1]))[observed]),initial=0)/dt)
                ad=abs(amp-float(r["max_correction_rad"]));sd=abs(slew-float(r["max_slew_rad_s"]))
                max_amplitude_delta=max(max_amplitude_delta,ad);max_slew_delta=max(max_slew_delta,sd)
                if amp>.20001 or slew>2.0001 or ad>2e-5 or sd>2e-4:errors.append("trace bound "+str(k))
                health=observed&~z["gain_true_active"][:,j].astype(bool)
                eff=np.max(np.abs(effective),axis=-1)
                off=float(np.sum(eff[health],dtype=np.float64)/max(1,int(health.sum())))
                od=abs(off-float(r["harmful_offset_rad"]));max_offset_delta=max(max_offset_delta,od)
                if od>2e-5:errors.append("trace healthy offset "+str(k))
                if d>=0 and np.max(np.abs(effective[~active]),initial=0)>1e-5:errors.append("pre-intervention offset "+str(k))
                if d>=0 and float(r["correction_weight"])==0 and np.max(np.abs(effective),initial=0)>1e-5:errors.append("zero weight offset "+str(k))
                seen.add(k)
                cells.setdefault(k[:3],[]).append((sid,float(r["postfault_loss"]),r["fell"]=="True",float(r["harmful_offset_rad"])))
                if j==0 and f in ("motor_055","sensor_055","healthy") and a in ("none","estimated_inverse","w075","w100","wm_cautious","finetuned_none","history_none"):
                    # Thin curves are analysis evidence; original full-rate trace preserved on disk.
                    traces.append({"family":f,"method":a,"delay":d,"id":sid,"onset":o,"termination":actual_term,"dt":dt*5,"original_vx":cmd[::5,0].tolist(),"policy_vx":z["policy_command"][::5,j,0].tolist(),"actual_vx":[float(vel[i,0]) if observed[i] and np.isfinite(vel[i,0]) else None for i in range(0,steps,5)],"offset":[float(eff[i]) if observed[i] and np.isfinite(eff[i]) else None for i in range(0,steps,5)],"loss":recon[::5].tolist()})
    missing=set(by)-seen
    if missing:errors.append("CSV rows without traces: "+str(len(missing)))
    ids=set(pairs)
    summary=[]
    for k,rr in sorted(cells.items()):
        if len(rr)!=m["episodes"] or {v[0] for v in rr}!=ids:errors.append("incomplete/unpaired cell "+str(k))
        summary.append({"family":k[0],"method":k[1],"delay":k[2],"n":len(rr),"terminations":sum(v[2] for v in rr),"loss":sum(v[1] for v in rr)/len(rr),"offset":sum(v[3] for v in rr)/len(rr)})
    return {"run":run.name,"manifest":m,"status":status,"rows":len(rows),"expected_rows":len(expected)*m["episodes"],"trace_rows":len(seen),"complete_cells":len(summary),"expected_cells":len(expected),"missing_cells":[list(k) for k in sorted(expected-set(cells))],"errors":errors,"checksum_errors":checksum_errors,"pass_observed_rows":not errors and not checksum_errors,"max_tick_loss_delta":max_tick_delta,"max_episode_loss_delta":max_loss_delta,"max_offset_delta":max_offset_delta,"max_amplitude_delta":max_amplitude_delta,"max_slew_delta":max_slew_delta,"cells":summary,"file_inventory":inventory,"sample_traces":traces}

if __name__=="__main__":
    run=Path(sys.argv[1]);out=Path(sys.argv[2]);out.parent.mkdir(parents=True,exist_ok=True)
    result=check(run)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("manifest","file_inventory","sample_traces","cells","missing_cells")},allow_nan=False))
