#!/usr/bin/env python3
"""Render complete DECIDE diagnostic runs; no claim of independent test or safety."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def yes(v):
    if v not in ('True','False','true','false','1','0'):
        raise ValueError(f'invalid bool {v}')
    return v.lower() in ('true','1')


def load_rows(run):
    m=json.loads((run/'manifest.json').read_text())
    c=json.loads((run/'completion.json').read_text())
    s=json.loads((run/'status.json').read_text())
    if not c['complete'] or not s['complete']:
        raise ValueError('incomplete run: preserve raw outputs; do not promote')
    with (run/'episodes.csv').open() as f: rows=list(csv.DictReader(f))
    expected={tuple(x) for x in m['cells']}; n=m['episodes']
    groups=defaultdict(dict); pairing={}
    for r in rows:
        k=(r['family'],r['method'],int(r['delay_ticks'])); sid=r['scenario_id']
        if k not in expected or sid in groups[k]: raise ValueError('unexpected/duplicate row')
        v=float(r['postfault_loss'])
        if not np.isfinite(v) or not 0<=v<=4.00001: raise ValueError('invalid loss')
        p=(r['onset_step'],r['return_step'],r['speed_cmd_mps'])
        if pairing.setdefault(sid,p)!=p: raise ValueError('paired scenario metadata mismatch')
        groups[k][sid]=dict(loss=v,fail=yes(r['fell']),nonfinite=yes(r['nonfinite']),
                          offset=float(r['harmful_offset_rad']),progress=float(r['progress_m']))
    if set(groups)!=expected or len(rows)!=n*len(expected) or c['rows']!=len(rows):
        raise ValueError('missing rows or cells')
    ids=sorted(next(iter(groups.values())))
    if len(ids)!=n or any(sorted(g)!=ids for g in groups.values()): raise ValueError('unpaired rows')
    return m,groups,ids


def mean(g,key,ids): return float(np.mean([g[i][key] for i in ids]))


def summarize(m,groups,ids):
    cells=[]
    for (f,a,d),g in sorted(groups.items()):
        cells.append(dict(family=f,method=a,delay_ticks=d,n=len(ids),
            failures=sum(g[i]['fail'] for i in ids),nonfinite=sum(g[i]['nonfinite'] for i in ids),
            loss=mean(g,'loss',ids),offset_rad=mean(g,'offset',ids),progress_m=mean(g,'progress',ids)))
    return cells


def headroom(groups,ids,actions,families,delay):
    if not all((f,a,delay) in groups for f in families for a in actions): return None
    v=np.array([[[groups[f,a,delay][i]['loss'] for i in ids] for a in actions] for f in families])
    means=v.mean(axis=2)
    fixed=int(np.argmin(means.mean(axis=0))); per=means.argmin(axis=1)
    # Both selected on this diagnostic: optimistic in-sample reference, not deployed performance.
    fixed_cost=float(means[:,fixed].mean()); mode_cost=float(means[np.arange(len(families)),per].mean())
    oracle=float(v.min(axis=1).mean())
    swaps={}
    for a,b in [('motor_070','sensor_070'),('motor_055','sensor_055'),('motor_040','sensor_040')]:
        if a in families and b in families:
            i,j=families.index(a),families.index(b); x,y=int(per[i]),int(per[j])
            swaps[a+'__'+b]={'motor_best':actions[x],'sensor_best':actions[y],
                'motor_loss_penalty':float(means[i,y]-means[i,x]),'sensor_loss_penalty':float(means[j,x]-means[j,y]),
                'motor_extra_failures':sum(groups[a,actions[y],delay][s]['fail'] for s in ids)-sum(groups[a,actions[x],delay][s]['fail'] for s in ids),
                'sensor_extra_failures':sum(groups[b,actions[x],delay][s]['fail'] for s in ids)-sum(groups[b,actions[y],delay][s]['fail'] for s in ids)}
    return dict(delay_ticks=delay,best_fixed=actions[fixed],fixed_loss=fixed_cost,mode_selected_loss=mode_cost,
                mode_headroom=fixed_cost-mode_cost,clairvoyant_episode_loss=oracle,
                mode_actions=dict(zip(families,[actions[j] for j in per])),matched_swaps=swaps,
                note='In-sample selection, equal family weights; episode-wise minimum also selects realized noise. Not a causal policy or confidence interval.')


def render(m,cells,run,out,groups):
    acts=list(m['actions']); fam=list(m['families']); delays=sorted({c['delay_ticks'] for c in cells if c['delay_ticks']>=0})
    by={(c['family'],c['method'],c['delay_ticks']):c for c in cells}
    if delays and all((f,a,0) in by for f in fam for a in acts):
        fig,ax=plt.subplots(figsize=(10,4.8)); z=np.array([[by[f,a,0]['loss'] for a in acts] for f in fam]); im=ax.imshow(z,aspect='auto')
        for i,f in enumerate(fam):
            for j,a in enumerate(acts):
                q=by[f,a,0];ax.text(j,i,f"{q['loss']:.3f}\n{q['failures']}/{q['n']}",ha='center',va='center',color='white' if z[i,j]>.5*z.max() else 'black',fontsize=8)
        ax.set_xticks(range(len(acts)),acts);ax.set_yticks(range(len(fam)),fam);ax.set_title('Zero-delay diagnostic: loss / failures (privileged onset)');fig.colorbar(im,ax=ax,label='Capped tracking loss');fig.tight_layout();fig.savefig(out/'zero_delay_heatmap.png',dpi=180);plt.close(fig)
    if len(delays)>1:
        for f in fam:
            fig,ax=plt.subplots(figsize=(7,4)); count=0
            for a in acts:
                pts=[(d,by[f,a,d]['loss']) for d in delays if (f,a,d) in by]
                if len(pts)>1: ax.plot([d*m['dt_s']*1000 for d,_ in pts],[v for _,v in pts],marker='o',label=a);count+=1
            if count:
                ax.set(xlabel='Scheduled intervention delay (ms)',ylabel='Mean capped loss',title=f'{f}: recovery vs delay');ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(out/f'delay_{f}.png',dpi=180)
            plt.close(fig)
    # Recompute full per-episode loss from trace, then render one fixed ID per selected trace.
    seen=set()
    for file in sorted(run.glob('*__b*.npz')):
        with np.load(file,allow_pickle=False) as tr:
            name=file.stem.rsplit('__b',1)[0]; f,a,d=name.split('__');d=int(d[1:]);onset=tr['onset'];loss=tr['loss']
            if loss.shape[0]!=m['steps']: raise ValueError('trace horizon drift')
            for j,o in enumerate(onset):
                if not 0<=int(o)<len(loss) or not np.isfinite(loss[int(o):,j]).all(): raise ValueError('bad loss trace')
                sid=str(tr['scenario_id'][j]); key=(f,a,d,sid)
                if key in seen or sid not in groups[f,a,d]: raise ValueError('trace IDs mismatch')
                seen.add(key)
                if not np.isclose(loss[int(o):,j].mean(),groups[f,a,d][sid]['loss'],atol=2e-5,rtol=2e-5): raise ValueError('trace loss mismatch')
            if not file.name.endswith('__b0000.npz'): continue
            j=0;t=np.arange(len(loss))*m['dt_s'];active=tr['alive'][:,j].astype(bool); term=np.flatnonzero(tr['terminal'][:,j]);
            if len(term): active[term[0]+1:]=False
            def mask(x): return np.where(active,x,np.nan)
            fig,axes=plt.subplots(3,1,figsize=(8,7),sharex=True)
            axes[0].plot(t,tr['command'][:,j,0],label='original vx');axes[0].plot(t,tr['policy_command'][:,j,0],label='policy vx');axes[0].plot(t,mask(tr['velocity'][:,j,0]),label='measured vx');axes[0].set_ylabel('m/s');axes[0].legend(fontsize=8)
            leg=np.any(tr['physical_gain'][:,j,:]!=1,axis=0)|np.any(tr['sensor_scale'][:,j,:]!=1,axis=0)
            if not leg.any(): leg=np.ones(tr['rls_gain'].shape[-1],bool)
            axes[1].plot(t,tr['physical_gain'][:,j,:][:,leg].mean(axis=-1),label='true physical gain (eval)')
            axes[1].plot(t,tr['sensor_scale'][:,j,:][:,leg].mean(axis=-1),label='sensor scale (eval)');axes[1].plot(t,mask(tr['rls_gain'][:,j,:][:,leg].mean(axis=-1)),label='RLS apparent gain');axes[1].set_ylabel('Gain');axes[1].legend(fontsize=8)
            axes[2].plot(t,mask(np.max(np.abs(tr['effective'][:,j,:]),axis=-1)),label='max effective offset');axes[2].set_ylabel('rad');axes[2].set_xlabel('Time (s)');axes[2].legend(fontsize=8)
            for ax in axes:
                ax.axvline(onset[j]*m['dt_s'],ls='--',color='gray');
                if d>=0: ax.axvline((onset[j]+d)*m['dt_s'],ls=':',color='gray')
            fig.suptitle(f'{f} | {a} | delay {d} | first paired episode');fig.tight_layout();fig.savefig(out/f'trace_{name}.png',dpi=150);plt.close(fig)
    if len(seen)!=sum(len(g) for g in groups.values()): raise ValueError('missing trace episodes')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    m,g,ids=load_rows(a.run);cells=summarize(m,g,ids);a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'cells.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(cells[0]));w.writeheader();w.writerows(cells)
    h=[x for d in (0,2,5,10,20) if (x:=headroom(g,ids,list(m['actions']),list(m['families']),d)) is not None]
    (a.out/'headroom.json').write_text(json.dumps(h,indent=2,allow_nan=False)+'\n')
    render(m,cells,a.run,a.out,g)
    print(f'Validated {len(cells)} cells x {len(ids)} paired IDs. Exploratory headroom only; see cells.csv and headroom.json.')

if __name__=='__main__': main()
