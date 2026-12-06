#!/usr/bin/env python3
"""Validate actual CPU G1 smoke traces. Fails closed; synthetic checks are not G1."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def check(run):
    m=json.loads((run/'manifest.json').read_text())
    s=json.loads((run/'status.json').read_text())
    if m['stage']!='smoke' or not s['complete'] or m['impl']!='jax':
        raise ValueError('require complete JAX smoke')
    with (run/'episodes.csv').open() as f: rows=list(csv.DictReader(f))
    if len(rows)!=len(m['cells'])*m['episodes']: raise ValueError('incomplete rows')
    for row in rows:
        if row['nonfinite'].lower()=='true': raise ValueError('nonfinite physics')
        if float(row['max_correction_rad'])>.20001 or float(row['max_slew_rad_s'])>2.0001:
            raise ValueError('requested correction constraint violation')
    groups={}
    for family,method,d in m['cells']:
        pattern=f'{family}__{method}__d{d}__b*.npz'
        paths=sorted(run.glob(pattern))
        if not paths: raise ValueError('missing trace '+pattern)
        parts=[]
        for path in paths:
            with np.load(path,allow_pickle=False) as z: parts.append({k:z[k] for k in z.files})
        t={k:np.concatenate([p[k] for p in parts],axis=0 if k in ('onset','scenario_id') else 1) for k in parts[0]}
        if len(t['onset'])!=m['episodes']: raise ValueError('missing trace IDs')
        groups[family,method,d]=t
        onset=t['onset']; clock=np.arange(m['steps'])[:,None]
        expected=clock>=onset[None,:]
        # Terminal tick is real; later lane resets are not valid observations.
        live=np.cumsum(t['terminal'].astype(int),axis=0)-t['terminal'].astype(int)==0
        if not np.array_equal(t['plant_fault_active'][live],expected[live]):
            raise ValueError('plant schedule not aligned with trace clock')
        g,s=m['families'][family]
        leg=t['leg_mask'].astype(bool)
        applied=expected[:,:,None]&leg
        for k,value in (('physical_gain',g),('sensor_scale',s)):
            if not np.allclose(t[k],np.where(applied,value,1.)):
                raise ValueError(k+' schedule mismatch')
        if method in m['actions']:
            w,c=m['actions'][method]
            enabled=clock>=onset[None,:]+d
            if not np.array_equal(t['intervention_active'],enabled): raise ValueError('start mismatch')
            if not np.allclose(t['policy_command'],t['command']*np.where(enabled[:,:,None],c,1.)): raise ValueError('command scaling mismatch')
            if np.max(np.abs(t['effective'][~enabled]),initial=0)>1e-5: raise ValueError('pre-intervention correction')
            if w==0 and np.max(np.abs(t['effective']),initial=0)>1e-5: raise ValueError('zero action not zero')
    def equivalent(a,b,mask=None):
        if not np.array_equal(a['scenario_id'],b['scenario_id']) or not np.array_equal(a['onset'],b['onset']):
            raise ValueError('paired identity mismatch')
        for k in ('qpos','qvel','command','velocity','loss'):
            x,y=a[k],b[k]
            if mask is not None: x,y=x[mask],y[mask]
            if not np.allclose(x,y,rtol=1e-5,atol=2e-5,equal_nan=False): raise ValueError('paired prefix/identity differs: '+k)
    h=groups['healthy','none',-1]; s=groups['sensor_055','none',-1]
    equivalent(h,s); equivalent(h,groups['healthy','w000',0])
    # Noise draw is shared; y_scaled-y_nominal = (scale-1)*physical_effort for same no-adapter plant.
    e=(s['pkt_torque']-h['pkt_torque'])-(s['sensor_scale']-1.)*h['physical_effort']
    if not np.allclose(e,0,atol=2e-4,rtol=1e-5): raise ValueError('effort injection/noise alignment mismatch')
    for f in ('healthy','motor_055','sensor_055'):
        base=groups[f,'w000',0]; delayed=groups[f,'w100',5]
        before=np.arange(m['steps'])[:,None]<base['onset'][None,:]+5
        equivalent(base,delayed,before)
    print('PASS: complete actual JAX smoke, paired state/effort identity, scheduled intervention/derating and requested bounds.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    check(p.parse_args().run)
