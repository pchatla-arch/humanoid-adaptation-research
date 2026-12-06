"""Synthetic analyzer check. Not a robot experiment."""
import sys, tempfile, json, csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/g1'))
import analyze_gate as A
import numpy as np
with tempfile.TemporaryDirectory() as td:
    p=Path(td); families=['motor_070','sensor_070']; actions=['w000','w100']; rows=[]; keys=[]
    for f in families:
        for a in actions:
            k=(f,a,0);keys.append(k); good=(f=='motor_070' and a=='w100') or (f=='sensor_070' and a=='w000'); loss=.1 if good else .5
            for j in range(2):
                rows.append(dict(family=f,method=a,delay_ticks=0,scenario_id=f's{j}',onset_step=1,return_step=-1,speed_cmd_mps=.5,postfault_loss=loss,fell='False',nonfinite='False',harmful_offset_rad=.01,progress_m=.5))
            z=np.ones((3,2,2));cmd=np.zeros((3,2,3)); alive=np.ones((3,2),bool)
            np.savez(p/f'{f}__{a}__d0__b0000.npz',onset=[1,1],scenario_id=['s0','s1'],loss=np.full((3,2),loss),alive=alive,terminal=~alive,command=cmd,policy_command=cmd,velocity=cmd,physical_gain=z,sensor_scale=z,rls_gain=z,effective=z*.01)
    with (p/'episodes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (p/'manifest.json').write_text(json.dumps(dict(cells=keys,episodes=2,actions=dict.fromkeys(actions),families=dict.fromkeys(families),dt_s=.02,steps=3)))
    (p/'completion.json').write_text(json.dumps(dict(complete=True,rows=len(rows))))
    (p/'status.json').write_text(json.dumps(dict(complete=True)))
    m,g,ids=A.load_rows(p); h=A.headroom(g,ids,actions,families,0)
    assert abs(h['mode_headroom']-.2)<1e-9
    assert abs(h['matched_swaps']['motor_070__sensor_070']['motor_loss_penalty']-.4)<1e-9
    out=p/'fig';out.mkdir();A.render(m,A.summarize(m,g,ids),p,out,g);assert (out/'zero_delay_heatmap.png').exists()
    print('PASS: paired fixture, headroom, action swap, trace loss re-derivation, rendering (synthetic only).')
    rows.append(rows[0])
    with (p/'episodes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    try: A.load_rows(p); raise AssertionError('duplicate accepted')
    except ValueError: print('PASS: duplicate rejected')
