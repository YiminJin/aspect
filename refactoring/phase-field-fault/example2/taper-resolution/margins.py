"""Extract only diagnostic stages paired with accepted strip publications."""
import csv
from pathlib import Path
import math
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
WORK=ROOT/'build-granite-taper-resolution'

def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def extract(folder,step):
    strips=table(folder/f'granite-strips-{step:04}.csv')
    prior=table(folder/f'granite-strips-{step-1:04}.csv')
    t=float(strips[0]['time_s'])
    t0=float(prior[0]['time_s'])
    rows=[r for rank in range(4) for r in table(folder/f'margin-{step}-r{rank}.csv')]
    assert rows and all(abs(float(r['dt'])-(t-t0))<2e-15 for r in rows)
    assert len(rows)==len({(r['cell'],r['j']) for r in rows})
    patch=[r for r in rows if int(r['patch'])]
    for r in rows:
        assert abs(sum(float(r[k]) for k in ('AT1','volume','faces'))-float(r['drive'])-float(r['net'])) < 2e-10
    area=math.fsum(float(r['AT1']) for r in patch)/60000
    assert abs(area-.03125**2)<1e-12,(area,folder,step)
    eligible=[r for r in rows if int(r['eligible'])]
    record=strip_metrics(strips,step,t0)
    record['eligible_rows']=len(eligible)
    def summarize(prefix,selected):
        for k in ('AT1','volume','faces','drive','net'):
            record[prefix+'_'+k]=math.fsum(float(r[k]) for r in selected) if selected else ''
        for k in ('drive','net'):
            record[prefix+'_'+k+'_norm']=record[prefix+'_'+k]/record[prefix+'_AT1'] if selected else ''
    summarize('patch',patch)
    for name,group in [('best',eligible),('first',[r for r in eligible if int(r['first'])])]:
        best=min(group,key=lambda r:float(r['normalized'])) if group else None
        summarize(name,[best] if best else [])
        record[name+'_cell']=best['cell'] if best else ''
        record[name+'_j']=int(best['j']) if best else ''
    record['max_drive_norm']=max((float(r['drive'])/float(r['AT1']) for r in eligible),default='')
    return record

def strip_metrics(strips,step,t0):
    t=float(strips[0]['time_s'])
    x=np.array([float(r['xi']) for r in strips])
    v=np.array([float(r['V']) for r in strips])
    formed=np.array([bool(int(r['formed'])) for r in strips])
    # Resolve right-taper activation locally, and keep a distinct whole-seed rate.
    taper=(x>=1.-.03125)&(x<1.125)&formed
    record=dict(step=step,mid_s=(t+t0)/2,end_s=t,V_seed=max(v[formed]),V_taper=max(v[taper]),
                formed=int(formed.sum()))
    record.update(V_abs_seed=max(abs(v[formed])),V_abs_taper=max(abs(v[taper])),
                  V_min_seed=min(v[formed]),V_min_taper=min(v[taper]))
    # Linear interpolation on the common physical coarse centres, no extrapolation.
    for k in range(30,36):
        record[f'V_at_{k}']=np.interp((k+.5)*.03125,x,v)
    for threshold in (.01,.1):
        ids=np.flatnonzero(formed & (x>.609375) & (v>=threshold))
        edge=''
        if len(ids):
            i=ids[-1]
            edge=x[i]
            if i+1<len(v) and formed[i+1] and v[i+1]<threshold:
                edge+=(x[i+1]-x[i])*(threshold-v[i])/(v[i+1]-v[i])
        record[f'edge_{threshold}']=edge
    return record

def append(dest,record):
    exists=dest.exists() and dest.stat().st_size
    with dest.open('a') as f:
        out=csv.DictWriter(f,fieldnames=record)
        if not exists: out.writeheader()
        out.writerow(record)
