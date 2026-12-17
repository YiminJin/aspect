"""Replay condensed strip exports through the independent SI operator."""
from collections import defaultdict
from pathlib import Path
import csv
import sys

import numpy as np

from resolve import Continuation, D, beta, incoming, pair, peak, work
from measure import fastest
from mixed_path import age, wide
from driver_checks import check_stage
from damage_reference import write
from verify import crack_energy, energy, frames


def reference(folder,name,q):
    if name.startswith("bound"):
        i = int(name[5])
        step = int(np.loadtxt(folder/"events.csv",delimiter=",",skiprows=1)[i-1,0])
        name = f"probe{step}-{q}"
    return pair(folder,name)


def verify(root,n,law,group):
    s = Continuation(root/"input",n,law)
    job = root/group/f"{n}-{law}"
    hold = group=="hold"
    parts = len((job/"task").read_text().splitlines()[1:])//2
    folder = root/(f"h1-{parts}" if hold else "r1")/job.name
    base = crack_energy(s,s.parent().b)
    tables = defaultdict(list)
    for name in ["cuts.bin","fields-0.bin","points-0.bin","steps.txt"]:
        assert (job/"out"/name).read_bytes()==(root/"baseline/inputs"/job.name/"out"/name).read_bytes()

    times = (job/"task").read_text().splitlines()
    assert times[0]=="resolved"
    loads = list(csv.reader((job/"loads.csv").open()))
    assert len(loads)==len(times)-1
    clocks = {}
    for task,values in zip(times[1:],loads):
        parent,name,mode,left,right,fork,_ = task.split()
        print(job.name,group,name,flush=True)
        left,q,fork = map(float,(left,right,fork))
        assert (fork>=0)==hold and q>left
        dt = D*(q-left)
        if mode=="trial":
            mode = "coupled"
        _,old = frames(s,job/(parent+".bin"))
        old[0].load = beta(D*(fork if hold else left))
        if parent not in clocks:
            if hold:
                ref = pair(root/"r1"/job.name,parent)[1]
                assert left==fork==ref.q
            else:
                ref = incoming(root,n,law,1,mode)
                assert left==ref.q
            clocks[parent] = np.array([old[0].age,ref.state.age],wide)
        initial = energy(s,old[0],old[3],old[4],base)
        mid,end = frames(s,job/(name+".bin"))
        m,e = reference(folder,name,q)
        assert e.q==q and m.q==(left+q)/2 and values[0]==name and float(values[-1])==dt/2
        for tag,record,lower,point,h,v,index in [
                ("m",mid,old,m,dt/2,None,1),("e",end,mid,e,dt,mid[2],2)]:
            scale = float(values[index])
            error = abs(scale*.9/64-point.state.load)
            assert error<5.e-16
            if hold:
                assert values[1]==values[2]==loads[0][1] and point.state.load==old[0].load
            final,errors,stats,location = check_stage(s,base,old,lower,record,point,mode,h,v,hold)
            advanced = age(clocks[parent],np.array([mid[2],m.rate],wide),h)
            errors["age_remainder"] = peak(record[0].age-point.state.age-(advanced[0]-advanced[1]))
            assert errors["age_remainder"]<1.e-14
            common = dict(name=name,mode=mode,stage=tag,q=point.q)
            tables["physical"].append(dict(**common,beta_error=error,**stats))
            tables["offsets"].append(dict(**common,**errors))
            tables["sources"].append(dict(**common,**location))
        clocks[name] = advanced
        terms = work(s,old,mid,end,initial,final,dt)
        tables["work"].append(dict(name=name,mode=mode,q=q,**terms))
        if hold:
            if parent=="event4-coupled":
                k = fastest(abs(old[2]))
                assert k==fastest(abs(ref.rate))
            tables["speeds"].append(dict(mode=mode,q=q,elapsed_s=D*(q-fork),k=k,
                  x=s.op.x.x[k],before=old[2][k],mid=mid[2][k],after=end[2][k],peak=peak(end[2]),
                  delta_U=dt*mid[2][k],rate_offset=end[2][k]-e.rate[k],beta=old[0].load))
        if name.startswith("bound"):
            target = [.01,.1,.5,1.][int(name[5])-1]
            u = peak(end[0].travel)*1.e6
            tables["bracket"].append(dict(name=name,q=q,target=target,U_Dc=u))
            assert (u>=target)==name.endswith("hi"),(name,u,target)
    for table,rows in tables.items():
        write(job/(table+".csv"),rows)


if __name__=="__main__":
    root,n,law,group = sys.argv[1:]
    verify(Path(root),int(n),law,group)
