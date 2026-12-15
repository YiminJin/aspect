"""Freeze a common accepted parent. Compare age operations at actual trial speeds."""
from pathlib import Path
import sys
import numpy as np
from coupled import Model,Coupled,age,table


def compare(root):
    m=Model(55,True)
    solver=Coupled(m,True)
    old=m.initial()
    for _ in range(1704):
        old=solver.trial(old,1/8192.).end
    i=20
    assert old.t==213/1024. and abs(m.x[i]-.44183949)<1.e-8
    p=m.P[i]
    k,l=np.flatnonzero(p)
    sampled=p@old.theta
    data=[]
    for h in 2.**-np.arange(10,27,2):
        stage=solver.trial(old,2*h)
        w,v=stage.station_v,stage.v[i]
        old_age=age(np.array(v),sampled,h)
        new_age=p@age(w,old.theta,h)
        lead=p@(old.theta*abs(w))-sampled*abs(v)
        data.append(dict(t_s=old.t,h_s=h,x_m=m.x[i],V_um_s=v,W_left_um_s=w[k],W_right_um_s=w[l],
                         old_s=old_age,new_s=new_age,lead=lead,actual_s=old_age-new_age,
                         ratio=(old_age-new_age)/h,remainder_s=old_age-new_age-h*lead))
    table(root/"measure/parent.csv",data)


if __name__=="__main__":
    compare(Path(sys.argv[1]))
