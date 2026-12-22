"""Substitute recorded quadrature coordinates one at a time at the first refused native stage."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from hold_fe import ActivationPlane, root, write
from section_failure import load
from local_return import Chart, mp, G, factor, value


def contribution(d, u, v, line, R, complements=None):
    """Positive compliance in m/Pa, holding the observed nine phase coefficients fixed."""
    if complements is None:
        complements = 1-u,1-v
    bx,by = ([b*b,2*x*b,x*x] for x,b in zip((u,v),complements,strict=True))
    phase = mp.fsum(z*bx[j%3]*by[j//3] for j,z in enumerate(d))
    H = factor*phase*(1+phase)/(1-phase)**2
    return line*R*H/(1+H)/G


def evaluate(o, chart, native, key, data, details):
    """Use the original grid vertices. Distinguish the projected foot from the sample point."""
    d = native.s.d
    left,right = o.first[key:key+2]
    recorded = data[left:right]
    old = chart.stations[key]
    observed = value(recorded[0,3])
    assert np.all(recorded[:,3]==recorded[0,3])
    assert np.all(recorded[:,1]==key)
    ideal = list(chart.samples(key))
    nearest = list(chart.samples(key,rounding="foot"))
    chart.stations[key] = (*old[:3],observed,*old[4:])
    clipped = list(chart.samples(key))
    chart.stations[key] = old
    height,slope,second = chart.jet(observed)
    total = defaultdict(lambda:mp.zero)
    rows = set()
    spans = set()
    for i,(q,a,b,r) in enumerate(zip(ideal,nearest,clipped,recorded,strict=True)):
        cell = q[0]
        assert cell==a[0]==b[0]==o.cell[left+i]
        assert q[1]==a[1]==b[1]==r[2]
        phase = d[9*cell:9*cell+9]
        if not phase.any():
            continue
        rows.update(9*cell+np.flatnonzero(phase))
        spans.add((q[13]-q[12],a[13]-a[12],b[13]-b[12]))
        values = [value(t) for t in phase]
        def add(name,u,v,line,metric):
            out = contribution(values,u,v,line,metric)
            total[name] += out
            return out
        exact = add("chart",q[2],q[4],q[10],q[11])
        # Distinguish rounding the final quadrature data from rounding
        # the foot before clipping. No modified data enter the FE run.
        x,X,y,Y,w,z = (value(float(q[j])) for j in (2,3,4,5,10,11))
        add("late_round",x,y,w,z)
        total["rounded_distances"] += contribution(values,x,y,w,z,(X,Y))
        add("nearest_foot",a[2],a[4],a[10],a[11])
        add("measured_foot",b[2],b[4],b[10],b[11])
        u,v,dr = map(value,(r[4],r[5],r[7]))
        width,depth = q[6:8]
        x0,y0 = chart.x[cell%36],chart.y[cell//36]
        y = y0+depth*v
        J = 1-second*(y-height)/(1+slope**2)
        R = 1/J**2
        local = (observed-x0-slope*(y-height))/width
        # Two independently rounded scalar coordinates on the ideal chart.
        add("unit_u",u,q[4],q[10],q[11])
        add("unit_v",q[2],v,q[10],q[11])
        add("measured_line",q[2],q[4],dr*R,R)
        add("measured_basis",u,v,q[10],q[11])
        add("local_distance",local,v,dr*R,R)
        add("rounded_unit",value(float(local)),v,dr*R,R)
        point = value(float(x0+width*local))
        add("rounded_point",(point-x0)/width,v,dr*R,R)
        actual = add("export",u,v,dr*R,R)
        parameters = dict(exact_u=q[2],unit_u=u,exact_v=q[4],unit_v=v,foot_shift=observed-old[3],
                          x_error=(u-q[2])*width,y_error=(v-q[4])*depth,
                          x_arithmetic=(u-local)*width,span=q[13]-q[12],
                          exact_C=exact,export_C=actual,geometric_ratio=actual/exact-1)
        details.append(dict(key=key,point=left+i,cell=cell,
                            **{k:mp.nstr(t,22) for k,t in parameters.items()}))
    native_c = value(native.C[key])
    assert native_c>0 and total["chart"]>0
    ratios = {name:mp.nstr(t/total["chart"]-1,23) for name,t in total.items() if name!="chart"}
    if key in (420,1950):
        # The single positive basis is proportional to z²(L-z)² on
        # the clipped interval. Its integral varies as the fifth power.
        assert rows==({3329} if key==420 else {4446})
        (length,nearest_length,measured_length), = spans
        ratios.update(length=mp.nstr(length,20),
                      nearest_fifth=mp.nstr((nearest_length/length)**5-1,20),
                      measured_fifth=mp.nstr((measured_length/length)**5-1,20))
    return dict(key=key,rows=" ".join(map(str,sorted(rows))),points=right-left,
                foot=mp.nstr(old[3],20),shift_m=mp.nstr(observed-old[3],18),
                reference=mp.nstr(total["chart"],23),native=mp.nstr(native_c/total["chart"]-1,23),
                reconstruction=mp.nstr(total["export"]/native_c-1,23),**ratios)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--output",type=Path,default=root/"native_failure")
    arg = parser.parse_args()
    arg.output.mkdir(exist_ok=True,parents=True)
    o = ActivationPlane()
    chart = Chart()
    pair = load(o,arg.folder/"pair15.bin")
    low = load(o,arg.folder/"pair14.bin")
    pending = low.pending
    assert len(pending)==24 and set(pending)==set(np.flatnonzero(pair.mid.s.birth==low.end.s.time))
    table = arg.folder/"stage/geometry0.txt"
    geometry = np.loadtxt(table if table.exists() else table.with_suffix(".txt.gz"))
    geometry = geometry[geometry[:,0].argsort()]
    assert np.array_equal(geometry[:,0],np.arange(len(o.station)))
    assert np.array_equal(geometry[:,1],o.station)
    rows = []
    results = [evaluate(o,chart,pair.mid,int(k),geometry,rows) for k in pending]
    write(arg.output/"geometry.csv",results)
    write(arg.output/"samples.csv",rows)
    print("Maximum relative reconstruction error on the 24 new keys",
          max(abs(float(r["reconstruction"])) for r in results),flush=True)
    for name in ("late_round","rounded_distances","nearest_foot","measured_foot","native"):
        values = [abs(float(r[name])) for r in results]
        print(name,"maximum relative C discrepancy",max(values),"at or above 1e-11",
              sum(x>=1.e-11 for x in values),flush=True)
    for r in results:
        if r["key"] in (420,1950):
            print(r,flush=True)
