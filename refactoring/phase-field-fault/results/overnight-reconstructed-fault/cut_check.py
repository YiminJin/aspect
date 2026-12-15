"""Measured weak form, station histories and distinct error sources."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from queries import (directions, fixed, front, fronts, grids, labels, orders, panel_counts,
                     positions, rule, samples, schedule, steps)
from cut_reference import K, critical, discrete, drive, h, physical, reference, row, sections

root = Path(sys.argv[1])
output = root/"measure"


def write(name, rows):
    with (output/name).open("w") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def matched(a,b):
    return np.max(abs(a-b)/(1.e-10+1.e-9*abs(b)))


def inspect(path):
    a,b=[np.loadtxt(path/f"cuts-{n}-{p}/cuts.txt") for p in (1,2)]
    assert len(a)==len(b)==len(queries)
    np.testing.assert_allclose(np.loadtxt(path/f"cuts-{n}-1/labels.txt").T,rule(4,8),atol=2.e-15)
    metrics = dict(rank_ratio=matched(a,b), rank_f_Pa=max(abs(a[:,6]-b[:,6])),
                   power_ratio=matched(a[:,13],a[:,5]*a[:,6]),
                   virtual_ratio=matched(a[:,14],a[:,4]*a[:,6]),
                   velocity_return=max(abs(a[:,12]-a[:,5])),
                   scalar_error=max(abs(a[:,8])),
                   power_abs=max(abs(a[:,13]-a[:,5]*a[:,6])),
                   virtual_abs=max(abs(a[:,14]-a[:,4]*a[:,6])))
    for table in (a,b):
        assert matched(table[:,10],drive(table[:,6])) < 1
        assert max(abs(table[:,12]-table[:,5])) < 1.e-15
        assert max(abs(table[:,8])) < 1.e-15
        assert (table[:,5]*table[:,6]>=0).all()
    return metrics,dict(zip(queries,a))


def check_tangent():
    errors = []
    for amp in (0.,1.,2.):
        for s in positions:
            state = get(s,amp=amp)
            derivative = state[[7,11,16,18]]
            approx = []
            for step in steps:
                low, high = [get(s,amp=amp,delta=j*step) for j in (-1,1)]
                approx.append((high-low)[[6,10,15,5]]/(2*step))
            fine = (4*approx[1]-approx[0])/3
            if amp==0.:
                # At zero the aging law has a one-sided speed dependence.
                large = get(s,amp=amp,delta=steps[0])
                one_sided = (4*(high-state)-(large-state))[[6,10,15,5]]/steps[0]
                errors.append(abs(one_sided-derivative))
            errors.append(abs(fine-derivative))
    return np.max(errors,axis=0)


def transition(s, signal):
    crossing = np.flatnonzero(np.diff(np.signbit(signal)))
    if len(crossing)!=1:
        return np.nan
    j = crossing[0]
    return s[j]-signal[j]*(s[j+1]-s[j])/(signal[j+1]-signal[j])


def spatial():
    moving = np.array([get(.5,head=p) for p in fronts])
    exact = np.array([physical(.5,p) for p in fronts])
    fixed_states = np.array([get(s) for s in fixed])
    physical_x = np.array([physical(s,front) for s in fixed])
    fixed_error = transition(fixed,fixed_states[:,10]-1)-crossing
    moving_error = transition(fronts,moving[:,10]-1)-moving_crossing
    stationary = fronts>=.5
    position = get(.5)
    edge = [get(s) for s in (-.0001,.0001,.9999,1.0001)]
    assert edge[0][0]==edge[3][0]==edge[0][9]==edge[3][9]==0
    assert edge[2][6]>50.e6 and edge[1][6]==0.
    for s in labels:
        stopped = get(s,amp=0.)
        assert stopped[5]==stopped[6]==0. and abs(stopped[9]-(1.25+.25*s))<1.e-14
        np.testing.assert_allclose(get(s)[[5,6]],-get(s,amp=-1.)[[5,6]],rtol=1.e-13,atol=1.e-19)
    reference_f = np.r_[physical_x[:,1],exact[:,1]]
    fe_f = np.r_[fixed_states[:,6],moving[:,6]]
    signals = 1-drive(reference_f)
    error = np.max(abs(signals-(1-drive(fe_f))))
    wrong = np.signbit(signals)!=np.signbit(1-drive(fe_f))
    resolved = abs(signals)>error
    assert not np.any(wrong & resolved)

    if angle==23 and offset==.37:
        for x, test, expected in zip(fixed, fixed_states, physical_x):
            curves.append(dict(n=n,s=x,force=test[6],reference=expected[1],
                               velocity=test[5],age=test[9],margin=1-test[10]))
    age = travel = mixed_travel = 0.
    for head,amp in [(p,1.) for p in fronts[::12]]+[(front,2.)]:
        for s in labels:
            test = get(s,head,amp)
            ref = physical(s,head,amp)
            travel = max(travel,abs(test[5]-ref[0])*2*h)
            age = max(age,abs(test[9]-ref[2]))
            mixed_travel = max(mixed_travel,test[17]-abs(test[5]))
    return dict(fixed_error_m=fixed_error,moving_error_m=moving_error,
                stationary_leak_Pa=max(abs(moving[stationary,6])),
                force_max_Pa=max(abs(reference_f-fe_f)),
                travel_max_m=travel,age_max_s=age,
                extra_absolute_m_s=mixed_travel,signs=len(wrong),wrong=sum(wrong),
                unresolved=sum(~resolved),envelope=error,
                station_s=.5,station_travel_m=2*h*position[5],station_age_s=position[9],
                station_f=position[6],edge_limit=edge[2][6])


def receiver_tests():
    # Fixed independent receiver and a shrinking test
    # approaching the free-decision boundary from the retention side.
    for name, head, center, width in (
        ("fixed",front,.431,.048),
        ("shrinking",front,crossing+1.e-4/n,.2/n)):
        x = fixed
        values = np.array([get(s) for s in x])
        force = values[:,6]
        coarse_x, coarse_w = rule(1,64,center-width/2,width)
        true_force = np.array([physical(s,head)[1] for s in coarse_x])
        exact,onset = row(coarse_x,coarse_w,true_force,center,width)
        for pitch in (1,2):
            # This sample grid intentionally underresolves shrinking variations.
            r,t = row(x[::pitch],np.full_like(x[::pitch],.001*pitch),force[::pitch],center,width)
            test_rows.append(dict(**base,name=name,center=center,span=width,pitch=.001*pitch,
                                  raw=r,exact=exact,margin=abs(exact),absolute_error=abs(r-exact),
                                  onset=t,reference_onset=onset,wrong=int(np.signbit(r)!=np.signbit(exact)),
                                  unresolved=int(not np.isfinite(r) or abs(exact)<=abs(r-exact)),frozen=0.))


def refinement():
    ref=np.array([physical(s,front) for s in samples])
    for order in orders:
        fe=np.array([get(x,order=order) for x in samples])
        fine=np.array([get(x,order=16) for x in samples])
        quadrature.append(dict(**base,order=order,force_quad_Pa=max(abs(fe[:,6]-fine[:,6])),
                               force_physical_Pa=max(abs(fe[:,6]-ref[:,1])),
                               age_quad_s=max(abs(fe[:,9]-fine[:,9])),
                               travel_quad_m=2*h*max(abs(fe[:,5]-fine[:,5]))))
    for panels in panel_counts:
        x, w = rule(panels,4)
        v, f = np.array([get(s)[[5,6]] for s in x]).T
        true = np.array([physical(s,front) for s in x])
        lines.append(dict(**base,panels=panels,power_W_m=w@(v*f),true_W_m=true_power,
                          total_error=w@(v*f)-true_power,physical_quad=w@(true[:,0]*true[:,1])-true_power,
                          force_N_m=w@f,force_error=w@f-true_force,
                          speed_rms=np.sqrt(w@((v-true[:,0])**2)),
                          force_rms=np.sqrt(w@((f-true[:,1])**2))))


def independent():
    ratios, errors, speeds, roots = [], [], [], []
    for amp in (1.,2.):
        for s in samples:
            state = get(s,amp=amp)
            target = np.array(discrete(n,angle,offset,front,s,amp,8))
            dense = discrete(n,angle,offset,front,s,amp,24)
            ratio = matched(state[[1,2,5,6,9]],target)
            ratios.append(ratio)
            root = np.array(reference(state[1],state[2],s))
            roots.append(matched(state[[5,6,9]],root))
            if ratio>1 or (target[2]!=0 and abs(state[5]/target[2]-1.)>1.e-9):
                tiny.append(dict(**base,s=s,amplitude=amp,load=state[1],target=target[0],v=state[5],
                                 expected=target[2],force=state[6],f_expected=target[3],ratio=ratio))
            assert max(abs(state[6]),abs(target[3]))<1.e-6 or ratio<1
            errors.append([abs(state[6]-target[3]),abs(state[6]-dense[3]),abs(state[9]-dense[4])])
            if target[2]!=0.:
                speeds.append(abs(state[5]/target[2]-1.))
    e = np.max(errors,axis=0)
    assert max(roots)<1.
    return dict(root_ratio=max(roots),same_ratio=max(ratios),same_f=e[0],same_relative_speed=max(speeds),dense_f=e[1],dense_age=e[2])


tiny = []
queries = list(dict.fromkeys(schedule()))
crossing = brentq(lambda s: physical(s,front)[1]-10.e6,front,front+.18)
moving_crossing = brentq(lambda p: physical(.5,p)[1]-10.e6,.32,.56)
true_power = quad(lambda x: np.prod(physical(x,front)[:2]),0,1,points=[front,front+.18],epsabs=1.e-10)[0]
true_force = quad(lambda x: physical(x,front)[1],0,1,points=[front,front+.18])[0]
print("Physical front, moving front, power, force",crossing,moving_crossing,true_power,true_force)
all_rows, quadrature, lines, test_rows, curves, before = [],[],[],[],[],[]
for n in grids:
    original,_ = inspect(root)
    metrics,data = inspect(root/"precise")
    before.append(dict(n=n,**original,after=metrics["power_ratio"]))
    assert max(metrics[k] for k in ("rank_ratio","power_ratio","virtual_ratio"))<1.
    for angle, offset in directions:
        base = dict(n=n,angle=angle,shift=offset)

        def get(s,head=front,amp=1.,delta=0.,order=8):
            return data[angle,offset,head,amp,s,delta,order]

        df,dr,dw,dv = check_tangent()
        assert df<.001 and dr<1.e-9 and dw<1.e-7 and dv<1.e-12
        all_rows.append(dict(**base,**metrics,**independent(),**spatial(),
                             fd_force=df,fd_drive=dr,fd_weak=dw,fd_v=dv))
        receiver_tests()
        refinement()
    print(n, {k:max(abs(r[k]) for r in all_rows[-8:]) for k in
              ("same_ratio","dense_f","fd_force","fd_drive","fd_weak","fd_v","wrong","travel_max_m")},flush=True)
for file, rows in [("tiny",tiny),("cuts",all_rows),("quadrature",quadrature),("line",lines),
                   ("rows",test_rows),("profile",curves),("work",before)]:
    write(file+".csv",rows)
