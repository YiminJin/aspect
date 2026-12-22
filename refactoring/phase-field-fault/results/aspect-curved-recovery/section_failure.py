"""Locate the first section residual that exceeds the existing limit, without accepting a trial."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile
import re

import numpy as np

from hold_fe import ActivationPlane, G, root, recover, write
from common import native_read, limits
from plane import Plane
from retain import raw_bytes
import local_return as precision


def load(o, path):
    if path.exists():
        return native_read(path,o)
    with NamedTemporaryFile(dir=root) as f:
        f.write(raw_bytes(path))
        f.flush()
        return native_read(Path(f.name),o)


def stages(o,folder):
    accepted = (folder/"accepted.txt").read_text().splitlines()
    for j in range(1,len(accepted)+1):
        yield j,f"pair{j}",load(o,folder/f"pair{j}.bin")
    names = {re.match(r"^((?:low|high|rejected)\d+)\.bin",f.name)[1]
             for f in folder.iterdir() if re.match(r"^(?:low|high|rejected)\d+\.bin",f.name)}
    for name in sorted(names):
        yield 0,name,load(o,folder/(name+".bin"))


def diagnose(o, step, name, pair):
    for k,side in enumerate((pair.mid,pair.end)):
        s = side.s
        f = recover(o,s)
        live = side.keys
        C = o.integral(f["F"]*o.R)/G
        D = o.integral(f["F"]*f["Z"])
        U = o.integral(side.A)
        residual = D-C*s.f-s.slip
        denom = abs(D)+abs(C*s.f)+abs(s.slip)
        norm = abs(residual[live])/denom[live]
        capacity = abs(C[live]/side.C[live]-1)
        assert np.isfinite(norm).all() and np.isfinite(capacity).all()
        fail = (norm>=limits["equation"])|(capacity>=limits["capacity"])
        report = np.union1d(np.flatnonzero(fail),[norm.argmax(),capacity.argmax()])
        for j in report:
            i = live[j]
            yield dict(step=step,pair=name,stage=k,time=s.time,key=i,birth=s.birth[i],
                       x=o.rays.foot[i]*.0625,ds=o.ds[i],C=C[i],native_C=side.C[i],
                       D=D[i],f=s.f[i],V=s.V[i],theta=s.theta[i],U=s.slip[i],
                       raw=residual[i],scale=denom[i],equation=norm[j],capacity=capacity[j],
                       native_A_integral=U[i],A_gap=U[i]-s.slip[i],
                       A_gap_scaled=abs(U[i]-s.slip[i])/denom[i],
                       over=int(fail[j]),max_equation=int(j==norm.argmax()),
                       max_capacity=int(j==capacity.argmax()))



def crosscheck(o,folder):
    """Hold the ASPECT mixed and phase fields fixed. Rebuild the projected moments at 65 digits."""
    p = precision
    chart = p.Chart()
    val = p.value
    incoming = load(o,folder/"pair14.bin")
    previous = incoming.end.s
    for step in range(15,19):
        pair = load(o,folder/f"pair{step}.bin")
        dt = val(pair.end.s.time)-val(previous.time)
        keys = incoming.pending if step==15 else (420,1950)
        for k,side in enumerate((pair.mid,pair.end)):
            s = side.s
            f = recover(o,s)
            caps = o.integral(f["F"]*o.R)/G
            drives = o.integral(f["F"]*f["Z"])
            for key in keys:
                key = int(key)
                C,D = p.section(chart,s.u,s.d,key,6)
                c12,d12 = p.section(chart,s.u,s.d,key,12)
                U,T,V = val(previous.slip[key]),val(previous.theta[key]),val(previous.V[key])
                T = T or p.mp.one
                if not k:
                    base = U+p.alpha*dt*V,T+p.alpha*dt*(1-abs(V)*T/p.Dc)
                else:
                    v,t = val(pair.mid.s.V[key]),val(pair.mid.s.theta[key])
                    base = U+p.beta*dt*(V+v),T+p.beta*dt*(2-(abs(V)*T+abs(v)*t)/p.Dc)
                v,f0,age,_,_ = p.solve(C,D,base,p.alpha*dt)
                speed,force,slip = val(s.V[key]),val(s.f[key]),val(s.slip[key])
                native = val(side.C[key])
                native_drive = slip+native*force
                actual = D-C*force-slip
                values = dict(C=C,D=D,U=slip,force=force,speed=speed,
                              relative_native_C=native/C-1,relative_native_D=(native_drive-D)/D,
                              relative_FE_C=val(caps[key])/C-1,relative_FE_D=val(drives[key])/D-1,
                              residual=actual,equation=abs(actual)/(abs(D)+abs(C*force)+abs(slip)),
                              relative_order12_C=c12/C-1,relative_order12_D=d12/D-1,
                              delta_V=v-speed,delta_f=f0-force,delta_age=age-val(s.theta[key]),
                              relative_V=(v-speed)/max(abs(v),abs(speed)))
                yield dict(step=step,stage=k,key=key,time=s.time,
                           implied=1,**{tag:p.mp.nstr(x,25) for tag,x in values.items()})
        previous = pair.end.s



def consequence(o,folder,high):
    """At fixed fields, substitute only the two corrected forces in the phase variation.

    This is a sensitivity measurement on the refused trial. Neither the full
    mixed field nor the phase is solved again. Changes through the geometry
    itself are tested separately by comparing the two assembled reactions.
    """
    from types import SimpleNamespace
    from comparison import substitution
    from common import gate, wide

    lower = load(o,folder/"pair14.bin").end.s
    trial = load(o,folder/"pair15.bin").mid
    s = trial.s
    f = recover(o,s)
    changed = s.f.copy()
    keys = []
    for r in high:
        if r["step"]==15 and r["stage"]==0 and float(r["equation"])>=limits["equation"]:
            j = r["key"]
            keys.append(j)
            changed[j] += wide(r["delta_f"])
    assert set(keys)=={420,1950}
    samples = np.flatnonzero(np.isin(o.station,keys))
    add = substitution(o,SimpleNamespace(state=s,fields=f),SimpleNamespace(f=changed),samples)
    move = s.d>lower.d
    held = o.allowed & ~move
    fixed = f["phase"]/o.mass
    for label,signed in (("recorded",trial.rows),("regenerated",f["phase"]),
                         ("two_forces",f["phase"]+o.mass*add)):
        normalized = signed/o.mass
        virgin,ties = gate(o,s.theta>0,signed)
        yield dict(source=label,time=s.time,first=keys[0],second=keys[1],shifts=np.count_nonzero(add),
                   kkt=o.violation(s.d,lower.d,signed),min_held=min(normalized[held]),
                   negative_held=np.sum(normalized[held]<0),virgin=virgin,ties=" ".join(map(str,ties)),
                   signs_vs_recorded=np.sum((normalized[held]<0)!=(trial.rows[held]<0)),
                   gap=max(abs(normalized-fixed)),substitution=max(abs(add)),
                   maximum_held_shift=max(abs(add[held])),maximum_moving_shift=max(abs(add[move])),
                   velocity=max(abs(s.V[keys])),length=sum(o.ds[keys]),
                   power=sum(o.ds[keys]*s.f[keys]*s.V[keys]))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--output",type=Path,default=root/"native_failure")
    a = p.parse_args()
    o = ActivationPlane()
    a.output.mkdir(parents=True,exist_ok=True)
    rows = []
    for step,name,pair in stages(o,a.folder):
        for r in diagnose(o,step,name,pair):
            if r["over"]:
                print("Failed",*(r[k] for k in ("pair","stage","time","key","equation","capacity",
                                                "V","f","C","raw","A_gap_scaled")),flush=True)
            rows.append(r)
    write(a.output/"sections.csv",rows)
    print("Rows above a limit",sum(r["over"] for r in rows),flush=True)
    # Use the exported ASPECT quadrature only as a diagnostic. It is never
    # supplied to the acceptance test and cannot overturn the failure.
    geo = a.folder/"stage/geometry0.txt"
    measured = Plane(samples=geo if geo.exists() else geo.with_suffix(".txt.gz"))
    assert np.array_equal(o.station,measured.station) and np.array_equal(o.cell,measured.cell)
    fixed = []
    for j in range(15,19):
        name = f"pair{j}"
        fixed.extend(diagnose(measured,j,name,load(o,a.folder/(name+".bin"))))
    write(a.output/"sampled.csv",fixed)
    print("Recorded samples",max(r["equation"] for r in fixed),max(r["capacity"] for r in fixed),flush=True)
    high = list(crosscheck(o,a.folder))
    write(a.output/"precision.csv",high)
    changes = list(consequence(o,a.folder,high))
    write(a.output/"phase_response.csv",changes)
    for r in changes:
        print("Fixed field",r,flush=True)
    for r in high:
        if r["key"] in (420,1950) and not r["stage"] and r["step"]==15:
            print(r,flush=True)
