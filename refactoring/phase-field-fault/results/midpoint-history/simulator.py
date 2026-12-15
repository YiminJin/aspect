"""Feed one Q2 unloading endpoint to the unmodified frozen Simulator route."""
from pathlib import Path
import sys
import numpy as np

from history import Slab, G, ramp, branch, check, save
from slip_control import leggauss
from resistance import run,aging

signed_law = sys.argv[-1]=="signed"
if signed_law:
    sys.argv.pop()
base,out = map(Path,sys.argv[1:3])
slab = Slab(base,"base-128","Q2")
s = slab.s
absolute = np.zeros_like(s.x,dtype=np.longdouble)
signed = absolute.copy()
samples = []


def collect(i,parent,mid,end,row):
    if row["stage"]=="hold":
        samples.append((parent,end,row))
    else:
        signed[:] += end["a"]-parent["a"]
        absolute[:] += abs(end["a"]-parent["a"])


ages = []
if signed_law:
    def record(i,parent,mid,end,row,before,after):
        collect(i,parent,mid,end,row)
        if row["stage"]=="hold":
            ages.append(before)
    run(slab,"signed",.1,4,record)
else:
    end,_ = ramp(slab,.1,record=collect)
    branch(slab,end,"wall",1,4,record=collect)
old,new,row = samples[0]
xi,w = leggauss(8)
padding = s.cells//2


def extend(data,outer,order=8):
    return np.pad(data,padding*order,constant_values=outer)


def export():
    # L2 projection into the production DGQ2 stress field, sampled at nodal y.
    P = np.polynomial.legendre.legvander(xi,2)
    values = np.polynomial.legendre.legvander(np.array([-1.,0.,1.]),2)
    coeff = (old["t"].reshape(-1,8)@(P*w[:,None]/2))*np.array([1,3,5])
    stresses = (coeff@values.T).ravel()
    gradient = ((new["t"]-old["t"])/G+new["a"]-old["a"])/row["dt"]
    gradient = extend(gradient,(new["T"]-old["T"])/(G*row["dt"])).reshape(-1,8)
    mean = gradient@(w/2)
    slope = gradient@(1.5*w*xi)
    velocity = np.zeros(2*len(mean)+1)
    velocity[2::2] = s.dz*np.cumsum(mean)
    velocity[1::2] = velocity[:-1:2]+s.dz*(mean/2-slope/4)
    check(velocity[-1],0.,1.e-15,0.)
    velocity[-1] = 0.
    if signed_law:
        (out/"age.txt").write_text(str(ages[0]))
    np.savetxt(out/"side.txt",velocity)
    with (out/"parent.txt").open("w") as stream:
        for field in (extend(old["D"][s.ids],0.,3),extend(stresses,old["T"],3),
                      extend(old["a"],0.),extend(signed,0.),extend(absolute,0.)):
            print(*field,file=stream)
    print("target",float(row["change"]),float(row["local"]),
          "stress projection",float(np.max(abs((coeff@P.T).ravel()-old["t"]))))


def analyze(directory):
    results = []
    # Native row order is unchanged on this fixed, single-rank grid.
    previous = None
    for i,(before,after,step) in enumerate(samples[:1 if signed_law else 2],1):
        with (directory/f"step-{i}-0.txt").open() as stream:
            time,dt,left,right,accepted,slip,f,age = np.fromstring(stream.readline(),sep=" ")
            table = np.loadtxt(stream)
        j = 8*table[:,0].astype(int)+table[:,1].astype(int)
        weight = table[:,2]/.015625
        incoming,raw,published = np.split(table[:,3:],3,axis=1)
        if previous is None:
            previous = np.column_stack((extend(before["a"],0.)[j],extend(signed,0.)[j],
                                        extend(absolute,0.)[j]))
        else:
            np.testing.assert_array_equal(previous_coordinates,table[:,:3])
        net = weight@(published[:,1:]-previous)
        native_delta = raw[:,1]-incoming[:,1]
        check(raw[:,2]-incoming[:,2],native_delta)
        check(raw[:,3]-incoming[:,3],abs(native_delta))
        check(.5*dt*(left+right),weight@native_delta)
        check(left,accepted)
        if signed_law:
            check(age,aging(ages[i-1],(left+right)/2,dt))
        results.append(dict(step=i,time=time,dt=dt,left=left,right=right,accepted=accepted,
                            vertex_slip=slip,f=f,age=age,parent_age=ages[0] if signed_law else 0.,
                            accepted_U_change=net[0],accepted_signed=net[1],accepted_absolute=net[2],
                            expected=step["change"],raw=weight@native_delta,
                            published=weight@(published[:,1]-incoming[:,1]),
                            local_expected=step["local"],local=weight@abs(native_delta),
                            signed=weight@(published[:,2]-incoming[:,2]),
                            absolute=weight@(published[:,3]-incoming[:,3]),
                            parent_error=max(abs(incoming[:,1]-extend(before["a"],0.)[j])),
                            raw_error=max(abs(raw[:,1]-extend(after["a"],0.)[j])),
                            transport=max(abs(published[:,1]-raw[:,1])),
                            stress_roundtrip=max(abs(published[:,0]-raw[:,0]))))
        previous = published[:,1:]
        previous_coordinates = table[:,:3]
    save(directory,"simulator",results)


if len(sys.argv)==3:
    export()
else:
    analyze(Path(sys.argv[3]))
