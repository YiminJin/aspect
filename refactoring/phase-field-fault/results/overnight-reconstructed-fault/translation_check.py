"""Independent departure-strip integrals for the manufactured translating equilibrium."""
from pathlib import Path
import sys
import numpy as np

from endpoint_check import save
from publication import dx, dy, ell, G, nodes, surface, weights, width, phase_test

root=Path(sys.argv[1])
velocity=1.e-5
half=.125
distance=velocity*half
initial=root/"sims/compatible/z"
d,_,a0,_,_=[np.fromstring(s,sep=" ") for s in (initial/"parent.txt").read_text().splitlines()]
t0=np.loadtxt(initial/"native").ravel()
r=(1+nodes)/2
d0=(d.reshape(-1,3)@np.array([(1-r)**2,2*r*(1-r),r**2])).ravel()
wy=np.tile(dy*weights,256)
initial_surface=surface(np.broadcast_to(d0.reshape(256,1,8),(2,256,8,8)))
mass=wy@d0
slope=-.001/width


def fields(x):
    multiplier=.999+slope*x
    phase=multiplier*d0
    H=24*phase*(1+phase)/(1-phase)**2
    shear=H*t0/G
    return np.array([phase,shear,multiplier*a0,2*multiplier*abs(a0),
                     t0**2/(2*G),.5*shear*t0])


def section(x):
    # The transverse gradient and interior jump/consistency energies
    # scale quadratically. The x derivative is independent of x.
    multiplier=.999+slope*x
    fracture=(12*mass*multiplier+(initial_surface-12*mass)*multiplier**2
              +12*ell**2*slope**2*(wy@(d0*d0)))
    return np.r_[fields(x)@wy,fracture]


def strip(start,order):
    x,w=np.polynomial.legendre.leggauss(order)
    return distance/(2*width)*(w@np.array([section(start+distance*(z-1)/2) for z in x]))


def metrics(data,side):
    x,y,w=data[:,:3].T
    ix,iy=np.floor(x/dx).astype(int),np.floor(y/dy).astype(int)
    order=np.lexsort((np.round(y/dy-iy,10),np.round(x/dx-ix,10),iy,ix))
    phase=data[:,6+side]
    a,t,signed,absolute,bulk=data[:,10+5*side:15+5*side].T
    H=24*phase*(1+phase)/(1-phase)**2
    spring=np.divide(G*a*a,2*H,out=np.zeros_like(a),where=H>0)
    base=np.array([phase,a,signed,absolute,bulk,spring])@(w/width)
    return np.r_[base,surface(phase[order].reshape(2,256,8,8))]


def check(folder,ranks):
    tables=[]
    for rank in range(ranks):
        table=np.loadtxt(folder/("legs.txt" if not rank else "legs-1.txt"))
        tables.append(table.reshape(4,-1,20))
    data=np.concatenate(tables,axis=1)
    assert data.shape==(4,32768,20)
    x,y,w=data[0,:,:3].T
    order=np.lexsort((y,np.round(x,12)))
    layers=(y/dy).astype(int)
    indices=8*layers+np.argmin(abs((y/dy-layers)[:,None]-r),axis=1)
    assert abs(w.sum()-width*.5)<1.e-15
    assert abs(data[:,:,3]-velocity).max()<1.e-15 and abs(data[:,:,4]).max()<1.e-14
    rows=[]
    for j,leg in enumerate(data):
        if j:
            previous=data[j-1]
            np.testing.assert_array_equal(leg[:,:3],previous[:,:3])
            if j%2:
                step=1+j//2
                header=np.loadtxt(folder/f"step-{step}-0.txt",max_rows=1)
                assert header[1]==2*half and max(abs(header[2:]))<1.e-14
                motion=leg[:,10]-previous[:,15]
                raw=phase_test(previous,.5*(previous[:,16]+leg[:,11]),0.)
                energy=metrics(leg,0)-metrics(previous,1)
                assert (w@abs(motion))/width<1.e-12 and abs(energy).max()<1.e-12
                rows.append(dict(ranks=ranks,step=step,leg="mechanics",shift=0.,
                                 local=w@abs(motion)/width,net=w@motion/width,raw_min=raw["minimum"],
                                 frozen=0.,velocity_error=max(abs(leg[:,3]-velocity)),
                                 wall_work=0.,energy_defect=energy[4:].sum()))
            else:
                np.testing.assert_array_equal(leg[:,10:15],previous[:,15:])
        # Incoming material x coordinate of each Eulerian quadrature site.
        phase=d0[indices]*(.999+slope*(x-distance*(j+1)))
        H=24*phase*(1+phase)/(1-phase)**2
        expected_a=t0[indices]*H/G
        signed=a0[indices]*(.999+slope*(x-distance*(j+1)))
        np.testing.assert_allclose(leg[:,7],phase,rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(leg[:,15],expected_a,atol=1.e-13,rtol=1.e-10)
        np.testing.assert_allclose(leg[:,17],signed,atol=1.e-14)
        np.testing.assert_allclose(leg[:,18],2*abs(signed),atol=1.e-14)
        change=metrics(leg,1)-metrics(leg,0)
        inlet=strip(-j*distance,16)
        outlet=strip(width-j*distance,16)
        coarse=strip(-j*distance,8)-strip(width-j*distance,8)
        expected=inlet-outlet
        row=dict(ranks=ranks,step=j//2+1,leg=("incoming","outgoing")[j%2],shift=distance,
                 net=change[1],local=w@abs(leg[:,15]-leg[:,10])/width,
                 stress_error=max(abs(leg[:,16]-t0[indices])),a_error=max(abs(leg[:,15]-expected_a)),
                 signed_error=max(abs(leg[:,17]-signed)),velocity_error=max(abs(leg[:,3]-velocity)),
                 quadrature=max(abs(coarse-expected)),wall_work=0.,energy_defect=sum(change[4:]-expected[4:]))
        for i,key in enumerate(("phase","shear","signed","absolute","bulk","spring","surface")):
            row[key]=change[i]
            row[key+"_in"]=inlet[i]
            row[key+"_out"]=outlet[i]
            row[key+"_error"]=change[i]-expected[i]
        rows.append(row)
        assert row["stress_error"]<1.e-9 and max(abs(change-expected))<1.e-12,row
    return rows,data[:,order]


if __name__=="__main__":
    one,a=check(root/"moving/krylov",1)
    two,b=check(root/"moving/pair",2)
    np.testing.assert_allclose(a,b,atol=1.e-10,rtol=1.e-9)
    cols=dict.fromkeys(key for item in one for key in item)
    save(root/"measure/motion.csv",[cols|row for row in one+two])
    print("Largest MPI difference",abs(a-b).max())
    for row in one:
        print(row["leg"],row["net"],row["local"],row["energy_defect"])
