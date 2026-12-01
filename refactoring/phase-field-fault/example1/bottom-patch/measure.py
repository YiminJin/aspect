"""Compare physical Q8 measurements on the patched and unpatched crops at matched clocks."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[3]/"benchmarks/bp3_qd_thrust"))
from check_historical import SINE, contact_phase, profile, q1, weight

control, patched, uniform, dest = map(Path,sys.argv[1:])
dest.mkdir(exist_ok=True,parents=True)
def shards(folder,step):
    for path in sorted(folder.glob(f"band-{step}-r*.bin")):
        a=np.memmap(path,dtype=float,mode="r").reshape(-1,33)
        with (folder/f"cells-{path.stem[5:]}.csv").open() as f:
            cells={int(r["index"]):r["cell"] for r in csv.DictReader(f)}
        yield a[(a[:,1]==8)&(a[:,9]>0)],cells

def write(name,rows):
    with (dest/name).open("w") as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def contacts(folder,lower):
    parts=[]
    for a,_ in shards(folder,0):
        parts.append(a[a[:,4]<27.34375 if lower else a[:,4]>=62.5][:,[3,4,7,8,9]])
    p=np.concatenate(parts)
    return p[np.lexsort((p[:,0],p[:,1]))]

for lower,ref in ((True,uniform),(False,control)):
    a,b=contacts(patched,lower),contacts(ref,lower)
    np.testing.assert_array_equal(a[:,:3],b[:,:3])
    phase_err=np.max(abs(a[:,3]-b[:,3])); rel=np.max(abs(a[:,4]-b[:,4]))/np.max(b[:,4])
    print("Matched Q8 (lower or upper), points, wedge points, phase max, relative density error:",
          lower,len(a),sum(a[:,2]>0),phase_err,rel)
    i=-1 if lower else 0
    integrals=[profile(folder/"fault-profile-0000000.txt")[1]["normal_integral_m"][i]
               for folder in (patched,ref)]
    contact_error=abs(integrals[0]/integrals[1]-1)
    print("Matching contact integral relative error:",contact_error)
    assert phase_err<1e-12 and rel<.002 and contact_error<1e-4
    assert not lower or np.any(a[:,2]>0)

# Independent completed normal rays, split at projected fine-grid lines; Q10
# on each piece, and the same 3-point/8-panel station projection on each edge.
def rays(s):
    g,w=np.polynomial.legendre.leggauss(10); q,v=np.polynomial.legendre.leggauss(3)
    M=np.zeros((16,16)); b=np.zeros(16)
    for k,ds in enumerate(np.diff(s)):
        for t in range(8):
            for z,ww in zip(q,v):
                f=(t+(1+z)/2)/8; N=np.array([1-f,f])
                x=.5*(s[k]+f*ds); y=125-SINE*(s[k]+f*ds)
                cuts=[-45.,45.]
                for c,o,d in ((x,-62.5,SINE),(y,0.,.5)):
                    a,h=(c-o+np.array([-45,45])*d)/1.953125
                    cuts.extend((o+np.arange(np.floor(a)+1,np.ceil(h))*1.953125-c)/d)
                edges=np.unique(cuts)
                half=np.diff(edges)[:,None]/2
                u=edges[:-1,None]+half*(1+g)
                val=120.1429512*np.sum(half*w*weight(contact_phase(x+SINE*u,y+.5*u,125,-62.5)))
                M[k:k+2,k:k+2]+=ds*ww/16*np.outer(N,N)
                b[k:k+2]+=ds*ww/16*N*val
    return np.linalg.solve(M,b)

_,base=profile(patched/'fault-profile-0000000.txt')
I=rays(base["s_m"])
np.testing.assert_allclose(I,base["normal_integral_m"],rtol=0,atol=.003)
print("Completed integral bottom / maximum independent error (m):",base["normal_integral_m"][-1],max(abs(I-base["normal_integral_m"])))
raw=[]
stations=[]
fig,axes=plt.subplots(2,2,figsize=(9,6),sharey=True,layout="constrained")
for label,folder in (("level 4",control),("bottom patch",patched)):
    history=[]
    for step in range(33):
        clock,p=profile(folder/f"fault-profile-{step:07}.txt")
        assert clock==1600*step and len(p)==16
        np.testing.assert_array_equal(p["rate_m_s"],1e-9)
        np.testing.assert_allclose(p["slip_m"],clock*1e-9,rtol=3e-15,atol=0)
        history.append(p)
    for start,step in [(1,2),(2,32)]:
        p=history[step]
        d=(p["raw_compression_Pa"][-1]-history[start]["raw_compression_Pa"][-1])*31557600/(1600*(step-start)*1e6)
        stations.append(dict(case=label,time_s=step*1600,from_s=1600*start,drift_MPa_yr=d,
                             base_raw_minus_bg_Pa=p["raw_compression_Pa"][-1]-5e7,
                             base_filtered_minus_bg_Pa=p["friction_compression_Pa"][-1]-5e7))
        extremes={}
        cloud=[]
        for a,cells in shards(folder,step):
            assert np.isfinite(a).all()
            x,y,z=a[:,3],a[:,4],a[:,7]
            nn=-(.75*a[:,30]+.25*a[:,31]+SINE*a[:,32])
            np.testing.assert_allclose(a[:,15]+nn,a[:,16]-5e7,atol=5e-7,rtol=0)
            inside=(x>=-7.8125)&(x<=132.8125)&(y<=46.875)
            masks={"whole":np.ones(len(x),bool),"edge below":inside&(y>=42.96875),
                   "edge above":(y>=46.875)&(y<50.78125),"wedge":z>0,
                   "outside":~inside,"distant":y>=62.5}
            cloud.append(a[:,[4,16,17]])
            for zone,mask in masks.items():
                ix=np.flatnonzero(mask)
                if not len(ix): continue
                for field,col in (("raw",16),("filtered",17)):
                    for mode,sign in (("min",-1),("max",1)):
                        i=ix[np.argmax(sign*a[ix,col])]
                        val=a[i,col]-5e7
                        key=(zone,field,mode)
                        if key not in extremes or sign*val>sign*extremes[key]["departure_Pa"]:
                            extremes[key]=dict(case=label,time_s=1600*step,zone=zone,field=field,
                                extreme=mode,departure_Pa=val,x_m=x[i],y_m=y[i],cell=cells[int(a[i,0])],
                                q=int(a[i,2]),pressure_Pa=a[i,15],minus_tau_nn_Pa=nn[i],
                                raw_minus_bg_Pa=a[i,16]-5e7,filtered_minus_bg_Pa=a[i,17]-5e7)
        raw.extend(extremes.values())
        cloud=np.concatenate(cloud)
        for j,col in enumerate((1,2)):
            ax=axes[int(step==32),j]
            edges=np.arange(0,126,2.)
            bounds=[(min(v),max(v)) if len(v) else (np.nan,np.nan) for lo in edges for v in
                    [cloud[(cloud[:,0]>=lo)&(cloud[:,0]<lo+2),col]-5e7]]
            lines=ax.plot(bounds,edges+1,color="tab:blue" if label=="level 4" else "tab:orange",lw=1)
            lines[0].set_label(label)
            ax.axhline(46.875,color=".5",ls=":",lw=.7)
            ax.set_xlabel(("Raw" if j==0 else "Filtered")+" compression − 50 MPa (Pa)")
            ax.set_ylabel(f"Height (m), t = {step*1600:,} s")
axes[0,0].legend();fig.savefig(dest/"contact.png",dpi=170)
write("stations.csv",stations);write("excursions.csv",raw)


# Above the upper edge the active Q8 coordinates are common to both meshes.
# Compare signed changes there so newly unloading locations remain visible
# even when the absolute maximum is attained at another point.
def shared_rows(folder, step):
    points = np.concatenate([a[a[:,4] > 46.875][:,[3,4,16,17]] for a,_ in shards(folder, step)])
    return points[np.lexsort((points[:,0],points[:,1]))]

matched = []
for step in (2,32):
    old, new = (shared_rows(folder,step) for folder in (control,patched))
    np.testing.assert_array_equal(old[:,:2],new[:,:2])
    for zone,mask in (("edge above",old[:,1]<50.78125),("all above",old[:,1]>46.875)):
        for field,col in (("raw",2),("filtered",3)):
            delta = new[:,col]-old[:,col]
            for extreme,sign in (("min",-1),("max",1)):
                indices = np.flatnonzero(mask)
                i = indices[np.argmax(sign*delta[indices])]
                matched.append(dict(time_s=1600*step,zone=zone,samples=len(indices),
                                    field=field,extreme=extreme,x_m=old[i,0],y_m=old[i,1],
                                    control_minus_bg_Pa=old[i,col]-5e7,
                                    patch_minus_bg_Pa=new[i,col]-5e7,delta_Pa=delta[i]))
write("matched-edge.csv",matched)
