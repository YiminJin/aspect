"""Replay the rigid-trial constitutive equations offline with individual incoming histories."""
import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'benchmarks/growing_fault/nodal_friction'))
from check import MC, records, shards, write
from check_finite_slip import frame, reference, rigid_trial
from finite_slip import CELL, bubble_gradient, moments
from run import B, ETA, G, H

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('case',type=Path)
p.add_argument('out',type=Path)
args = p.parse_args()
folder = args.case/'output'
t = shards(folder,'trial-*.csv',['cell','q'])
source = shards(folder,'points-0000-r*.csv',['cell','q'])
x,y,area = t['x'],t['y'],t['area']
_,v = moments(12)
phi0,_,p0,a0 = reference(source['x'],source['y'],0.,ETA*v)
print('Source max abs errors (phase, stress Pa, engineering strain):',
      max(abs(source['phi']-phi0)), max(abs(.5*(source['tauyy']-source['tauxx'])-p0)),max(abs(source['Ayy']-source['Axx']-a0)))
s,active,N = frame(x,y,.03)
phi,r,parent,a = reference(x,y,.03,ETA*v)
ref = [phi,parent,a]
received = [t['phi'],t['parent_tau'],t['parent_a']]
stage = .5*(t['returned_tau']+t['parent_tau'])
i = np.argmax(abs(stage-2500))
first = np.flatnonzero(abs(stage-2500)>600)
first = first[np.lexsort((y[first],x[first]))[0]]
for j in [first,i]:
    print(t['cell'][j], t['q'][j], 'coordinate', x[j],y[j], 'arclength', s[j], 'rigid stage Pa', stage[j],
          'arriving phi,p,a', [float(f[j]) for f in received], 'exact', [float(f[j]) for f in ref], 'shear actual and exact', t['rate'][j],r[j])
knot = records(folder/'knot-momentum.csv')[0]
x0,y0 = knot['x0'],knot['y0']
ix = (x>x0)&(x<x0+CELL)&(y>y0)&(y<y0+CELL)
grad = area[ix]*bubble_gradient(x[ix],y[ix],x0,y0)
rows = []
for name,flags in [('all exact',(0,0,0)),('transported stress only',(0,1,0)),
                   ('transported phase only',(1,0,0)),('transported strain only',(0,0,1)),
                   ('transported phase and strain',(1,0,1)),('all transported',(1,1,1))]:
    ph,pa,strain = [received[k] if flag else ref[k] for k,flag in enumerate(flags)]
    rate = rigid_trial(ph,pa,strain,area,N)
    tau = B*pa-G*B*H*rate
    rows.append(dict(incoming=name,peak_cell=t['cell'][i],q=t['q'][i],arclength_m=s[i],x_m=x[i],y_m=y[i],
                     phi=ph[i],parent_Pa=pa[i],parent_strain=strain[i],local_rate_per_s=rate[i],
                     stage_at_receiver_Pa=tau[i],worst_stage_error_Pa=max(abs(tau-2500)),
                     knot_slip_Pa_m=G*B*H*(grad@rate[ix]),knot_maxwell_Pa_m=-B*(grad@pa[ix]),knot_total_Pa_m=-grad@tau[ix]))
np.testing.assert_allclose(rows[-1]['stage_at_receiver_Pa'],stage[i],rtol=1e-12,atol=1e-8)
write(args.out,rows)

# At this receiver phi>0 in both fields. Factor the arriving strain as F*(a/F)
# to separate the measured change in damage from changes in its mobile strain.
def fraction(phase):
    c = MC*phase*(1+phase)/(1-phase)**2
    return c/(1+c)

F0, Fm = fraction(phi[i]), fraction(t['phi'][i])
m0, mm = a[i]/F0, t['parent_a'][i]/Fm
print('Peak receiver exact and arriving mobile fraction:',F0,Fm,'and a/F:',m0,mm)
print('Parent strain difference from F alone, residual from a/F:',(Fm-F0)*m0,Fm*(mm-m0))
