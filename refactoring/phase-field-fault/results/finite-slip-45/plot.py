"""Plot native stress errors on the moving material band from saved receivers."""
import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import CenteredNorm
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'benchmarks/growing_fault/nodal_friction'))
from check import shards
from finite_slip import CENTERS, SPACING, fields
from run import B, G, H, KNOT, START, T

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('case',type=Path)
p.add_argument('speed',type=float)
p.add_argument('figure',type=Path)
args = p.parse_args()
folder = args.case/'output'
keys = ['cell','q']
t,raw,end = [shards(folder,pattern,keys) for pattern in ('trial-*.csv','returned-1-*.csv','points-0001-r*.csv')]
fig,axes = plt.subplots(1,4,figsize=(12.3,3.65),sharex=True,sharey=True,layout='constrained')
for ax,title,table,values,shift,sign in zip(axes,['Arriving parent','Rigid stage','Recovered','Published'],
        [t,t,t,end],[t['parent_tau'],.5*(t['parent_tau']+t['returned_tau']),raw['returned_tau'],.5*(end['tauyy']-end['tauxx'])],
        H*args.speed*np.array([1,1,1,2]),[1,0,-1,-1]):
    x,y = table['x']-shift,table['y']
    err = values-(2500+sign*(2500/B-2500+G*H*fields(x,y)[1]))
    keep = (x>.61)&(x<1.22)&(y>.22)&(y<.79)
    points = ax.scatter(x[keep],y[keep],c=err[keep],s=6,cmap='RdBu_r',norm=CenteredNorm(halfrange=600),rasterized=True)
    for cx,cy in CENTERS:
        a,b = 1.5*SPACING
        ax.plot(cx+a*np.array([-1,1,1,-1,-1]),cy+b*np.array([-1,-1,1,1,-1]),color='.25',lw=.7)
    ax.plot(START[0]+T[0]*KNOT,START[1]+T[1]*KNOT,':',color='.25',lw=.8)
    ax.set(xlim=(.61,1.22),ylim=(.22,.79),aspect='equal',xlabel='Material X (m)',title=title)
axes[0].set_ylabel('Material Y (m)')
fig.colorbar(points,ax=axes,shrink=.8,extend='both',label='Stress error (Pa)')
fig.savefig(args.figure,dpi=170)
