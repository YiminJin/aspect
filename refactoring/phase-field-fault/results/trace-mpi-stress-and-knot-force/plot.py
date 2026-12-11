"""Plot the measured receiver pattern on the two physical patches."""
import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from observations import owned,points

work,dest=map(Path,sys.argv[1:])
one,two=[work/f'fine{n}' for n in (1,2)]
u=owned(one,'recovery',18,36)
v=owned(two,'recovery',18,36)
x,y=u[:,:,0],u[:,:,1]
ind=(x<.082)&(y<.032)
fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
for ax,delta,title in zip(axes[:2],(v[:,:,-1]-u[:,:,-1],points(two,'0001')[:,:,6]-points(one,'0001')[:,:,6]),
                          ('Constitutive recovery','After outgoing transport')):
    s=ax.scatter(x[ind],y[ind],c=delta[ind]*1e9,cmap='RdBu_r',norm=Normalize(-60,60),s=14,linewidths=0)
    ax.set(title=title,xlabel='x (m)',aspect='equal')
    ax.plot(x[4,23],y[4,23],marker='o',mfc='none',mec='black',ms=7)
axes[0].set_ylabel('y (m)')
fig.colorbar(s,ax=axes[:2],location='bottom',label='Two ranks minus one, xy stress (nPa)',shrink=.8)
rows=list(csv.DictReader((dest/'fine1-knot-points.csv').open()))
delta=[float(r['P_slip'])-float(r['D_slip']) for r in rows]
limit=max(abs(np.array(delta)))
s=axes[2].scatter([float(r['x_m']) for r in rows],[float(r['y_m']) for r in rows],
                  c=delta,cmap='RdBu_r',norm=Normalize(-limit,limit),s=52)
axes[2].set(title='Knot cell at 5 ms',xlabel='x (m)',ylabel='y (m)',aspect='equal')
axes[2].tick_params(axis='x',labelrotation=25)
fig.colorbar(s,ax=axes[2],location='bottom',label='Slip force per point, P − D (Pa m)')
fig.savefig(dest/'trace.png',dpi=160)
