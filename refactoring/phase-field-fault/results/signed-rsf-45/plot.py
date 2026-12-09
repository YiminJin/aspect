"""Plot measured signed station response and clocked histories in material arclength."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('case',type=Path)
p.add_argument('figure',type=Path)
args=p.parse_args()
knots=np.array([0.,.2,.5,.8])
read=lambda name:np.genfromtxt(args.case/'output'/name,delimiter=',',names=True)
ages=read('ages-1.csv')
nodes=read('nodes-1.csv')
j=ages['element'].astype(int)
s=knots[j]+ages['xi']*np.diff(knots)[j]
fig,axes=plt.subplots(3,1,figsize=(6,6.5),sharex=True,layout='constrained')
axes[0].axhline(0,color='.7',lw=.8)
axes[0].plot(knots,nodes['V'],'o-',color='#246887')
axes[0].set_ylabel('Slip rate (m/s)')
axes[1].axhline(0,color='.7',lw=.8)
axes[1].plot(s,ages['traction']/1000,'.',color='#9f4f27',label='Station law')
axes[1].plot(knots,nodes['f']/1000,'o-',color='#246887',label='Q1 projection')
axes[1].set_ylabel('Resistance (kPa)')
axes[1].legend()
for key,label,style in [('parent','Parent',':'),('midpoint','Midpoint','--'),('endpoint','Accepted','-')]:
    axes[2].plot(s,ages[key],style,label=label)
axes[2].set_xlabel('Material arclength (m)')
axes[2].set_ylabel('State age (s)')
axes[2].legend()
fig.savefig(args.figure,dpi=165)
