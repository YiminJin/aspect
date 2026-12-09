"""Compare mechanical section labels with exact translated material intervals and plot native histories."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from translation import damage, M, DT, SPEED, TAIL


def audit(out,figure):
    p=np.genfromtxt(out/'parcel-0.csv',delimiter=',',names=True)
    end=np.genfromtxt(out/'points-0001-r0.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    section=np.genfromtxt(out/'sections-0001.csv',delimiter=',',names=True)
    width=2/len(section)
    shift=DT*SPEED
    xd=np.maximum(0.,p['x']-shift)
    label=np.floor(xd/width).astype(int)
    wrong=(p['x']>shift)&(label!=p['strip'])
    cum=np.abs(end['absolute_shear']-np.maximum(0,end['x']-shift))
    if np.any(wrong):
        i = np.flatnonzero(wrong)[0]
        sample = end[(end['x']==p['x'][i])&(end['y']==p['y'][i])][0]
        print('first mismatched material label', sample['cell'], 'q', sample['q'], 'at', p['x'][i], p['y'][i],
              'upstream x', xd[i], 'expected',label[i],'actual',int(p['strip'][i]))
    print('wrong-labelled area (m^2)',sum(p['weight'][wrong]),'absolute inventory max error',max(cum))
    # The portion entering strip 1 from strip 0 must be assigned to the root
    # for material 0. Exact intersection vs reclassifying the old Gauss nodes.
    crossing=(p['strip']==1)&(label==0)
    print('transferred area on first internal face (m^2): exact',shift,'relabelled Gauss',sum(p['weight'][crossing]))
    x=np.linspace(0,2,1501)
    c=TAIL+(np.maximum(0,x-shift)-1.5)**2
    d=damage(c)
    measured_c=M*p['phi']*(1+p['phi'])/(1-p['phi'])**2
    fig,axes=plt.subplots(2,2,figsize=(9.4,6),layout='constrained')
    for ax,expected,measured,title in zip(axes.flat,(d,.01*c,np.full_like(x,10.),np.floor(np.maximum(0,x-shift)/width)),
                                         (p['phi'],p['a'],1e3*p['a']/measured_c,p['strip']),
                                         ('Damage (1)','Recoverable engineering strain (1)','Elastic traction (kPa)','Material strip index')):
        ax.plot(x,expected,color='black',lw=1.25,label='Upstream parcel')
        ax.scatter(p['x'],measured,s=4,alpha=.7,label='ASPECT native points')
        ax.set(xlabel='Receiver x (m)',ylabel=title)
    axes[0,0].legend(fontsize=8)
    fig.savefig(figure,dpi=160)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('figure',type=Path)
    a=p.parse_args()
    audit(a.output,a.figure)
