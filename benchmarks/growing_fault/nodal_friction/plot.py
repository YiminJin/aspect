"""Compare projected rates and the material phase supplied to the midpoint rows."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import CENTERS, KNOT, H, WIDTH
from check import records


def main(root,figure):
    nodes=records(root/'report/nodes.csv')
    fig,axes=plt.subplots(1,2,figsize=(9.5,4.2),layout='constrained')
    a=axes[0]
    static=nodes[nodes['case']=='static']
    a.plot(KNOT,static['exact_V'],'k-',label='Material-frame reference')
    for name,marker in [('static','o'),('moving-1','s'),('moving-fine','x')]:
        data=nodes[nodes['case']==name]
        a.plot(KNOT,data['measured_V'],marker,fillstyle='none',label={'static':'Stationary, 32 cells','moving-1':'Moving, 32 cells','moving-fine':'Moving, 64 cells'}[name])
    a.set(xlabel='Material arclength (m)',ylabel='Signed nodal rate (m/s)')
    a.legend(fontsize=8,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01))
    ax=axes[1]
    xx=np.linspace(.7,1.25,801)
    for shift,style,name in [(6*H,'-','Exact at midpoint'),(12*H,'--','Exact at endpoint')]:
        profile=.04*WIDTH*sum(np.maximum(0.,1-abs(xx-cx-shift)/WIDTH) for cx,_ in CENTERS)
        ax.plot(xx,profile,style,label=name)
    for name,col in [('moving-1','C2'),('moving-fine','C3')]:
        t=np.concatenate([records(f) for f in (root/name/'output').glob('trial-*.csv')])
        # Tensor Gauss native rule: every column has the same x weight in
        # every y cell, which cancels from this vertical integral (box height 1 m).
        x,inv=np.unique(np.round(t['x'],12),return_inverse=True)
        line=np.bincount(inv,weights=t['area']*t['phi'])/np.bincount(inv,weights=t['area'])
        i=(x>.7)&(x<1.25)
        ax.plot(x[i],line[i],'.',ms=3,color=col,label='Prepared, '+('32' if name=='moving-1' else '64')+' cells')
    ax.set(xlabel='Eulerian x (m)',ylabel='Depth-integrated damage (m)')
    ax.legend(fontsize=8,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01))
    fig.savefig(figure,dpi=170)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path);p.add_argument('figure',type=Path)
    args=p.parse_args()
    main(args.runs,args.figure)
