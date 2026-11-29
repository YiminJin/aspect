"""Plot the accepted physical observations and same-iterate arriving/stationary predictions."""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from check import check

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('output',type=Path)
p.add_argument('figure',type=Path)
args=p.parse_args()
observed,arriving,stale=check(args.output,False,False)
fig,axes=plt.subplots(1,3,figsize=(8.4,3.6),layout='constrained')
for j,(label,scale) in enumerate([('Signed strip rate (mm/s)',1e3),('Momentum action (Pa m²)',1),('Material angle (rad)',1)]):
    ax=axes[j]
    values=[data[j]*scale for data in (observed,arriving,stale)]
    for i,(v,color) in enumerate(zip(values,['#144866','#24917f','#994d32'])):
        ax.scatter(i,v,c=color,s=54,zorder=3)
    ax.axhline(values[0],color='#144866',lw=.8,ls='--',zorder=1)
    ax.set_xticks([0,1,2],['ASPECT','Arriving','Local'],rotation=24)
    ax.set_xlim(-.55,2.55)
    ax.margins(y=.25)
    ax.set_ylabel(label)
    ax.grid(axis='y',alpha=.25)
    ax.ticklabel_format(style='plain',axis='y',useOffset=False)
fig.suptitle('Growing fault · receiving slab at 10 ms')
fig.savefig(args.figure,dpi=180)
