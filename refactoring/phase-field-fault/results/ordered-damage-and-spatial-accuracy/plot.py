"""Mesh refinement at fixed physical time for the two original moving tents."""
import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(source,dest):
    with source.open() as f:
        rows=[row for row in csv.DictReader(f) if not row['case'].startswith('smooth')]
    x=[int(r['cells']) for r in rows]
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    for ax,y,label in zip(axes,('rate_error_m_s','work_error_J_m','published_actual_max_Pa'),
                          ('Max nodal rate error (m/s)','Absolute work error (J/m)','Max stress error (Pa)')):
        def add(column,legend,style):
            ax.semilogy(x,[float(r[column]) for r in rows],style,label=legend,ms=5)
        if ax is axes[2]:
            add(y,'Coupled endpoint','o-')
            add('outgoing_only_actual_max_Pa','Isolated outgoing leg','s--')
            add('published_repr_max_Pa','Exact field projected','x:')
            ax.legend(fontsize=8)
        else:
            add(y,'','o-')
        ax.set(xlabel='Cells along x (2 m)',ylabel=label,xticks=x)
        ax.grid(alpha=.2)
    fig.savefig(dest,dpi=160)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    p.add_argument('figure',type=Path)
    args=p.parse_args()
    main(args.csv,args.figure)
