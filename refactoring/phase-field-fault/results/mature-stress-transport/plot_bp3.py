"""Plot the measured traction and speed changes from enabling mature stress transport."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(crop, transition, destination):
    fig, axes=plt.subplots(3,2,figsize=(9.2,7.6),layout='constrained')
    for column, (directory, geometry) in enumerate(((crop, "Resolved contact crop"),
                                                   (transition, "18 km-high transition control"))):
        with (directory/'profiles.csv').open() as file:
            rows=list(csv.DictReader(file))
        last=rows[-1]['step']
        rows=[r for r in rows if r['step']==last]
        values=lambda name: np.array([float(r[name]) for r in rows])
        s=values('station_m')/(1000 if column else 1)
        axes[0,column].plot(s,values('off_raw_compression_Pa')-5.e7,color='#46688e',label='Transport off')
        axes[0,column].plot(s,values('on_raw_compression_Pa')-5.e7,linestyle='none',
                            marker='o',markevery=max(1,len(s)//20),markersize=3.5,
                            markeredgecolor='#c26727',markerfacecolor='none',label='Transport on')
        axes[0,column].legend(frameon=False)
        for key,label,color in (('raw_compression_Pa','Raw','#46688e'),
                                ('friction_compression_Pa','Filtered','#c26727')):
            delta=values('on_'+key)-values('off_'+key)
            axes[1,column].plot(s,1e6*delta,label=label,color=color)
        axes[0,column].set_title(f"{geometry}\n{float(rows[0]['time_s']):,.1f} s")
        axes[1,column].legend(frameon=False)
        axes[2,column].plot(s,(values('on_rate_m_s')-values('off_rate_m_s')),color='#46688e')
        for ax in axes[:,column]:
            ax.axhline(0,color='#666',linewidth=.6)
            if column:
                ax.axvspan(15,18,color='#ddd',alpha=.6)
            ax.spines[['right','top']].set_visible(False)
            ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,3))
        axes[2,column].set_xlabel('Distance down dip ('+('km' if column else 'm')+')')
    axes[0,0].set_ylabel('Raw compression − 50 MPa (Pa)')
    axes[1,0].set_ylabel('Change in compression (µPa)')
    axes[2,0].set_ylabel('Change in slip rate (m/s)')
    fig.savefig(destination,dpi=180)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('crop_tables','transition_tables','figure'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    plot(a.crop_tables,a.transition_tables,a.figure)
