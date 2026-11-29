"""Locate extrema created by stress transport, retaining discontinuous cell-side traces."""
import argparse
import csv
from pathlib import Path

import numpy as np
from bp3_comparison import STRESS, cell_nodes, frames, profile, read


def turns(values):
    before, after = np.diff(values)[:-1], np.diff(values)[1:]
    return np.where(before*after < 0, np.sign(after-before), 0), np.minimum(abs(before),abs(after))


def quadratic_extrema(nodes):
    """Extremum relative to the endpoints of each univariate Q2 restriction."""
    left, middle, right = nodes.T
    a = 2*(left-2*middle+right)
    b = right-left-a
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = -b/(2*a)
    interior = (xi>0)&(xi<1)
    xi = np.where(interior, xi, 0.)
    value = left+xi*(b+xi*a)
    excursion = np.minimum(abs(value-left),abs(value-right))
    return np.where(interior,np.sign(a),0),excursion,value


def main(old, new, destination):
    old_frames, new_frames = frames(old), frames(new)
    entries = []
    for step, (off_vtu,on_vtu) in enumerate(zip(old_frames.values(),new_frames.values(),strict=True)):
        name=f'fault-profile-{step:07d}.txt'
        _,off=profile(old/name)
        time,on=profile(new/name)
        for key,tol in (('rate_m_s',2.e-16),('shear_Pa',2.e-4),('raw_compression_Pa',2.e-4),
                        ('friction_compression_Pa',2.e-4)):
            old_turn,_=turns(off[key])
            on_turn,prominence=turns(on[key])
            changed=(on_turn!=0)&(on_turn!=old_turn)
            entries.append((time,"whole fault",key,len(on)-2,int(changed.sum()),
                            float(np.max(prominence[changed],initial=0.)),int((changed&(prominence>tol)).sum())))
        k,vo,_=read(off_vtu)
        _,vn,_=read(on_vtu)
        cells,old_nodes=cell_nodes(k,vo)
        _,new_nodes=cell_nodes(k,vn)
        x,y,h=cells.T
        for station in (0.,15000.,18000.,on['s_m'][-1]):
            if station>on['s_m'][-1]:
                continue
            idx,=np.flatnonzero(np.isclose(on['s_m'],station,atol=1e-7,rtol=0))
            sx,sy=on['x_m'][idx],on['y_m'][idx]
            halfwidth=2*min(h)
            nearby=(x<=sx+halfwidth)&(x+h>=sx-halfwidth)&(y<=sy+halfwidth)&(y+h>=sy-halfwidth)
            for key in STRESS:
                def lines(nodes):
                    values=nodes[key][nearby,:,:,0]
                    return np.concatenate((values.reshape(-1,3), values.transpose(0,2,1).reshape(-1,3)))
                before,_,_=quadratic_extrema(lines(old_nodes))
                after,amplitude,value=quadratic_extrema(lines(new_nodes))
                changed=(after!=0)&(after!=before)
                tol=1.e-5+2.e-6*abs(value)
                entries.append((time,format(station,'.12g'),key,len(before),int(changed.sum()),
                                float(np.max(amplitude[changed],initial=0.)),int((changed&(amplitude>tol)).sum())))
    with destination.open('x') as file:
        out=csv.writer(file,lineterminator='\n')
        out.writerow(('time_s','station_m','quantity','tested','new_extrema','max_new_excursion','above_existing_budget'))
        out.writerows(entries)
    print(destination, 'new extrema:', sum(r[-3] for r in entries), 'above budget:', sum(r[-1] for r in entries))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('old','new','new_csv'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    main(a.old,a.new,a.new_csv)
