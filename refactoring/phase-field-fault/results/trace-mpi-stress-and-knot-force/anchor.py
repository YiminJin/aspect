"""Compare owned samples in physical identity order, enforcing the archived gates."""
import csv
from pathlib import Path
import sys
import numpy as np

def points(case,clock):
    data=[]
    for p in sorted((case/'output').glob('points-'+clock+'-r*.csv')):
        data.append(np.genfromtxt(p,delimiter=',',names=True,dtype=None,encoding='utf8'))
    table=np.sort(np.concatenate(data),order=['cell','q'])
    assert len(np.unique(table[['cell','q']]))==len(table)
    return table

if __name__=='__main__':
    for nx,expected in ((64,(30,6)),(128,(63,19))):
        a,b=[points(Path(sys.argv[1])/f'moving-{nx}-r{n}','0001') for n in (1,2)]
        np.testing.assert_array_equal(a[['cell','q','x','y']],b[['cell','q','x','y']])
        for key,count in zip(('tauxy','tauzz'),expected):
            delta=b[key]-a[key]
            bad=np.flatnonzero(abs(delta)>1e-8+3e-11*abs(b[key]))
            assert len(bad)==count
            i=np.argmax(abs(delta))
            print(nx,key,len(bad),a['cell'][bad[0]],a['q'][bad[0]],a['cell'][i],a['q'][i],delta[i])
