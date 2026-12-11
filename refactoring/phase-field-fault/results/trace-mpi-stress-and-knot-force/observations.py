"""Read physical identifiers from owned round-trip CSV and binary64 diagnostic records."""
import csv
from pathlib import Path
import numpy as np

NC=128*64
def owned(case,name,width,nodes):
    raw=np.concatenate([np.fromfile(p,dtype='=f8').reshape(-1,width) for p in sorted((case/'output').glob(name+'-*.bin'))])
    i=raw[:,0].astype(int)
    if nodes==1:
        assert np.array_equal(np.sort(i),np.arange(NC))
        return raw[np.argsort(i),1:]
    j=raw[:,1].astype(int)
    key=i*nodes+j
    assert np.array_equal(np.sort(key),np.arange(NC*nodes)),name
    return raw[np.argsort(key),2:].reshape(NC,nodes,width-2)

def points(case,clock):
    a=np.full((NC,36,10),np.nan)
    for path in (case/'output').glob('points-'+clock+'-r*.csv'):
        for r in csv.DictReader(path.open()):
            i,j=int(r['cell'].split('_')[0]),int(r['q'])
            assert np.isnan(a[i,j,0])
            a[i,j]=[float(r[k]) for k in ('x','y','phi','tauxx','tauyy','tauzz','tauxy','Axx','Ayy','Axy')]
    assert np.isfinite(a).all()
    return a

def fields(case,clock):
    a=np.full((NC,8,9),np.nan)
    for path in (case/'output').glob('fields-'+clock+'-r*.csv'):
        for r in csv.DictReader(path.open()):
            i,c,j=int(r['cell'].split('_')[0]),int(r['component']),int(r['local'])
            assert np.isnan(a[i,c,j])
            a[i,c,j]=float(r['value'])
    assert np.isfinite(a[:,[0,1,4,5,6,7]]).all()
    return a

def quadratic(z,bernstein=False):
    if bernstein:
        return np.stack(((1-z)**2,2*z*(1-z),z*z),axis=-1)
    return np.stack((2*(z-.5)*(z-1),4*z*(1-z),2*z*(z-.5)),axis=-1)

def weights(x,y,bernstein=False):
    return (quadratic(y,bernstein)[..., :,None]*quadratic(x,bernstein)[...,None,:]).reshape(x.shape+(9,))

def physical_stress(plane):
    xx,yy,xy=plane[...,0],plane[...,1],plane[...,2]
    return np.stack((xx,yy,-(xx+yy),xy),axis=-1)

def save(path,rows):
    with path.open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
