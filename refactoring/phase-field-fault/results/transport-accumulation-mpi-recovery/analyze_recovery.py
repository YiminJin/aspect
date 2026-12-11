"""Check stored hu against full-tensor ordinary, centered and independent delta-d recovery."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'trace-mpi-stress-and-knot-force'))
from observations import owned,points,save,NC

H=.005
G=1e6
B=1/(1+H*G/1e8)
COMP=('xx','yy','zz','xy')
TRACK=[(0,23,3),(0,12,2),(4,23,3),(4,12,2)]

def read_sorted(case,name,width,keys):
    paths=sorted((case/'output').glob(name+'-*.bin'))
    data=np.concatenate([np.fromfile(p).reshape(-1,width) for p in paths])
    order=np.lexsort(tuple(data[:,k] for k in reversed(keys)))
    table=data[order]
    assert np.all(np.any(np.diff(table[:,keys],axis=0)!=0,axis=1))
    return table

def compare_grid(one,two,label,rows):
    for k,component in enumerate(COMP):
        a,b=one[:,:,k],two[:,:,k]
        diff=b-a
        i=np.unravel_index(np.argmax(abs(diff)),diff.shape)
        outside=abs(diff)>1e-8+3e-11*abs(b)
        rows.append(dict(pair=label,component=component,max_abs_nPa=1e9*abs(diff[i]),cell=i[0],q=i[1],
                         signed_at_max_nPa=1e9*diff[i],violations=np.count_nonzero(outside)))

def analyze(work,archive,dest):
    layouts=[]
    summary=[]
    for n in (1,2):
        case=work/f'fine{n}'
        old=archive/f'fine{n}'
        for name in ('nodes-1.csv','ages-1.csv'):
            assert (case/'output'/name).read_bytes()==(old/'output'/name).read_bytes()
        for rank in range(n):
            for name in (f'trial-{rank}.csv',f'returned-1-{rank}.csv',f'fields-0000-r{rank}.csv'):
                digest=lambda d: hashlib.file_digest((d/'output'/name).open('rb'),'sha256').digest()
                assert digest(old)==digest(case),name
        row=owned(case,'recovery',34,36)
        orig=owned(old,'recovery',18,36)
        for cols,oldcols in [(slice(0,4),slice(4,8)),(slice(4,8),slice(8,12)),(slice(12,16),slice(12,16))]:
            np.testing.assert_array_equal(row[:,:,cols],orig[:,:,oldcols])
        oldpts,newpts=[points(p,'0001') for p in (old,case)]
        np.testing.assert_array_equal(oldpts[:,:,:3],newpts[:,:,:3])
        compare_grid(row[:,:,12:16],row[:,:,16:20],f'centered minus ordinary, {n} ranks, native',summary)
        compare_grid(oldpts[:,:,3:7],newpts[:,:,3:7],f'centered minus ordinary, {n} ranks, endpoint',summary)
        dofs=read_sorted(case,'displacement',7,[0,1,2]).reshape(NC,18,7)
        np.testing.assert_array_equal(dofs[:,:,0],np.broadcast_to(np.arange(NC)[:,None],(NC,18)))
        shape=read_sorted(case,'shapes',9,[0,1,4]).reshape(2,36,18,9)
        # A shared global velocity DoF has one component but can be a different
        # local basis function on adjacent cells. Recover the per-cell index from
        # the recorded local system order (filtering out other components does
        # not reorder the velocity shapes on this uniform mesh).
        for i,cell in enumerate((0,4)):
            physical=dofs[cell]
            order=np.argsort(physical[:,6])
            for q in range(36):
                sample=shape[i,q]
                np.testing.assert_array_equal(sample[:,2],physical[order,1])
                sample[:,3]=physical[order,2]
                shape[i,q]=sample[np.argsort(order)]
        layouts.append((row,oldpts[:,:,3:7],newpts[:,:,3:7],dofs,shape))
    a,b=layouts
    np.testing.assert_array_equal(a[0][:,:,:4],b[0][:,:,:4])
    np.testing.assert_array_equal(a[0][:,:,24:28],b[0][:,:,24:28])
    np.testing.assert_array_equal(a[3][:,:,:5],b[3][:,:,:5])
    np.testing.assert_array_equal(a[4],b[4])
    for label,u,v in [('ordinary native',a[0][:,:,12:16],b[0][:,:,12:16]),
                      ('centered native',a[0][:,:,16:20],b[0][:,:,16:20]),
                      ('ordinary endpoint',a[1],b[1]),('centered endpoint',a[2],b[2])]:
        compare_grid(u,v,label,summary)
    for label,counts in [('ordinary native',[28,62]),('ordinary endpoint',[19,63])]:
        assert [r['violations'] for r in summary if r['pair']==label and r['component'] in ('zz','xy')]==counts
    # Exact binary64 -> 64-significand-bit extended precision, align physical shapes before subtraction.
    assert np.finfo(np.longdouble).nmant>=63
    tracked=[]
    for c,q,k in TRACK:
        r1,r2=a[0][c,q],b[0][c,q]
        d1,d2=(v[3][c,:,5].astype(np.longdouble) for v in layouts)
        tensors=a[4][int(c==4),q,:,5:].astype(np.longdouble)
        elastic=4*np.longdouble(B)*G*np.sum((d2-d1)*tensors[:,k])
        old=(2*np.longdouble(B)-1)*(r2[k]-r1[k])
        values={}
        for tag,si,gamma in [('ordinary',12,30),('centered',16,31)]:
            slip=-4*np.longdouble(G)*r1[24+k]*(np.longdouble(r2[gamma])-np.longdouble(r1[gamma]))
            pred=elastic+old+slip
            obs=(np.longdouble(r2[si+k])-np.longdouble(r1[si+k]))*1e9
            values.update({tag+'_MPI_nPa':float(obs),tag+'_slip_nPa':float(1e9*slip),
                           tag+'_prediction_nPa':float(pred*1e9),tag+'_remainder_nPa':float(obs-pred*1e9)})
        tracked.append(dict(cell=c,q=q,component=COMP[k],elastic_nPa=float(elastic*1e9),parent_nPa=float(old*1e9),
                            **values,centered_minus_ordinary_r1_nPa=(r1[16+k]-r1[12+k])*1e9,
                            centered_minus_ordinary_r2_nPa=(r2[16+k]-r2[12+k])*1e9,
                            endpoint_ordinary_MPI_nPa=(b[1][c,q,k]-a[1][c,q,k])*1e9,
                            endpoint_centered_MPI_nPa=(b[2][c,q,k]-a[2][c,q,k])*1e9))
    np.testing.assert_allclose([r['ordinary_MPI_nPa'] for r in tracked[:2]],[59.358,28.340],rtol=0,atol=.00051)
    # Evaluate a manufactured displacement on the actual physical Q2 support points.
    # Use each cell's production accumulation order and its mapped deviatoric shape gradients.
    affine=np.array([[.00013,.000071],[-.000092,.00031]])
    trace=np.trace(affine)/3
    expected=np.array([affine[0,0]-trace,affine[1,1]-trace,-trace,.5*(affine[0,1]+affine[1,0])])
    controls=[]
    for n,layout in enumerate(layouts,1):
        maxima=np.zeros(4)
        input_errors=np.zeros(2)
        for idx,cell in enumerate((0,4)):
            data=layout[3][cell]
            comps=data[:,1].astype(int)
            rigid=np.choose(comps,[6*H,0])
            vals=np.sum(affine[comps]*data[:,3:5],axis=1)
            for q in range(36):
                shapes=layout[4][idx,q]
                def accumulate(coeff):
                    e=np.zeros(4)
                    for j in np.argsort(shapes[:,4]):
                        for k in range(4):
                            e[k]=math.fma(coeff[j],shapes[j,5+k],e[k])
                    return e
                # Verify the physical coefficient/shape correspondence against
                # the strains consumed by the original and centered point laws.
                d=data[:,5]
                input_errors=np.maximum(input_errors,[
                    np.max(abs(accumulate(d)-layout[0][cell,q,4:8])),
                    np.max(abs(accumulate(d-rigid)-layout[0][cell,q,8:12]))])
                shifted=accumulate((rigid+vals)-rigid)
                bare=accumulate(vals)
                maxima=np.maximum(maxima,[abs(accumulate(rigid-rigid)).max(),abs(bare-expected).max(),
                                           abs(shifted-expected).max(),abs(shifted-bare).max()])
        assert maxima[0]==0 and max(maxima)<1e-14
        print('mapped binary64 hu reproduction absolute strain errors',n,input_errors)
        assert input_errors[0]<5e-15 and input_errors[1]<1e-20
        controls.append(dict(ranks=n,rigid_centered=maxima[0],bare_affine_error=maxima[1],
                             centered_affine_error=maxima[2],offset_effect=maxima[3]))
    save(dest/'mpi-stress.csv',summary)
    save(dest/'tracked-recovery.csv',tracked)
    save(dest/'gradient-controls.csv',controls)
    print('Peak displacement differences m',abs(a[3][:,:,5]-b[3][:,:,5]).reshape(NC,2,9).max(axis=(0,2)))
    print('Largest centered tracked remainder nPa',max(abs(r['centered_remainder_nPa']) for r in tracked))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('work','archive','dest'):p.add_argument(name,type=Path)
    args=p.parse_args()
    analyze(args.work,args.archive,args.dest)
