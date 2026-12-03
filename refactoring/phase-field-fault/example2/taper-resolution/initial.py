"""Check both discretizations against one analytic seed and the physical inputs."""
import json
import numpy as np
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy
from archive import SOURCES
from backfill import phase
from margins import ROOT, WORK, table

def leaves(node,prefix=''):
    if not isinstance(node,dict):
        yield prefix,node
    elif 'value' in node and not isinstance(node['value'],dict):
        yield prefix,node['value']
    else:
        for k,v in node.items(): yield from leaves(v,(prefix+'/'+k).lstrip('/'))

def check():
    coarse=SOURCES[0][0]
    fine=WORK/'fine/output'
    params=lambda d:dict(leaves(json.loads((d/'parameters.json').read_text())))
    a,b=params(WORK/'coarse/output'),params(fine)
    allowed={'Checkpointing/Additional checkpoint times','Resume computation','End time','Material model/Phase field fault/Target strip width',
             'Material model/Growing fault/Target strip width','Mesh refinement/Initial adaptive refinement','Mesh refinement/Growing fault/Maximum cell edge',
             'Time stepping/Fault RSF/Maximum slip fraction','Time stepping/Fault RSF/Proposal safety factor'}
    diff={k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}
    assert diff<=allowed,diff-allowed
    if (WORK/'fine-late/output/parameters.json').is_file():
        late=params(WORK/'fine-late/output')
        assert {k for k in a if a[k]!=late[k]}<=allowed-{'Resume computation','End time',
                'Time stepping/Fault RSF/Maximum slip fraction','Time stepping/Fault RSF/Proposal safety factor'}
    results=[]
    at=np.array([0.,.5,1.])
    basis=np.column_stack(((1-at)**2,2*at*(1-at),at*at))
    for d,h in ((coarse,.03125),(fine,.015625)):
        frame=table(d/'granite-strips-0000.csv')
        n=int(1.5/h)
        np.testing.assert_array_equal([float(r['xi']) for r in frame],(np.arange(n)+.5)*h)
        assert all(float(r['age_s'])==1. and float(r['slip'])==0 and float(r['V'])==0 for r in frame)
        snap=phase(d,0)
        error=0.
        area=0.
        for (x,y,hx,hy),vals in snap.items():
            yy,xx=np.meshgrid(y+hy*at,x+hx*at,indexing='ij')
            exact=.95*np.maximum(0,1-np.abs(yy-.375)/.125)**2*np.clip((1.125-xx)/.125,0,1)**2
            error=max(error,np.abs(basis@vals.reshape(3,3)@basis.T-exact).max())
            area+=np.sum(vals)*hx*hy/9
        assert error<1e-12,error
        assert abs(area-.95*(1.+.125/3)*(.25/3))<1e-12,area
        reader=vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(next((d/'solution').glob('solution-00000.*.vtu'))))
        reader.Update()
        grid=reader.GetOutput()
        pts=vtk_to_numpy(grid.GetPoints().GetData()).reshape(-1,3,3,3)
        lo,hi=pts[:,0,0,:2],pts[:,-1,-1,:2]
        select=(lo[:,0]>=1.)&(hi[:,0]<=1.15625)&(lo[:,1]>=.34375)&(hi[:,1]<=.40625)
        widths=hi[select]-lo[select]
        assert abs(np.prod(widths,axis=1).sum()-.15625*.0625)<1e-14
        np.testing.assert_array_equal(widths,h)
        errors={}
        for key,expected in [('stress_xx',0.),('stress_yy',0.),('stress_xy',52500004.2031734)]:
            v=vtk_to_numpy(grid.GetPointData().GetArray(key)).astype(float)
            errors[key]=float(np.max(np.abs(v-expected)))
            assert errors[key]<=2.,errors
        results.append(dict(strips=n,taper_strips=int(.125/h),local_cell_mm=1000*h,
                        checked_taper_neighborhood_cells=len(widths),cells=len(pts),phase_error=float(error),
                        phase_integral_m2=area,stress_max_VTU_error_Pa=errors))
    return results

def recovery_overlap():
    old=WORK/'fine-original/output'
    new=WORK/'fine/output'
    checks=[]
    if not old.is_dir(): return checks
    for n in (0,1,2):
        a=old/f'granite-strips-{n:04}.csv'
        b=new/a.name
        if not b.is_file(): break
        x,y=table(a),table(b)
        assert len(x)==len(y)==96
        delta={}
        for k in x[0]:
            v=np.array([float(r[k]) for r in x])
            w=np.array([float(r[k]) for r in y])
            if k in ('time_s','section','xi','formed'): np.testing.assert_array_equal(v,w)
            else: np.testing.assert_allclose(w,v,atol=1e-7 if k=='beta' else 1e-11,rtol=1e-7)
            delta[k]=float(np.max(abs(v-w)))
        ca,cb=phase(old,n),phase(new,n)
        delta['phase']=max(float(np.max(abs(ca.get(k,0.)-cb.get(k,0.)))) for k in ca.keys()|cb.keys())
        assert delta['phase']<=1e-9
        checks.append(dict(step=n,**delta))
    return checks

if __name__=='__main__':
    print(json.dumps(check(),indent=2))
