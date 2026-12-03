"""Independent intact-row reconstruction from the two saved Q2 visualization frames."""
from pathlib import Path
import csv
import numpy as np
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy
from replay import HERE, STAGE, PROD, WORK, BASE

G = 26666666667.
m = .4429065744
q, w = np.polynomial.legendre.leggauss(6)
q, w = .5*(1+q), .5*w
Q = np.column_stack(((1-q)*(1-2*q),4*q*(1-q),q*(2*q-1)))
D = np.column_stack((4*q-3,4-8*q,4*q-1))
N = np.column_stack(((1-q)**2,2*q*(1-q),q*q))
def read(folder,step):
    with (folder/f'granite-strips-{step:04}.csv').open() as f:
        return list(csv.DictReader(f))
def recover(folder,step,vtk_folder=None):
    ends=read(folder,step); parent=read(folder,step-1)
    h=(float(ends[0]['time_s'])-float(parent[0]['time_s']))/2
    # Attach stable cell and local Bernstein identities through their physical first moments.
    ownership={}
    for path in (WORK/'shutdown/output').glob('tip-full-3318-r*.csv'):
        for r in csv.DictReader(path.open()):
            ownership[tuple(round(float(r[k]),8) for k in ('x_m','y_m'))]=(r['cell'],int(r['local']))
    reader=vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(next(((vtk_folder or folder)/'solution').glob('*.vtu'))))
    reader.Update()
    grid=reader.GetOutput()
    xy=vtk_to_numpy(grid.GetPoints().GetData()).reshape(-1,3,3,3)
    def field(name):
        return vtk_to_numpy(grid.GetPointData().GetArray(name)).astype(float).reshape(len(xy),3,3,-1)
    v=field('velocity')
    xx,yy,xy_stress=[field('stress_'+k)[:,:,:,0] for k in ('xx','yy','xy')]
    phase=field('phase_field')
    rows={}
    for ic,pts in enumerate(xy):
        x0,y0=pts[0,0,:2]
        width=pts[-1,-1,:2]-[x0,y0]
        if x0!=1.125: continue
        np.testing.assert_allclose(phase[ic],0,atol=1e-12)
        loads=np.zeros((3,3))
        first=int(round(x0/.03125)); count=int(round(width[0]/.03125))
        for offset in range(count):
            t=(offset+q)/count
            T=np.column_stack(((1-t)*(1-2*t),4*t*(1-t),t*(2*t-1)))
            Dt=np.column_stack((4*t-3,4-8*t,4*t-1))
            Nx=np.column_stack(((1-t)**2,2*t*(1-t),t*t))
            beta=float(ends[first+offset]['beta'])
            c,s=np.cos(2*beta),np.sin(2*beta)
            end=Q@(c*xy_stress[ic]+.5*s*(yy[ic]-xx[ic]))@T.T
            du_dx=Q@v[ic,:,:,0]@Dt.T/width[0]
            du_dy=D@v[ic,:,:,0]@T.T/width[1]
            dv_dx=Q@v[ic,:,:,1]@Dt.T/width[0]
            dv_dy=D@v[ic,:,:,1]@T.T/width[1]
            strain=.5*(c*(du_dy+dv_dx)+s*(dv_dy-du_dx))
            tau=(end-2*G*h*strain)/(1-h*G/3.17e16)
            drive=m*tau**2/(2*G)
            loads+=N.T@(drive*np.outer(w,w)*np.prod(width)/count)@Nx
        for j,a in enumerate(loads.ravel()):
            x=x0+(1+j%3)*width[0]/4
            y=y0+(1+j//3)*width[1]/4
            cell,local=ownership[round(float(x),8),round(float(y),8)]
            rows[cell,local]=(a,60000*np.prod(width)/9)
    assert len(rows)==198
    for i in (step-1,step):
        for path in folder.glob(f'granite-phase-{i:04}-r*.csv'):
            for r in csv.DictReader(path.open()):
                x,hx=float(r['x0']),float(r['hx'])
                if x>=1.125 or x+hx==1.125:
                    cols=range(9) if x>=1.125 else (1,2,4,5,7,8)
                    assert max(abs(float(r[f'c{k}'])) for k in cols)<1e-14
    return rows
if __name__=='__main__':
    control=STAGE/'stage1/output'
    test=recover(control,1601)
    actual=[]
    for p in control.glob('tip-rows-1601-r*.csv'):
        with p.open() as f: actual.extend(csv.DictReader(f))
    for cell in {r['cell'] for r in actual}:
        ordered=sorted((r for r in actual if r['cell']==cell),key=lambda r:int(r['row']))
        assert all(abs(float(r['gradient_faces_J_m'])) < 1e-12 for r in ordered)
        for j,r in enumerate(ordered):
            assert abs(test[cell,j][0]-float(r['drive_J_m'])) < 1e-6,(r,test[cell,j])
    pre=WORK/'pre/output'
    independent=recover(BASE/'output',12,pre)
    errors=[]
    for path in pre.glob('tip-full-12-r*.csv'):
        for r in csv.DictReader(path.open()):
            a,at1=independent[r['cell'],int(r['local'])]
            errors.append(abs((at1-a)-float(r['net'])))
    assert len(errors)==198 and max(errors)<3e-6, max(errors)
    print('maximum net defect at 12 (J/m)',max(errors))
    values=recover(PROD/'output',3120)
    with (HERE/'native-3120.csv').open('w') as f:
        out=csv.writer(f); out.writerow(['cell','local','drive_J_m','AT1_J_m','net_J_m'])
        for (cell,j),(a,cost) in values.items(): out.writerow([cell,j,a,cost,cost-a])
    print('maximum load defect at 1601 (J/m)',max(abs(test[r['cell'],int(r['row'])-min(int(t['row']) for t in actual if t['cell']==r['cell'])][0]-float(r['drive_J_m'])) for r in actual))
    print('3120 minimum net',min((c-a,k) for k,(a,c) in values.items()))
