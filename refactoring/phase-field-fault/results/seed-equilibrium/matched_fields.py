"""Check accepted trajectories, pair physical fields at equal clocks and measure both fronts."""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from prepare import mesh, records, LAWS, surface_quadrature
from check_fracture_rows import endpoint_energies_and_midpoint_row

TANGENT = np.array([np.sqrt(3)/2,.5])
TIP = np.array([1.,.5])@TANGENT+.5
DTS = ['.005','.0025','.00125']


def col(rows,name):
    return np.array([r[name] for r in rows],float)


def read(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def basis(z):
    return np.column_stack(((1-z)**2,2*z*(1-z),z*z))


def raster(cells,d,n):
    b=basis((np.arange(n)+.5)/n)
    grid=np.zeros((4*n,8*n))
    for cell in cells:
        i,j=np.rint(cell.lo*4).astype(int)*n
        grid[j:j+n,i:i+n]=b@d[cell.dofs].reshape(3,3)@b.T
    return grid


def front(grid):
    # Four-connectivity prevents two isolated diagonal pixels from joining.
    n=grid.shape[0]//4
    labels,_=label(grid>=.1)
    anchor=labels[2*n,4*n]
    assert anchor
    iy,ix=np.where(labels==anchor)
    return ((ix+.5)*TANGENT[0]+(iy+.5)*TANGENT[1]).max()/(4*n)-TIP


def maximum(d):
    # Bernstein convex-hull upper bound and corner lower bound. Subdivide
    # only candidate cells until the enclosure of the DG supremum is narrow.
    halves=np.array([[[1,0,0],[.5,.5,0],[.25,.5,.25]],
                     [[.25,.5,.25],[0,.5,.5],[0,0,1]]])
    polys=d.reshape(-1,3,3)
    lo=0.
    while len(polys):
        lo=max(lo,np.max(abs(polys[:,::2,::2])))
        active=polys[np.max(abs(polys),axis=(1,2))>lo+1e-7]
        polys=np.concatenate([a@active@b.T for a in halves for b in halves])
    return lo


def trajectory(root,name,metrics,rows_log):
    folder=root/name
    clock=re.findall(r'^\*\*\* Timestep (\d+):  t=(\S+) seconds, dt=(\S+) seconds',
                     (folder/'run.log').read_text(),re.M)
    ids=[int(k) for k,_,_ in clock]
    assert ids==list(range(ids[0],ids[-1]+1))
    resumed='resume-' in name
    ranks=2 if name.startswith(('k2','d2')) else 1
    law='AT1' if name.startswith('AT1') else 'CZM'
    dt=float(name.split('-')[-1]) if not name.endswith('parent') else .00125
    split=12 if 'late' in name else 4
    end=.025 if 'late' in name else .015
    start=split*.00125 if resumed else 0.
    expected=start+np.arange(round((end-start)/dt)+1)*dt
    np.testing.assert_allclose([float(t) for _,t,_ in clock],expected,atol=1e-15,rtol=0)
    out=folder/'output'
    assert len(list(out.glob('balance-*.csv')))==len(ids)-(0 in ids)
    kf=26.6666666667/(.25*LAWS[law][2])
    frames={}
    wext=phasework=df=0.
    previous=None
    solves=sum(int(n) for n in re.findall(r'Growing Newton work: directions=\d+ prescribed_solves=(\d+)',(folder/'run.log').read_text()))
    for k,t,h in clock:
        if int(k)==0:
            continue
        tag=f'{int(k):04}'
        rows=records([out/f'phase-rows-{tag}-r{rank}.csv' for rank in range(ranks)])
        assert len(rows)==288
        assert len({r['cell'] for r in rows})==32
        assert all(int(r['local'])==i%9 for i,r in enumerate(rows))
        parent,stage,d,r,m,status=(col(rows,v) for v in ('parent','stage','endpoint','residual_J_m','mass_m2','status'))
        if previous is None:
            cells=mesh(rows)
            volume,H,_,_=surface_quadrature(cells,.25,10.)
            initial=parent
            if 'prepared' in name:
                for rank in range(ranks):
                    points=read(out/f'points-0000-r{rank}.csv')
                    assert points
                    assert all(np.all(col(points,component)==0) for component in
                               ('tauxx','tauyy','tauzz','tauxy','Axx','Ayy','Azz','Axy','signed_shear'))
                np.testing.assert_allclose(initial,np.load(root/'seed.npy'),atol=2e-15,rtol=0)
            if not resumed:
                frames[0]=(parent,cells)
        else:
            np.testing.assert_array_equal(previous,parent)
        previous=d
        np.testing.assert_allclose(2*stage-parent,d,atol=3e-16,rtol=0)
        assert min(d-parent)>=-3e-15 and max(d)<=1+1e-15
        normalized=r/(kf*m)
        err=max(abs(stage-np.clip(stage-normalized,parent,(1+parent)/2)))
        ledger={key:float(val) for key,val in read(out/f'balance-{tag}.csv')[0].items()}
        assert abs(ledger['time']-float(t))<1e-15 and err<=1e-7 and ledger['mechanical_residual']<=1e-9
        e0,e1,surf=endpoint_energies_and_midpoint_row(parent,d,law,kf,volume,H)
        if len(frames)==(0 if resumed else 1):
            initial_energy=e0
        np.testing.assert_allclose([e1,e1-e0,(d-parent)@r],[ledger['fracture'],kf*((d-parent)@surf),ledger['phase_work']],rtol=2e-12,atol=2e-11)
        if resumed and int(k)==split:
            initial_energy=e1
            initial=d
        if not resumed or int(k)>split:
            wext+=ledger['Wext']
            phasework+=ledger['phase_work']
            df+=ledger['Df']
        sections=read(out/f'sections-{tag}.csv')
        assert len(sections)==9
        v=col(sections,'V')
        slip=col(sections,'xi')[abs(v)>=.001]
        if 'prepared' in name and ('hold' in name or name.startswith('k2')) and float(t)<=.005:
            assert max(abs(d-parent))<1e-14 and min(r/m)>0 and err==0 and ledger['mechanical_residual']<1e-16
            np.testing.assert_allclose(col(sections,'age'),10+float(t),atol=3e-14,rtol=0)
            assert not any(v) and not any(col(sections,'slip'))
        grid=raster(cells,d,64)
        fd=front(grid)
        assert abs(front(raster(cells,d,32))-fd)<.025
        ms=round(1000*float(t),8)
        metrics.append(dict(case=name,step=k,time_ms=ms,accepted_time_s=ledger['time'],dt_ms=float(h)*1000,max_change=max(d-initial),
            damage_tip_m=fd,slip_tip_m=slip.max()-TIP if len(slip) else '',peak_V_m_s=max(abs(v)),
            fracture_J_m=e1,delta_fracture_J_m=e1-initial_energy,external_work_J_m=wext,
            combined_phase_work_J_m=phasework,friction_work_J_m=df,transport_step_J_m=ledger['transport_energy'],
            cohesive_J_m=ledger['cohesive'],newton_solves_total=solves))
        frames[ms]=(d,cells)
        if ms<=5 and name.startswith(('CZM-','AT1-')):
            for i in cells[0].dofs:
                rows_log.append(dict(case=name,time_ms=ms,cell=rows[i]['cell'],local=i,parent=parent[i],stage=stage[i],
                    endpoint=d[i],surface_J_m=kf*surf[i],drive_J_m=kf*surf[i]-r[i],reaction_J_m=r[i],status=int(status[i])))
    return frames


def save(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def restart_identity(root,base,resume,steps):
    ranks = 2 if base.startswith('k2') else 1
    for k in steps:
        names = {f'{kind}-{k:04}-r{rank}.csv' for kind in ('fields','points','phase-rows')
                 for rank in range(ranks)}
        names.update(f'{kind}-{k:04}.csv' for kind in ('balance','sections','friction-pressure'))
        for case in (base, resume):
            actual = {p.name for p in (root/case/'output').glob(f'*-{k:04}*.csv')}
            assert actual == names, (case,k,actual.symmetric_difference(names))
        for name in names:
            assert (root/base/'output'/name).read_bytes()==(root/resume/'output'/name).read_bytes(),(base,name)


def main(root,dest):
    out={}
    metrics,rows,pairs=[],[],[]
    suites=['CZM','AT1','original-hold','prepared-hold','prepared-constant','resume','k2','k2-prepared','k2-resume']
    suites+=['k1','d2','late-resume','k2-late-resume']
    def resolutions(suite):
        return DTS[1:] if suite in ('k1','d2','k2','k2-prepared','k2-resume') else DTS
    names=[(s,dt) for s in suites for dt in resolutions(s)]
    for name in [s+'-'+dt for s,dt in names]+['parent','k2-parent','late-parent','k2-late-parent']:
        out[name]=trajectory(root,name,metrics,rows)
    for prefix in ('','k2-','late-','k2-late-'):
        split=12 if 'late' in prefix else 4
        parent=prefix+'parent'
        for dt in resolutions(prefix+'resume'):
            resume=prefix+'resume-'+dt
            steps=range(split,split+9) if dt=='.00125' else [split]
            restart_identity(root,parent,resume,steps)
    for suite in suites:
        series=resolutions(suite)
        for d0,d1 in zip(series,series[1:]):
            a,b=(out[suite+'-'+dt] for dt in (d0,d1))
            for ms in ((15,20,25) if 'late' in suite else (5,10,15)):
                delta=a[ms][0]-b[ms][0]
                cells=a[ms][1]
                volume,_,_,_=surface_quadrature(cells,.25,10.)
                rms=np.sqrt(sum(dw@(v@delta[i])**2 for i,v,dw in volume)/2)
                j=np.argmax(abs(delta))
                pairs.append(dict(suite=suite,coarse_ms=float(d0)*1000,fine_ms=float(d1)*1000,time_ms=ms,
                                  max_coefficient=max(abs(delta)),max_field=maximum(delta),area_RMS=rms,
                                  cell=cells[j//9].name,local=j%9))
    for pair in pairs:
        if 'resume' in pair['suite']:
            # maximum() returns the lower end of a 1e-7 enclosure.
            assert pair['max_field'] + 1e-7 <= .01, pair
            assert pair['area_RMS'] <= .005, pair
    for dt in DTS[1:]:
        for a,b in [('CZM','k2'),('CZM','d2'),('CZM','k1'),('prepared-hold','k2-prepared'),('resume','k2-resume'),('late-resume','k2-late-resume')]:
            for ms in ((15,20,25) if 'late' in a else (5,10,15)):
                assert max(abs(out[a+'-'+dt][ms][0]-out[b+'-'+dt][ms][0]))<1e-7
    for suite,target in [('CZM',.10706678),('AT1',.11683206)]:
        assert abs(next(r['max_coefficient'] for r in pairs if r['suite']==suite)-target)<1e-7
    for ms in (5,10,15):
        coarse,fine=[r for r in pairs if r['suite']=='CZM' and r['time_ms']==ms]
        assert fine['area_RMS']<coarse['area_RMS'] and fine['max_field']<coarse['max_field']
    for dt in DTS:
        for time_ms in out['CZM-'+dt]:
            if time_ms<=5:
                np.testing.assert_allclose(out['CZM-'+dt][time_ms][0],out['original-hold-'+dt][time_ms][0],atol=1e-10,rtol=0)
        for d,_ in out['prepared-hold-'+dt].values():
            np.testing.assert_array_equal(d,out['prepared-hold-'+dt][0][0])
    assert max(r['damage_tip_m'] for r in metrics if r['case'].startswith('CZM-'))<0.
    dest.mkdir(exist_ok=True,parents=True)
    for file,data in [('trajectories',metrics),('pairs',pairs),('first-rows',rows)]:
        save(dest/(file+'.csv'),data)
    fig,axes=plt.subplots(2,3,figsize=(10,4.7),layout='constrained',sharex=True,sharey=True)
    for ax,ms in zip(axes.T,(5,10,15)):
        for axis,x,y in zip(ax,DTS,DTS[1:]):
            a,cells=out['CZM-'+x][ms]
            b=out['CZM-'+y][ms][0]
            field=raster(cells,b,64)
            im=axis.imshow(raster(cells,b-a,64),origin='lower',extent=(0,2,0,1),cmap='RdBu_r',vmin=-.11,vmax=.11)
            axis.contour(field,levels=[.1],colors='k',linewidths=.8,origin='lower',extent=(0,2,0,1))
            axis.plot(1.4330127019,.75,'kx',ms=5)
            axis.set_title(f'{ms} ms, {float(y)*1000:g} minus {float(x)*1000:g} ms')
    for axis in axes[-1]: axis.set_xlabel('x (m)')
    for axis in axes[:,0]: axis.set_ylabel('y (m)')
    fig.colorbar(im,ax=axes,label='Endpoint phase difference')
    fig.savefig(dest/'matched-fields.png',dpi=160)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path)
    p.add_argument('destination',type=Path)
    a=p.parse_args()
    main(a.runs,a.destination)
