"""Test frozen and growing parcel bounds and 10 kPa histories at each leg's receivers."""
import argparse
import sys
from pathlib import Path
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cohesive-history-transport'))
from translation import M,TAIL,damage
from patches import read


def replay(a,src,name,ranks):
    """Use the archived control input, adding a read-only observer of the pre-transfer bound."""
    case=a.work/name
    out=case/'output'
    case.mkdir()
    deck=(src/'case.prm').read_text().replace(str(src/'output'),str(out))
    deck=deck.replace('libloaded_parcel.release.so','libloaded_parcel.release.so, '+str(a.receivers))
    deck=deck.replace('phase field fault history, loaded translating parcel','phase field fault history, loaded translating parcel, midpoint receivers')
    (case/'case.prm').write_text(deck)
    cmd=[a.exe,case/'case.prm']
    if ranks>1: cmd=[a.mpi,'-np',str(ranks),*cmd]
    with (case/'log').open('w') as f: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    return out


def accepted_phase(out):
    data=read(out,'fields-0001-r*.csv')
    return np.sort(data[data['component']==7],order=['cell','local'])


def main(a):
    a.work.mkdir(parents=True,exist_ok=True)
    violations=[]
    for n in (1,2):
        frozen=replay(a,a.frozen,f'flux-{n}',n)
        old=read(frozen,'points-0000-r*.csv')
        t=read(frozen,'parcel-*.csv')
        end=read(frozen,'points-0001-r*.csv')
        C=lambda phi:M*phi*(1+phi)/(1-phi)**2
        start=sum(old['weight']*5.e5*(2*old['Axy'])**2/C(old['phi']))
        for rows,delta,shear,marker in [(t,.03,t['a'],t['incoming_marker']),
                                        (end,.06,2*end['Axy'],end['absolute_shear'])]:
            foot=np.maximum(0.,rows['x']-delta)
            c=TAIL+(foot-1.5)**2
            strain=c*.01
            energy=sum(rows['weight']*5e5*shear**2/C(rows['phi']))
            flux=50*(delta*(TAIL+2.25)-delta*TAIL-(.5**3-(.5-delta)**3)/3)
            terr=max(abs(1.e6*shear/C(rows['phi'])-10000))
            print('flux',n,delta,'errors phi,a,Pa',max(abs(rows['phi']-damage(c))),max(abs(shear-strain)),terr,
                  'stored gain/ref J/m',energy-start,flux,'native marker max error',max(abs(marker-foot)),flush=True)
            assert max(abs(rows['phi']-damage(c)))<3e-4
            assert max(abs(shear-strain))<5e-4 and terr<1e-8
            assert abs(energy-start-flux)<.01
            # The interpolated entrance of the native marker is no longer a
            # single polynomial on mesh cells after the first leg. Inspect its
            # interior linear ramp separately from the newly entering parcels.
            assert max(abs(marker[rows['x']>.3]-foot[rows['x']>.3]))<1e-10
        b=read(frozen,'balance-0001.csv')[0]
        rates=read(frozen,'sections-0001.csv')['V']
        assert max(abs(rates))<1e-9 and max(abs(end['signed_shear']))<1e-12
        assert abs(b['phase_work'])<1e-12 and abs(b['Df'])<1e-12
        parent={}
        endpoint={}
        for name,base in [('frozen-band',a.band),('growing-band',a.evolving)]:
            out=replay(a,base,f'{name}-{n}',n)
            parent[name]=np.sort(read(out,'fields-0000-r*.csv'),order=['cell','component','local'])
            endpoint[name]=accepted_phase(out)
            bounds=np.array([np.loadtxt(f) for f in out.glob('obstacle-*.csv')])
            # The solve exports the full-duration recovery, 2*phi_mid - bound.
            print(name,n,'stage increase',.5*bounds[:,0].min(),.5*bounds[:,1].max(),
                  'recovered increase at midpoint coordinates',bounds[:,0].min(),bounds[:,1].max(),flush=True)
            assert bounds[:,0].min()>=-1e-12
            assert bounds[:,1].max()<1.e-12 if name=='frozen-band' else bounds[:,1].max()>.001

        np.testing.assert_array_equal(parent['growing-band'],parent['frozen-band'])
        fixed=endpoint['frozen-band']
        grown=endpoint['growing-band']
        for key in ('cell','local'):
            np.testing.assert_array_equal(fixed[key],grown[key])
        change=grown['value']-fixed['value']
        print('endpoint production range',n,change.min(),change.max(),flush=True)
        failed=np.flatnonzero(change < -1e-12)
        if len(failed):
            i=failed[0]
            j=np.argmin(change)
            violations.append(f"{n} ranks, cell {grown['cell'][i]}, local {grown['local'][i]}: "
                              f"growing {grown['value'][i]:.12g}, frozen {fixed['value'][i]:.12g}, "
                              f"worst {change[j]:.12g} in cell {grown['cell'][j]}, local {grown['local'][j]}")
    if violations:
        raise SystemExit('Endpoint damage ordering failed:\n'+'\n'.join(violations))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('exe','receivers','mpi','work','frozen','band','evolving'):
        p.add_argument(key,type=lambda v:Path(v).resolve())
    main(p.parse_args())
