"""Normal translation of a vertical cohesive band. Compare its damage centroid and reconstructed pressure stations."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
from translation import ROOT


def run(args):
    folder=args.work.resolve()
    folder.mkdir(parents=True)
    deck=(ROOT/'benchmarks/growing_fault/growing_seed.prm').read_text()+f'''
set Output directory = {folder}/output
set Additional shared libraries = {args.checks.resolve()}, {args.probe.resolve()}
set Maximum first time step = .01
set Maximum time step = .01
set End time = .01
subsection Geometry model
 subsection Box
  set X repetitions = {args.cells}
  set Y repetitions = {args.cells//2}
 end
end
subsection Solver parameters
 set Growing fault linear solver = distributed Krylov
end
subsection Boundary velocity model
 subsection Function
  set Function expression = 6;0
 end
end
subsection Boundary composition model
 subsection Function
  set Function expression = 0;0;0;0
 end
end
subsection Initial composition model
 subsection Function
  set Function expression = 0;0;0;.2*max(0,1-((x-1)/.5)^2)
 end
end
subsection Material model
 subsection Phase field fault
  set Fix cohesive phase = {"false" if args.evolving else "true"}
  set Resistance law = linear dashpot
  set Dashpot impedance = 1000
  set Seed tangent angle = 90
  set Forward seed tip = 1,.9
 end
end
subsection Phase field
 set Crack geometry = CZM
end
subsection Postprocess
 set List of postprocessors = phase field fault history, loaded translating parcel
end
'''
    (folder/'case.prm').write_text(deck)
    if getattr(args,'input_only',False):
        return
    with (folder/'run.log').open('w') as log:
        subprocess.run([args.aspect.resolve(),'case.prm'],cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True)
    out=folder/'output'
    if args.evolving:
        # Frozen endpoint coefficients are the independent transport-only
        # control for the coupled step from the identical initialized seed.
        def coeffs(out,step):
            f=np.genfromtxt(out/f'fields-{step:04}-r0.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            f=np.sort(f[f['component']==7],order=['cell','local'])
            return f['value']
        old=coeffs(out,0)
        incoming=coeffs(args.evolving,1)
        endpoint=coeffs(out,1)
        np.testing.assert_array_equal(old,coeffs(args.evolving,0))
        print('minimum Eulerian coefficient change',min(endpoint-old),
              'parcel production range',min(endpoint-incoming),max(endpoint-incoming))
        assert min(endpoint-old)<-1e-3 and min(endpoint-incoming)>=-1e-12 and max(endpoint-incoming)>1e-3
        ledger=np.genfromtxt(out/'balance-0001.csv',delimiter=',',names=True)
        print('final mechanical and KKT residuals',ledger['mechanical_residual'],ledger['phase_KKT'])
        assert ledger['mechanical_residual']<1e-9 and ledger['phase_KKT']<1e-7
        return
    centers=[]
    for step in (0,1):
        a=np.genfromtxt(out/f'points-{step:04}-r0.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
        centers.append(np.average(a['x'],weights=a['phi']*a['weight']))
        assert max(abs(a['signed_shear']))<1e-12
    stations=np.genfromtxt(out/'friction-pressure-0001.csv',delimiter=',',names=True)
    b=np.genfromtxt(out/'balance-0001.csv',delimiter=',',names=True)
    print('damage centroids (m)',centers,'expected 1, 1.06')
    print('physical station x (m)',stations['x'],'expected 1.06')
    print('phase work, friction work (J/m)',b['phase_work'],b['Df'])
    assert abs(centers[1]-centers[0]-.06)<.002
    assert abs(b['phase_work'])<1e-12 and abs(b['Df'])<1e-12
    np.testing.assert_allclose(stations['x'],1.06,atol=1e-10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-only',action='store_true',help='Write the parameter file for a separate receiver check.')
    for name in ('aspect','checks','probe','work'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--cells',type=int,default=16)
    parser.add_argument('--evolving',type=Path,metavar='FROZEN_OUTPUT',help='Enable damage production and compare against the matching frozen run.')
    run(parser.parse_args())
