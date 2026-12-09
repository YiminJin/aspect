"""Load a straight cohesive fault in equilibrium, translate its marked rock, and audit the native receiver."""
import argparse
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
M = 4.*26.6666666667/(np.pi*.25)
TAIL = 1.e-6
DT = .01
SPEED = 6.


def damage(c):
    return 2*c/(M+2*c+np.sqrt(M*M+8*M*c))


def run(args):
    folder = args.work.resolve()
    folder.mkdir(parents=True)
    c = f'({TAIL}+(x-1.5)^2)'
    p = f'(2*{c}/(m+2*{c}+sqrt(m*m+8*m*{c})))'
    left = TAIL+1.5**2
    deck = (ROOT/'benchmarks/growing_fault/growing_seed.prm').read_text()+f'''
set Output directory = {folder}/output
set Additional shared libraries = {args.checks.resolve()}, {args.probe.resolve()}
set Maximum first time step = {DT}
set Maximum time step = {DT}
set End time = {DT}
set Nonlinear solver tolerance = 1e-11
subsection Solver parameters
 set Growing fault linear solver = {args.solver}
end
subsection Geometry model
 subsection Box
  set X repetitions = {args.cells}
  set Y repetitions = {max(2,args.cells//4)}
 end
end
subsection Material model
 subsection Phase field fault
  set Seed tangent angle = 0
  set Forward seed tip = 2,.5
  set Fix cohesive phase = true
  set Resistance law = linear dashpot
  set Dashpot impedance = 1000
  set Viscosity = 1e28
  subsection Inflow cohesive strain
   set Function expression = 0;0;{.005*left}
  end
 end
end
subsection Boundary velocity model
 subsection Function
  set Function expression = 6;0
 end
end
subsection Boundary composition model
 subsection Function
  set Function expression = 0;0;10000;{damage(left)}
 end
end
subsection Initial composition model
 subsection Function
  set Function constants = m={M:.17g}
  set Function expression = 0;0;10000*(1+{args.gradient}*x);{p}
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
    check(folder/'output',args.gradient)


def check(out,gradient=0.):
    def read(glob):
        return np.atleast_1d(np.concatenate([np.genfromtxt(f,delimiter=',',names=True,dtype=None,encoding='utf8',ndmin=1)
                                             for f in sorted(out.glob(glob))]))
    pre = read('parcel-*.csv')
    end = read('points-0001-r*.csv')
    section = read('sections-0001.csv')
    x = pre['x']
    xd = np.maximum(0,x-DT*SPEED)
    c = TAIL+(xd-1.5)**2
    qref = 10000.*(1+gradient*xd)
    aref = c*qref/1e6
    cr = M*pre['phi']*(1+pre['phi'])/(1-pre['phi'])**2
    traction = 1e6*pre['a']/cr
    energy = pre['weight']*5e5*pre['a']**2/cr
    start = read('points-0000-r*.csv')
    C0 = M*start['phi']*(1+start['phi'])/(1-start['phi'])**2
    initial = np.sum(start['weight']*5e5*(2*start['Axy'])**2/C0)
    # Boundary flux integrated over the exact 10 ms characteristic fan.
    d = DT*SPEED
    z,w = np.polynomial.legendre.leggauss(6)
    upstream = 2.-.5*d*(1.+z)
    flux = 50.*d*(TAIL+1.5**2)-25.*d*np.sum(w*(1.+gradient*upstream)**2*(TAIL+(upstream-1.5)**2))
    i = np.argmin(abs(x-1.5))
    print('point x',x[i], 'expected/actual phi, a, q',
          damage(c[i]),pre['phi'][i],aref[i],pre['a'][i],qref[i],traction[i])
    print('maximum profile errors: phi, strain, traction (Pa)',
          max(abs(pre['phi']-damage(c))),max(abs(pre['a']-aref)),max(abs(traction-qref)))
    print('stored energy gain, exact net inward flux (J/m)',sum(energy)-initial,flux)
    width = 2./len(section)
    y_slice = np.isclose(pre['y'], min(pre['y']), atol=1e-12, rtol=0)
    for lo in (1.5-width,1.5):
        ix = y_slice & (lo < x) & (x < lo+width)
        xr, indices = np.unique(x[ix],return_index=True)
        def trace(v):
            return np.polynomial.Polynomial.fit(xr,v[ix][indices],len(xr)-1)(1.5)
        print('x=1.5 m trace from cell starting at',lo,'phi, a, q (Pa), density (Pa)',
              trace(pre['phi']), trace(pre['a']), trace(traction), trace(energy/pre['weight']))
    print('max incoming accumulated shear marker error',max(abs(pre['incoming_marker']-xd)))
    print('max section speed (m/s)',max(abs(section['V'])) if 'V' in section.dtype.names else section.dtype.names)
    def spatial_order(table):
        return np.lexsort((table['y'],table['x']))
    order = spatial_order(pre)
    accepted = end[spatial_order(end)]
    np.testing.assert_allclose(accepted['x'],x[order],atol=1e-15)
    np.testing.assert_allclose(accepted['y'],pre['y'][order],atol=1e-15)
    np.testing.assert_allclose(accepted['phi'],pre['phi'][order],rtol=1e-12,atol=1e-14)
    fixed_point_change = accepted['phi'] - start['phi'][spatial_order(start)]
    print('Eulerian damage change range', np.min(fixed_point_change), np.max(fixed_point_change),
          'maximum parcel production', max(abs(accepted['phi'] - pre['phi'][order])))
    assert np.min(fixed_point_change)<-1e-4 and np.max(fixed_point_change)>1e-4
    assert max(abs(pre['phi']-damage(c))) < 3e-4
    assert max(abs(pre['a']-aref)) < 5e-4
    assert abs(sum(energy)-initial-flux) < .01
    if gradient==0:
        np.testing.assert_allclose(traction,qref,rtol=1e-8)
        np.testing.assert_allclose(section['V'],0.,atol=1e-9)
    else:
        np.testing.assert_allclose(traction,qref,rtol=1e-2)
    np.testing.assert_allclose(pre['incoming_marker'],xd,rtol=0.,atol=1e-10)
    slip_production = accepted['absolute_shear']-pre['incoming_marker'][order]
    print('maximum native slip production',max(abs(slip_production)))
    balance = read('balance-0001.csv')[0]
    print('phase work, friction work (J/m)',balance['phase_work'],balance['Df'])
    if gradient == 0:
        np.testing.assert_allclose(slip_production,0.,rtol=0.,atol=1e-12)
        np.testing.assert_allclose([balance['phase_work'],balance['Df']],0.,rtol=0.,atol=1e-12)
    interior = x>d
    edges = np.linspace(0.,2.,len(section)+1)
    expected_label = np.searchsorted(edges,xd[interior],side='right')-1
    np.testing.assert_array_equal(pre['strip'][interior],expected_label)



if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-only',action='store_true',help='Write the parameter file for a separate receiver check.')
    for name in ('aspect','checks','probe','work'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--gradient',type=float,default=0.)
    parser.add_argument('--solver',choices=['direct','distributed Krylov'],default='direct')
    parser.add_argument('--cells',type=int,default=32)
    run(parser.parse_args())
