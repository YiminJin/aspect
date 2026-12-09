"""First-step physical row, material-station and damage-obstacle checks."""
import argparse
from pathlib import Path
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[4]


def run(args,name,base,extra,libraries,ranks):
    case=args.destination/name
    case.mkdir(parents=True)
    deck=base+extra+f'\nset Output directory = {case}/output\nset Additional shared libraries = '+', '.join(map(str,libraries))+'\n'
    (case/'case.prm').write_text(deck)
    cmd=[args.exe,case/'case.prm']
    if ranks>1:
        cmd=[args.mpi,'-np',str(ranks),*cmd]
    with (case/'log').open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    return case/'output'


def read(out,pattern):
    return np.concatenate([np.genfromtxt(f,delimiter=',',names=True,ndmin=1,dtype=None,encoding='utf-8') for f in sorted(out.glob(pattern))])


def strip(args,ranks):
    # With constant phase, eta_bulk/G much larger than dt, and a uniform
    # engineering shear rate, the native law admits this affine strain update.
    h=.005
    c=80.0000000001*.1*1.1/.9**2
    r=.2
    a=c*(2500-1000*r)/1.e6-h*r
    base=(ROOT/'benchmarks/growing_fault/growing_seed.prm').read_text()
    extra=f"""
set End time = .01
set Maximum first time step = .01
set Maximum time step = .01
subsection Geometry model
 subsection Box
  set X repetitions = 16
  set Y repetitions = 8
 end
end
subsection Material model
 subsection Phase field fault
  set Target strip width = .25
  set Section quadrature order = 6
  set Fix cohesive phase = true
  set Seed tangent angle = 0
  set Forward seed tip = 2,.5
  set Viscosity = 1e28
  set Resistance law = linear dashpot
  set Dashpot impedance = 1000
  subsection Inflow cohesive strain
   set Function expression = 0;0;{a/2:.17g}
  end
 end
end
subsection Boundary velocity model
 subsection Function
  set Function expression = 6;0
 end
end
subsection Initial composition model
 subsection Function
  set Function expression = 1000*x*y;1000*x*y;3500;.1
 end
end
subsection Boundary composition model
 subsection Function
  set Function expression = 1000*(x-6*t)*y;1000*(x-6*t)*y;3500;.1
 end
end
subsection Solver parameters
 set Growing fault linear solver = distributed Krylov
end
subsection Postprocess
 set List of postprocessors = phase field fault history, loaded translating parcel, midpoint receivers
 subsection Loaded translating parcel
  set Initial engineering shear = {a:.17g}
 end
end
"""
    out=run(args,f'strip-{ranks}',base,extra,[args.growing,args.parcel,args.receivers],ranks)
    rows=read(out,'momentum-*.csv')
    exact=-1000*(rows['x']-6*h)*rows['area']*4/9
    error=max(abs(rows['load']-exact))
    np.testing.assert_allclose(rows['load'],exact,rtol=0,atol=1.e-9)
    np.testing.assert_allclose(rows['rate'],r,atol=1e-11,rtol=0)
    np.testing.assert_allclose(rows['returned_a'],a+2*h*r,atol=1e-11,rtol=0)
    np.testing.assert_allclose(rows['work'],.01*2*1000*r*r,atol=1e-10,rtol=0)
    native=read(out,'points-0001-r*.csv')
    diag_error=max(abs(native['tauxx']-1000*(native['x']-.06)*native['y']))
    np.testing.assert_allclose(native['tauxx'],1000*(native['x']-.06)*native['y'],rtol=0,atol=1e-7)
    # The top-hat in time between reservoir and recovered interior values
    # is a 1-D DG inflow problem, including the cells reached by RK stages.
    # Legendre modal mass is diagonal; left-face lifting is (1,-3,5)/dx.
    def outlet(interior,exterior):
        dx=2./16
        u=np.zeros((16,3))
        u[:,0]=interior
        def rhs(v):
            left=np.r_[exterior,v[:-1].sum(axis=1)]
            jump=left-v@np.array([1.,-1.,1.])
            d=jump[:,None]*np.array([1.,-3.,5.])
            d[:,0]-=2*v[:,1]
            d[:,1]-=6*v[:,2]
            return 6./dx*d
        n=int(np.ceil(6*h/dx/.1))
        for _ in range(n):
            stage=u+h/n*rhs(u)
            middle=.75*u+.25*(stage+h/n*rhs(stage))
            u=(u+2*(middle+h/n*rhs(middle)))/3
        cell=(native['x']/dx).astype(int)
        x=2*(native['x']/dx-cell)-1
        return u[cell,0]+x*u[cell,1]+.5*(3*x*x-1)*u[cell,2]
    expected_tau=outlet(1500.,3500.)
    expected_a=np.clip(outlet(a+2*h*r,a),a,a+2*h*r)
    np.testing.assert_allclose(native['tauxy'],expected_tau,rtol=0,atol=1e-6)
    np.testing.assert_allclose(2*native['Axy'],expected_a,rtol=0,atol=1e-10)
    np.testing.assert_allclose(read(out,'sections-0001.csv')['V'],r,atol=1e-11,rtol=0)
    i=np.argmin((rows['x']-.8125)**2+(rows['y']-.3125)**2)
    print('aligned strip',ranks,'row',rows['row'][i], 'measured/exact Pa m',rows['load'][i],exact[i],
          'old departure',exact[i]+1000*6*h*rows['area'][i]*4/9,'max row/endpoint errors',error,diag_error,
          'rate/work/a',rows['rate'][i],rows['work'][i],rows['returned_a'][i],flush=True)


def interior(args,ranks):
    base=(ROOT/'benchmarks/fixed_fault/fixed_fault.prm').read_text()
    extra="""
set End time = .01
subsection Time stepping
 subsection Function
  set Function expression = .01
 end
end
subsection Geometry model
 subsection Box
  set Box origin X coordinate = -2
  set Box origin Y coordinate = -1
  set X extent = 4
  set Y extent = 2
  set X repetitions = 8
  set Y repetitions = 4
 end
end
subsection Compositional fields
 set Types of fields = stress,stress,stress,phase field
 set Compositional field methods = explicit DG SSPRK3,explicit DG SSPRK3,explicit DG SSPRK3,explicit DG SSPRK3
end
subsection Initial composition model
 subsection Function
  set Function expression = 0;0;0;(.25+.01*x)*max(0,1-2*abs(y))
 end
end
subsection Boundary composition model
 subsection Function
  set Function expression = 0;0;0;(.25+.01*(x-6*t))*max(0,1-2*abs(y))
 end
end
subsection Material model
 subsection Phase field fault
  set Fault geometry = advected interior
  set Fit trace to phase = false
  set Fault vertices = -1,0;0,0;1,0
  set Profile half width = .75
 end
end
subsection Solver parameters
 subsection Stokes solver parameters
  set Linear solver tolerance = 1e-13
 end
end
subsection Postprocess
 set List of postprocessors = midpoint receivers
end
"""
    out=run(args,f'interior-{ranks}',base,extra,[args.receivers],ranks)
    start=read(out,'accepted-0-0.csv')
    for name,dt in [('midpoint',.005),('accepted-1',.01)]:
        for rank in range(ranks):
            a=read(out,f'{name}-{rank}.csv')
            np.testing.assert_equal(a['id'],[0,1,2])
            np.testing.assert_allclose(a['x'],start['x']+6*dt,atol=1e-13,rtol=0)
            np.testing.assert_allclose(a['y'],0.,atol=1e-14,rtol=0)
            np.testing.assert_allclose(a['phase'],(.25+.01*(.1-6*dt))*.75,rtol=0,atol=1e-12)
            np.testing.assert_allclose(a['integral'],start['integral'],rtol=1e-9,atol=1e-12)
        print('interior',ranks,name,'middle ID x/phase',a['x'][1],a['phase'][1],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['exe','receivers','growing','parcel','destination','mpi']:
        parser.add_argument(key,type=lambda p:Path(p).resolve())
    parser.add_argument('--only',choices=['strip','interior'])
    args=parser.parse_args()
    for case in [strip,interior]:
        if not args.only or args.only==case.__name__:
            for ranks in [1,2]:
                case(args,ranks)
