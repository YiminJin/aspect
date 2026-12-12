"""Interior nodal pilot. Generate the loads using independent integration in Cartesian coordinates."""
import argparse
from pathlib import Path
import os
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
START=np.array([.613,.197])
T=np.ones(2)/np.sqrt(2.)
KNOT=np.array([0.,.2,.5,.8])
CENTERS=[(.8125,.375),(1.0625,.625)]
WIDTH=1/16
ETA=30000.
H=.005
G=1.e6
B=1/(1+H*G/1.e8)
M=np.zeros((4,4))
for k,l in enumerate(np.diff(KNOT)):
    M[k:k+2,k:k+2]+=l*np.array([[2,1],[1,2]])/6


def shape(s):
    return np.stack([np.interp(s,KNOT,e,left=0.,right=0.) for e in np.eye(4)],axis=-1)


def fields(x,y,amplitude,smooth=False):
    if smooth:
        bumps=[(np.maximum(0.,1-((x-i)/WIDTH)**2)*np.maximum(0.,1-((y-j)/WIDTH)**2))**4 for i,j in CENTERS]
        return .000004*(bumps[0]+bumps[1]),amplitude*(bumps[0]-.65*bumps[1])
    hats=[np.maximum(0.,1-abs(x-i)/WIDTH)*np.maximum(0.,1-abs(y-j)/WIDTH) for i,j in CENTERS]
    return .04*(hats[0]+hats[1]),amplitude*(hats[0]-.65*hats[1])


def reference(amplitude,order=6,smooth=False):
    # Integrate whole signed tents; divide each Cartesian row at every
    # support boundary and projected knot before Gaussian integration.
    z,w=np.polynomial.legendre.leggauss(order)
    result=np.zeros(4)
    for cx,cy in CENTERS:
        xs=[cx-WIDTH,cx,cx+WIDTH]
        for k in KNOT:
            for y in (cy-WIDTH,cy,cy+WIDTH):
                x=sum(START)+np.sqrt(2)*k-y
                if min(xs)<x<max(xs): xs.append(x)
        for xl,xr in zip(sorted(xs),sorted(xs)[1:]):
            for xx,ww in zip((xl+xr+(xr-xl)*z)/2,w*(xr-xl)/2):
                ys=[cy-WIDTH,cy,cy+WIDTH]
                for k in KNOT:
                    y=sum(START)+np.sqrt(2)*k-xx
                    if cy-WIDTH<y<cy+WIDTH: ys.append(y)
                for yl,yr in zip(sorted(ys),sorted(ys)[1:]):
                    yy=(yl+yr+(yr-yl)*z)/2
                    _,r=fields(xx,yy,amplitude,smooth)
                    result+=ww*(w*r*(yr-yl)/2)@shape((xx+yy-sum(START))/np.sqrt(2))
    return result,np.linalg.solve(M,result)


def run(a):
    case=a.directory.resolve()
    case.mkdir(parents=True)
    if a.mode=='operator':
        deck=(HERE/'operator.prm').read_text()
    else:
        amp=0. if a.mode=='rigid' else 4.
        smooth=a.mode=='smooth'
        finite_slip=a.mode in ('finite-slip','signed-rsf')
        rsf=a.mode=='signed-rsf'
        sense=a.sense if rsf else 1
        if smooth:
            amp=.0004
        v=0. if a.mode=='static' else a.speed
        h=a.duration/2.
        relaxation=1/(1+h*G/(1.e28 if smooth else 1.e8))
        outgoing=a.mode=="outgoing"
        shift=h*v if outgoing else 0.
        if finite_slip:
            from finite_slip import CENTERS as spline_centers, SPACING, moments
            b,rate=moments(12)
            b*=sense
            rate*=sense
            amp*=sense
            def axis_spline(coord,center,spacing):
                z=f'abs(({coord}-{center})/{spacing})'
                return f'if({z}<=0.5,1-4*{z}^2/3,(2/3)*max(0,1.5-{z})^2)'
            hats=[f'({axis_spline("x",cx,SPACING[0])}*{axis_spline("y",cy,SPACING[1])})'
                  for cx,cy in spline_centers]
        else:
            b,rate=reference(amp,16 if smooth else 6,smooth)
            np.testing.assert_allclose(reference(amp,12 if smooth else 4,smooth)[0],b,rtol=1e-13,atol=1e-17)
            hats=[f'(max(0,1-16*abs(x-{i+shift}))*max(0,1-16*abs(y-{j})))' for i,j in CENTERS]
        if smooth:
            hats=[f'((max(0,1-(16*(x-{i}))^2)*max(0,1-(16*(y-{j}))^2))^4)' for i,j in CENTERS]
        force=ETA*rate
        if rsf:
            from signed_reference import integrate
            force,_=integrate(rate)
        q=f'({2500*sense}/{relaxation:.17g}+{G*h*amp}*({hats[0]}-.65*{hats[1]}))'
        if outgoing: q=f'(5000-{q})'
        exterior=5000.-2500./relaxation if outgoing else 2500.*sense/relaxation
        initial_xy='0'
        boundary=f'{-exterior:.17g};{exterior:.17g};0;0'
        if smooth:
            # A translating, divergence-free affine stress with a resolved
            # slope along the fault. The compact C3 loading adds signed slip.
            q=f'({q}+1200*(x+y-1.5))'
            initial_xy='1200*(y-x)'
            inlet=f'(2500+1200*(x-{v}*t+y-1.5))'
            boundary=f'-{inlet};{inlet};1200*(y-x+{v}*t);0'
        base=(HERE/'base.prm').read_text()
        deck=base+f'''
set End time = {a.duration}
set Maximum time step = {a.duration}
set Maximum first time step = {a.duration}
set Nonlinear solver tolerance = 1.e-11
subsection Solver parameters
 set Growing fault linear solver = {a.solver}
end
subsection Nodal pilot
 set Translation velocity = {v}
 set Start from recovered midpoint = {str(outgoing).lower()}
 set Slip amplitude = {amp}
 set Initial conjugate = {','.join(format(f,'.17g') for f in force)}
end
subsection Geometry model
 subsection Box
  set Box origin X coordinate = {shift if a.align_source else 0.}
  set X repetitions = {a.cells}
  set Y repetitions = {a.cells//2}
 end
end
subsection Material model
 set Model name = loaded nodal cohesive fault
 subsection Phase field fault
  set Fix cohesive phase = true
  set Resistance law = {"signed curve rate and state" if rsf else "linear dashpot"}
  {"" if rsf else f"set Dashpot impedance = {ETA}"}
  set Cell quadrature order = {a.order}
 end
end
subsection Initial composition model
 subsection Function
  set Function expression = -{q};{q};{initial_xy};{.000004 if smooth else .04}*({hats[0]}+{hats[1]})
 end
end
subsection Boundary velocity model
 subsection Function
  set Function expression = {v};0
 end
end
subsection Boundary composition model
 subsection Function
  set Function expression = {boundary}
 end
end
'''
        if smooth:
            deck+='''
subsection Nodal pilot
 set Smooth profile = true
end
subsection Material model
 subsection Phase field fault
  set Viscosity = 1e28
 end
end
'''
        if finite_slip:
            deck+='\nsubsection Nodal pilot\n set Finite slip spline = true\nend\n'
        if rsf:
            deck+="""
set Surface pressure =
subsection Material model
 subsection Phase field fault
  set Friction normal stress = prescribed constant
  set Prescribed fault compression = 3000
  set Direct effect = .10
  set Evolution effect = .05
  set Reference friction coefficient = .30
  set Reference speed = .02
  set Slip distance = .002
  set Radiation damping = 3000
  set Initial curve vertex ages = .08,.12,.20,.10
 end
end
"""
        if a.retry:
            deck+='\nsubsection Time stepping\n set List of model names = repeat nodal step\nend\n'
        np.savetxt(case/'reference.csv',np.column_stack((b,rate,force)),delimiter=',',header='integral,V,f',comments='')
    if a.projection_samples:
        deck+='\nsubsection Nodal pilot\n set Write projection samples = true\nend\n'
    deck+=f'\nset Output directory = {case}/output\nset Additional shared libraries = {a.plugin.resolve()}\n'
    (case/'case.prm').write_text(deck)
    cmd=[a.exe.resolve(),'case.prm']
    if a.ranks>1: cmd=[a.mpi,'-np',str(a.ranks),*cmd]
    with (case/'log').open('w') as log:
        subprocess.run(cmd,cwd=case,stdout=log,stderr=subprocess.STDOUT,
                       env=dict(os.environ,OMP_NUM_THREADS='1',DEAL_II_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('exe','plugin','directory'): p.add_argument(name,type=Path)
    p.add_argument('--mode',choices=['operator','static','moving','rigid','outgoing','smooth','finite-slip','signed-rsf'],required=True)
    p.add_argument('--sense',type=int,choices=(-1,1),default=1)
    p.add_argument('--ranks',type=int,default=1)
    p.add_argument('--cells',type=int,default=32)
    p.add_argument('--align-source',action='store_true',help='Align the outgoing-only source tents with cell edges')
    p.add_argument('--duration',type=float,default=.01)
    p.add_argument('--solver',choices=['direct','distributed Krylov'],default='distributed Krylov')
    p.add_argument('--order',type=int,default=6)
    p.add_argument('--speed',type=float,default=6.)
    p.add_argument('--mpi',default='mpiexec')
    p.add_argument('--projection-samples',action='store_true')
    p.add_argument('--retry',action='store_true')
    run(p.parse_args())
