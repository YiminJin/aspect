"""Transport different initial and incoming stresses on the same half-in/half-out wall.

Two 1 m squares, accepted u=((24+3*(y-0.5))*(0.5-y),0) m/s and a 10 ms interval.
The signed Q2 fields take two SSPRK3 substeps (h=5 ms). An independent
strong-form implementation lifts only the incoming part of each face.
"""
import argparse
import os
import subprocess
from pathlib import Path

import numpy as np

from cartesian import advance, basis
from check import table

HERE = Path(__file__).resolve().parent
DT = .01
YEAR = 365.2425*86400


def require(condition, message):
    if not condition:
        raise ValueError(message)


def launch(args, route, mode):
    dest = args.directory / f'{route}-{mode}'
    dest.mkdir(parents=True)
    growing = route == 'growing'
    root = HERE.parents[1]
    base = (HERE.parent/'growing_seed.prm').read_text() + (HERE/'receiving.prm').read_text() if growing else (root/'fixed_fault/fixed_fault.prm').read_text()
    # At startup the walls match the mixed rock flow. Subsequently the normal
    # velocity is zero; the mature tangential lid still drives shear.
    material = '' if growing else '''
set Pressure normalization = volume
subsection Material model
 subsection Phase field fault
  set Friction normal stress = adiabatic pressure
  set Background compression =
 end
end
subsection Adiabatic conditions model
 set Model name = function
 subsection Function
  set Function expression = 293;5;3300
 end
end
subsection Time stepping
 set List of model names = function
 subsection Function
  set Function expression = .01
 end
end
'''
    inflow = ['18+2*y+30*T','-5-3*y-50*T','34+y+40*T']
    scale = 1. if growing else .01
    clock = YEAR if mode == 'years' else 1.
    incoming = [f'{scale}*({v.replace("T",f"({clock}*t)")})' for v in inflow]
    if mode == 'outgoing':
        # Only outgoing half-faces see the extra 10000 Pa. Ties at y=0.5
        # have exactly zero flux. Keep the scalar companion unchanged.
        outgoing = 'if(x<1,if(y>0.5,10000,0),if(y<0.5,10000,0))'
        incoming = [f'({v})+{outgoing}' for v in incoming]
    composition = ';'.join(incoming)+('; 0.2' if growing else '; 0.35')
    fixed = 'right' if mode == 'missing' else 'left, right'
    pp = 'phase field fault history' if growing else 'mature fault statistics'
    if mode == 'closed':
        # No velocity injection. The growing walls are at rest and the mature lid is tangential.
        fixed = ''
    else:
        pp += ', mixed wall samples'
    wall = '0' if growing else '0.1*x*(2-x)*y'
    if mode != 'closed':
        wall = f'if(t<=0,{clock}*(24+3*(y-0.5))*(0.5-y),{wall})'
    params = base + material + f'''
set Use years instead of seconds = {'true' if mode=='years' else 'false'}
set End time = {DT/clock}
set Maximum time step = {DT/clock}
set Maximum first time step = {DT/clock}
set Output directory = {dest}/output
set Additional shared libraries = {args.plugin}
subsection Geometry model
 subsection Box
  set X extent = 2
  set X repetitions = 2
 end
end
subsection Mesh refinement
 set Initial global refinement = 0
end
subsection Boundary velocity model
 set Prescribed velocity boundary indicators = left:function, right:function, top:function, bottom:function
 subsection Function
  set Function expression = {wall};0
 end
end
subsection Boundary traction model
 set Prescribed traction boundary indicators =
end
subsection Initial composition model
 subsection Function
  set Function expression = {15*scale}; {-8*scale}; {30*scale}; {.2 if growing else .35}
 end
end
subsection Boundary composition model
 set Fixed composition boundary indicators = {fixed}
 set List of model names = function
 subsection Function
  set Function expression = {composition}
 end
end
subsection Postprocess
 set List of postprocessors = {pp}
end
'''
    prm = dest/'input.prm'
    prm.write_text(params)
    with (dest/'log').open('w') as out:
        proc = subprocess.run([args.aspect, prm],cwd=dest,stdout=out,stderr=subprocess.STDOUT,
                              env=dict(os.environ, DEAL_II_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
    if mode == 'missing':
        log = ' '.join((dest/'log').read_text().split())
        if not proc.returncode or 'stress_xx' not in log or 'incoming boundary 0' not in log:
            raise ValueError(f'Missing inlet did not identify left boundary 0 and stress_xx; see {dest}/log')
        print(route, 'missing inlet rejected on left, stress_xx')
    elif proc.returncode:
        raise ValueError(f'{route}/{mode} exited {proc.returncode}; see {dest}/log')
    elif mode != 'closed':
        log = (dest/'log').read_text()
        require(log.count('DG physical stress transport: 2 SSPRK3 substeps') == 1,
                f'{route}/{mode} failed to exercise the 5 ms stress substeps')
    return dest/'output'


def check(output, growing, frozen_time=None, near_wall=None):
    old = table(output,'mixed-wall-0000-r*.csv',('cell','q'))
    rows = table(output,'mixed-wall-0001-r*.csv',('cell','q'))
    require(old.keys() == rows.keys(), 'The endpoint and initial sample identities differ')
    if growing:
        native = table(output,'points-0001-r*.csv',('cell','q'))
        require(rows.keys() == native.keys(), 'The observer and native history points differ')
    else:
        rates = [np.loadtxt(output/f'fault-labels-{step:05d}.txt')[:,-1] for step in (0,1)]
    scale = 1. if growing else .01
    nodal_y = np.tile([0,.5,1.],3)
    velocity = {(i,0): np.column_stack(((24+3*(nodal_y-.5))*(.5-nodal_y),np.zeros(9))) for i in range(2)}
    initial = {(i,0): np.tile([15*scale,-8*scale,30*scale],(9,1)) for i in range(2)}

    def exterior(t, pts):
        y = pts[:,1]
        t = t if frozen_time is None else frozen_time
        return np.column_stack((scale*(18+2*y+30*t),scale*(-5-3*y-50*t),scale*(34+y+40*t)))

    transported = advance(initial, velocity, exterior, 1., 0., DT)
    errors = []
    for i in range(2):
        keys = sorted(k for k,r in rows.items() if int(r['x']) == i)
        def columns(frame,names):
            return np.array([[frame[k][name] for name in names] for k in keys])
        x,y,w = columns(rows,['x','y','weight']).T
        require(len(keys) and abs(sum(w)-1.) < 1.e-12, f'Wrong quadrature area on slab {i}')
        np.testing.assert_allclose(columns(old,['u','v']), np.column_stack(((24+3*(y-.5))*(.5-y),0*y)), rtol=0,atol=2e-13)
        shape = basis(x-i,y)[0]
        parent = shape@transported[i,0]
        ux,uy,vx,vy = columns(rows,['ux','uy','vx','vy']).T
        div3 = (ux+vy)/3.
        dev = np.column_stack((ux-div3,vy-div3,.5*(vx+uy)))
        if growing:
            # With zero incoming cohesive strain, eliminate the midpoint
            # slip strain using its independently published endpoint A.
            B = 1/(1+DT/2*1e5/1e8)
            expected = (2*B-1)*parent[:,:3] + 2*DT*1e5*B*dev - 2e5*columns(native,['Axx','Ayy','Axy'])
            actual = columns(native,['tauxx','tauyy','tauxy'])
        else:
            # For this vertical line t=e_y, n=-e_x; uniform phase gives chi=1/2 m^-1.
            # Rotate after transport with accepted spin and then add the returned
            # Maxwell strain and signed slip. L2-project the products into Q2.
            chi = .5
            old_rate, new_rate = [np.interp(y,[0,1],r) for r in rates]
            angle2 = DT*(24+6*(y-.5)+chi*old_rate)
            xx,yy,xy = parent[:,:3].T
            mean, diff = .5*(xx+yy), .5*(xx-yy)
            diagonal = diff*np.cos(angle2)-xy*np.sin(angle2)
            rotated = np.column_stack((mean+diagonal,mean-diagonal,diff*np.sin(angle2)+xy*np.cos(angle2)))
            dev[:,2] += .5*chi*new_rate
            # For G=10 Pa and eta=10 Pa s, the discrete equation is
            # (tau_end-T)/DT = 2 G D_eff - (G/eta)(tau_end+T)/2.
            stress = ((1-DT/2)*rotated + 20*DT*dev)/(1+DT/2)
            weights = shape.T*w
            expected = shape@np.linalg.solve(weights@shape,weights@stress)
            actual = columns(rows,['xx','yy','xy'])
        if near_wall is not None and i == 0:
            for j in np.flatnonzero(abs(x-min(x)) < 1.e-12):
                near_wall.append((x[j],y[j],actual[j,2],expected[j,2]))
        errors.append(np.max(abs(expected-actual),axis=0))
    result = np.max(errors,axis=0)
    if not np.all(np.isfinite(result)):
        raise ValueError(f'Nonfinite physical comparison {result}')
    return result


def plot(directory, destination):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(8,3.7),sharey=True,layout='constrained')
    for ax,route in zip(axes,('mature','growing')):
        samples,wrong = [], []
        path = directory/f'{route}-mixed'/'output'
        check(path,route=='growing',near_wall=samples)
        check(path,route=='growing',DT,wrong)
        x,y,actual,expected = np.array(sorted(samples)).T
        order = np.argsort(y)
        ax.axhspan(0,.5,color='#f0efe9')
        ax.axhline(.5,color='0.7',linewidth=.7)
        ax.plot(expected[order],y[order],color='#217667',label='Stage-time prediction')
        ax.plot(np.array(sorted(wrong)).T[3][order],y[order],color='#b3652d',ls='--',label='Endpoint-clock control')
        ax.scatter(actual,y,facecolors='none',edgecolors='#203650',zorder=3,label='ASPECT')
        ax.set_title(f'{route.capitalize()}   x = {x[0]:.3f} m')
        ax.set_xlabel('Accepted shear stress (Pa)')
        ax.set_ylim(0,1)
    axes[0].set_ylabel('Height above bottom (m)')
    axes[1].legend(fontsize=8,loc='best')
    fig.savefig(destination,dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aspect','plugin','directory'):
        parser.add_argument(name,type=lambda s:Path(s).resolve())
    parser.add_argument('--figure',type=Path,help='write the left-wall shear profiles after verification')
    parser.add_argument('--plot-only',action='store_true',help='plot previously completed ordinary runs')
    args = parser.parse_args()
    if args.plot_only:
        if not args.figure:
            parser.error('--plot-only requires --figure')
        plot(args.directory,args.figure)
        return
    for route in ('growing','mature'):
        growing = route == 'growing'
        reference = launch(args,route,'mixed')
        errors = check(reference,growing)
        print(route,'max accepted xx/yy/xy errors (Pa):',errors)
        tol = 1.e-8 if growing else 2.e-10
        require(np.all(errors < tol), f'{route} mixed-wall errors {errors} exceed {tol}')
        wrong = check(reference,growing,DT)
        print(route,'errors with endpoint-only exterior clock:',wrong)
        require(np.min(wrong)>1.e-5, f'{route} failed to discriminate the stage clock: {wrong}')
        for mode in (('outgoing','years') if growing else ('outgoing',)):
            other = launch(args,route,mode)
            require(np.max(check(other,growing)) < tol, f'{route}/{mode} changed the physical stress')
            name = 'points' if growing else 'mixed-wall'
            a,b = (table(p,name+'-0001-r*.csv',('cell','q')) for p in (reference,other))
            require(a.keys() == b.keys(), f'{route}/{mode} changed accepted identities')
            max_change = max(abs(row[c]-b[k][c]) for k,row in a.items() for c in row)
            print(route,mode,'max change to accepted rows:',max_change)
            require(max_change<1.e-10, f'{route}/{mode} changed accepted fields by {max_change}')
        launch(args,route,'missing')
        closed = launch(args,route,'closed')
        endpoint = closed/('points-0001-r0.csv' if growing else 'fault-labels-00001.txt')
        require(endpoint.is_file(), f'{route}: missing closed-wall endpoint')
        print(route,'closed box accepted without exterior stress')
    if args.figure:
        plot(args.directory,args.figure)

if __name__ == '__main__':
    main()
