"""Boundary observations and consistent heat flux on the balanced patch."""
from pathlib import Path
import sys
import numpy as np
from reference import capacity, drift, dx, dy, plate, quadrature, read, reference
from run import balanced, mixed, run

year = 365.2425*86400
diagnostics = 'visualization, velocity statistics, boundary velocity residual statistics, velocity boundary statistics, mobility statistics, heat flux statistics'


def generate(exe, plugins, audit, root):
    for n in (1,2):
        for case in ('constant','slope','year','drift'):
            data = root/f'data-{case}-{n}'
            data.mkdir(parents=True)
            units = year if case=='year' else 1.
            with (data/'wall.txt').open('w') as file:
                print('# POINTS: 2 2',file=file)
                for y in (0.,125.):
                    for x in (-62.5,187.5):
                        print(x,y,*(units*plate),file=file)
            settings = balanced(audit, plugins)
            if case=='drift':
                settings += mixed
            if case=='year':
                settings += '\nset Use years instead of seconds = true\nset End time = 0\n'
            temperature = '300+y' if case=='slope' else '300'
            settings += f'''
subsection Initial temperature model
  subsection Function
    set Function expression = {temperature}
  end
end
subsection Postprocess
  set List of postprocessors = {diagnostics}
  subsection Boundary velocity residual statistics
    set Data file name = wall.txt
    set Data directory = {data}/
  end
end
'''
            if case=='slope':
                settings += '''
subsection Boundary temperature model
  set Fixed temperature boundary indicators = right
  set List of model names = function
  subsection Function
    set Function expression = 300+y
  end
end
'''
            run(exe,root,case,n,settings)
            if case=="drift":
                run(exe,root,"quiet",n,settings+"\nsubsection Postprocess\n set List of postprocessors =\nend\n")

if __name__ == '__main__' and len(sys.argv)>2:
    generate(*map(Path,sys.argv[1:]))


def stats(out):
    lines = (out/'statistics').read_text().splitlines()
    labels = [s.split(': ',1)[1] for s in lines if s.startswith('#')]
    numbers = [s.split() for s in lines if not s.startswith('#') and s.strip()]
    return [dict(zip(labels,row)) for row in numbers]


def check(out, case):
    # Preserve the release quadrature for each norm. Expectation from the
    # analytic velocity at physical samples, independent of any exported w.
    offset = drift if case=='drift' else np.zeros(2)
    scale = year if case=='year' else 1.
    measured = stats(out)

    def verify(name, expected, step=0, units=scale):
        value, = [float(v) for k,v in measured[step].items() if k.startswith(name)]
        np.testing.assert_allclose(value, units*expected,rtol=6.e-9,atol=units*2.e-19,err_msg=name)

    def volume_rms(rule):
        z,w = rule
        x = -62.5+dx*(np.arange(128)[:,None]+z).ravel()
        y = dy*(np.arange(4)[:,None]+z).ravel()
        square = np.sum((reference(x[:,None],y)+offset)**2,axis=2)
        return np.sqrt(np.tile(w,128)@square@np.tile(w,4)/512)

    # Velocity statistics uses four Lobatto points. Mobility uses Gauss.
    volume = volume_rms(quadrature(3))
    lobatto = ((1+np.array([-1,-1/np.sqrt(5),1/np.sqrt(5),1]))/2,np.array([1,5,5,1])/12)
    verify('RMS velocity (',volume_rms(lobatto))
    verify('Max. velocity (',max(np.linalg.norm(s*plate+offset) for s in (1,-1)))
    left,right,bottom,top = range(4)
    for side in (left,right,bottom,top):
        width,count = (dy,4) if side<2 else (dx,128)

        def samples(z):
            along = width*(np.arange(count)[:,None]+z)
            x,y = ((-62.5 if side==left else 187.5),along) if side<2 else (along-62.5,0 if side==bottom else 125)
            return reference(x,y)+offset

        z,w = quadrature(3)
        speed = np.linalg.norm(samples(z),axis=-1)
        rms = np.sqrt(np.mean((speed**2)@w))
        suffix = f' on boundary with indicator {side} '
        verify('Maximum velocity magnitude'+suffix, speed.max())
        verify('Minimum velocity magnitude'+suffix, speed.min())
        verify('RMS velocity'+suffix, rms)
        if side==top:
            residual = np.linalg.norm(plate-samples(z),axis=-1)
            verify('Maximum velocity residual magnitude',residual.max())
            verify('Minimum velocity residual magnitude',residual.min())
            verify('RMS velocity residual', np.sqrt(np.mean(residual**2@w)))
            verify('Mobility',rms/volume,units=1.)
        # 3-point Lobatto on each physical face, one contribution per face.
        u = samples(np.array([0,.5,1]))
        un = (1 if side%2 else -1)*u[:,:,side//2]
        temperature = 300.
        if case=='slope':
            temperature += (dy*(np.arange(count)[:,None]+[0,.5,1])) if side<2 else (125 if side==top else 0)
        flux = capacity*width*np.sum((temperature*un)@np.array([1,4,1]))/6
        if case=='slope' and side==right:
            # At initialization T=300+y and dT/dt=0. The Q2 right trace
            # functions sum to the right 1D endpoint basis (integral dx/6).
            # The thermal diffusion term cancels in the sum over y.
            flux -= capacity*plate[1]*125*dx/6
        verify('Outward heat flux through boundary with indicator '+str(side),flux,units=1.)
        if case=='constant':
            verify('Outward heat flux through boundary with indicator '+str(side),flux,1,1.)

    surface = read(out,0,True)
    select = surface['y']==125
    x = surface['x'][select]
    assert min(x)==-62.5 and max(x)==187.5
    actual = surface['boundary_velocity_residual'][select,:2]/scale
    np.testing.assert_allclose(actual,plate-(reference(x,125)+offset),rtol=0.,atol=1.e-16)
    if case!='drift':
        np.testing.assert_allclose(actual[x>=140],0.,atol=1.e-23,rtol=0.)
    print(out.parent.name, 'volume RMS',volume,'top RMS',rms,'mobility',rms/volume,
          'full top residual RMS', np.sqrt(np.mean(residual**2@w)))


if __name__ == '__main__' and len(sys.argv)==2:
    root = Path(sys.argv[1])
    for ranks in (1,2):
        for case in ('constant','slope','year','drift'):
            check(root/f'{case}-{ranks}/out',case)
        # The diagnostic suite and the unobserved run must promote the
        # same accepted state, including all owned composition blocks.
        drift_case = root/f'drift-{ranks}'
        quiet_case = root/f'quiet-{ranks}'
        for filename in ['age-patch.csv','bp3-compression.txt']+[f'fields{i}' for i in range(ranks)]:
            assert (drift_case/'out'/filename).read_bytes()==(quiet_case/'out'/filename).read_bytes()
        def decisions(case):
            return [s for s in (case/'log').read_text().splitlines()
                    if 'Coupled fault Newton ' in s and 'bulk ' in s or 'Repeating the current time step' in s]
        assert decisions(drift_case) and decisions(drift_case)==decisions(quiet_case)
