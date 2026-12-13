"""Guard existing physical-velocity consumers against a second reference contribution."""
from pathlib import Path
import sys
import numpy as np
from reference import dx, dy, quadrature, read, reference, strain_xx
from run import balanced, run


def convection(exe, plugins, audit, root, ranks):
    settings = balanced(audit, plugins)+'''
set CFL number = 0.00512
set End time = 15000000
subsection Time stepping
 set List of model names = convection time step
end
subsection Postprocess
 subsection Visualization
  set Point-wise stress and strain = true
 end
end
'''
    out = run(exe, root, 'convection', ranks, settings)
    records = np.genfromtxt(out/'age-patch.csv',names=True,delimiter=',')
    times = records['end_s'].reshape(-1,3)
    interval = .00512*min(dx,dy)/(2*5.e-10)
    np.testing.assert_allclose(times,np.repeat([[0.],[interval],[1.5e7]],3,axis=1),rtol=0,atol=1.e-7)
    np.testing.assert_allclose(records['slip_m'],records['end_s']*1.e-9,rtol=0,atol=2.e-17)
    np.testing.assert_allclose(records['endpoint_age_s'],8.e6,rtol=0,atol=5.e-9)
    for step in range(3):
        field = read(out,step)
        x,y = field['x'],field['y']
        assert len(x)==512*9
        np.testing.assert_allclose(field['velocity'][:,:2],reference(x,y),rtol=0,atol=6.e-17)
        np.testing.assert_allclose(field['strain_rate'],2*abs(strain_xx(x,y))/np.sqrt(3),rtol=0,atol=3.e-18)
        np.testing.assert_allclose(field['phase_field'],.35,rtol=0,atol=3.e-8)
        for c in ('xx','yy','xy'):
            np.testing.assert_allclose(field['stress_'+c],0.,rtol=0,atol=1.e-9)
    print('Convection interval (s)',times[1,0], 'final slip (m)',records['slip_m'][-1])


def unchanged(before, after, ranks):
    for case in ['dg','inflow','lift','mixed','wall','supg']:
        a,b = [p/f'{case}-{ranks}'/'out' for p in (before,after)]
        for name in ['age-patch.csv','bp3-compression.txt']+[f'fields{i}' for i in range(ranks)]:
            assert (a/name).read_bytes()==(b/name).read_bytes(), (a,name)
    faces = np.vstack([np.loadtxt(f,ndmin=2) for f in (after/f'dg-{ranks}/out').glob('jump-*')])
    direction = (faces[:,2:4]-faces[:,:2])/[dx,dy]
    x,y = (.5*(faces[:,:2]+faces[:,2:4])).T
    z = quadrature(3)[0][0]-.5
    # The neighboring material input is reinitialized separately from the
    # current trace. The first sample is the lower Gauss point on this mesh.
    first = reference(x+abs(direction[:,1])*dx*z,y+abs(direction[:,0])*dy*z)
    np.testing.assert_allclose(faces[:,7:9],first,rtol=0,atol=5.e-19)


if __name__=='__main__':
    exe, plugins, audit, root, before, after = map(Path,sys.argv[1:])
    for ranks in (1,2):
        unchanged(before,after,ranks)
        convection(exe,plugins,audit,root,ranks)
