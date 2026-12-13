"""Endpoint stress outputs. Compare each DG cell separately, including its face traces."""
from pathlib import Path
import sys
import numpy as np
from reference import read
from run import run
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'stress-recovery'))
import projection


def ordinary(exe, root, n):
    # The release simple shear has du_x/dy = 2/s. Choose viscosity 4 Pa s
    # and remove gravity so the pressure datum is zero everywhere.
    run(exe,root,'ordinary',n,'''set Dimension = 2
set Use years instead of seconds = false
set End time = 0
set Pressure normalization = volume
subsection Geometry model
 set Model name = box
 subsection Box
  set X periodic = true
 end
end
subsection Boundary velocity model
 set Prescribed velocity boundary indicators = bottom:function, top:function
 subsection Function
  set Function expression = 2*y-1;0
 end
end
subsection Gravity model
 set Model name = vertical
 subsection Vertical
  set Magnitude = 0
 end
end
subsection Material model
 set Model name = simple
 subsection Simple model
  set Viscosity = 4
  set Thermal expansion coefficient = 0
 end
end
subsection Initial temperature model
 set List of model names = function
end
subsection Mesh refinement
 set Initial adaptive refinement = 0
 set Initial global refinement = 3
end
subsection Postprocess
 set List of postprocessors = visualization
 subsection Visualization
  set Output format = vtu
  set List of output variables = stress, shear stress, stress second invariant
 end
end
''')


def generate(exe, plugins, audit, seed, root, baseline=False):
    for n in (1,2):
        ordinary(exe, root, n)
        for route in ('mature','cohesive'):
            if route=='mature':
                deck = f'''include {audit}/stress.prm
set Additional shared libraries = {plugins}/bulk/libbulk_stokes_patch.release.so
'''
                processors = 'visualization, velocity statistics'
            else:
                deck = f'''include {seed}
set Additional shared libraries = {plugins}/pilot/libnodal_pilot.release.so
subsection Nodal pilot
 set Write projection samples = true
end
'''
                processors = 'visualization, phase field fault history'
            deck += f'''
subsection Postprocess
 set List of postprocessors = {processors}
 subsection Visualization
  set Time between graphical output = 0
  set List of output variables = named additional outputs
 end
end
'''
            for option in ['stress','shear stress','stress second invariant']:
                settings = deck+f'''
subsection Postprocess
 subsection Visualization
  set List of output variables = {option}
 end
end
set End time = 0
'''
                out = run(exe,root,route+'-'+option.replace(' ','-'),n,settings,
                          None if baseline else 'tension-positive')
                if not baseline:
                    assert not list(out.glob('solution/*.vtu'))
            if route=='mature':
                for case,stress,pressure in [('shear','0;0;8',2), ('trace','3;4;8',2), ('pressure','3;4;8',12)]:
                    settings = deck+f'''
set End time = .025
set Maximum time step = .025
set Maximum first time step = .025
subsection Initial composition model
 subsection Function
  set Function expression = {stress};.2
 end
end
subsection Boundary traction model
 subsection Function
  set Function expression = 0;-{pressure}
 end
end
'''
                    run(exe,root,case,n,settings)
            else:
                if baseline:
                    run(exe,root,'signed',n,deck,'there are no additional outputs')
                    continue
                run(exe,root,'signed',n,deck)
                run(exe,root,'repeat',n,deck+'''
subsection Time stepping
 set List of model names = repeat nodal step
end
''')
                for case,stress,pressure in [('initial','0;0;8',2),('normal','3;4;8',2),('datum','3;4;8',12)]:
                    run(exe,root,case,n,deck+f'''
set End time = 0
subsection Adiabatic conditions model
 subsection Function
  set Function constants = p0={pressure}, dp_dz=0
 end
end
subsection Initial composition model
 subsection Function
  set Function expression = {stress};0
 end
end
''')

def check_baseline(root, n):
    """Locate the original viscous answer with a known stored shear."""
    for name in ('stress', 'shear_stress', 'stress_second_invariant'):
        fields = read(root/f"mature-{name.replace('_','-')}-{n}/out",0)
        np.testing.assert_allclose(fields['stress_xy'],8.,rtol=0,atol=1.e-6)
        np.testing.assert_allclose(fields['p'],2.,rtol=0,atol=1.e-6)
        np.testing.assert_allclose(fields['velocity'],0.,rtol=0,atol=1.e-10)
        invariant = name=='stress_second_invariant'
        observed = fields[name] if invariant else fields[name][:,1]
        # The old viscous path forms a plane-strain deviator from p I.
        np.testing.assert_allclose(observed,2/np.sqrt(3) if invariant else 0.,rtol=0,atol=1.e-6)
        print(name,n,'baseline and physical Pa',observed[0],8. if invariant else -8.)


def components(fields):
    names = ('xx','yy','xy','zz','magnitude')
    stress = np.column_stack([fields['fault_tau_'+name] for name in names])
    for i, name in enumerate(names[:3]):
        np.testing.assert_array_equal(stress[:,i],fields['stress_'+name])
    return stress


def plane_strain(in_plane):
    xx, yy, xy = in_plane.T
    zz = -xx-yy
    magnitude = np.sqrt((xx**2+yy**2+zz**2)/2+xy**2)
    return np.column_stack((xx,yy,xy,zz,magnitude))


def uniform(out, step, trace, pressure, mature):
    fields = read(out,step)
    # Implicit midpoint Maxwell relaxation in the absence of straining.
    # The initialization interval enters only the mature pressure solve.
    half_ratio = .5*(.025 if step else 1.e-5)*100/20
    relaxation = (1-half_ratio)/(1+half_ratio) if step else 1.
    parent = np.array([[3.,4.,8.] if trace else [0.,0.,8.]])
    expected = plane_strain(relaxation*parent)
    values = components(fields)
    assert len(values)==(16 if mature else 128)*9
    np.testing.assert_allclose(values,np.broadcast_to(expected,values.shape),rtol=0,atol=1.e-6)
    normal = parent[0,1]/(1+half_ratio) if mature else 0.
    np.testing.assert_allclose(fields['p'],pressure+normal,rtol=0,atol=1.e-6)
    np.testing.assert_allclose(fields['velocity'],0.,rtol=0,atol=1.e-10)
    print(out.parent.name, step, 'pressure and endpoint Pa',fields['p'][0],values[0])
    return values


def signed(out, ranks):
    # No rigid translation. Project native endpoint samples onto each cell's
    # nine DGQ2 support points with the independent exact reference mass.
    _, shape, weights = projection.rule(6)
    cells, source, accepted = {}, {}, {}
    for rank in range(ranks):
        for row in projection.read(out/f'projection-1-{rank}.csv'):
            key = row['cell'], int(row['q'])
            assert key not in source
            source[key] = [float(row[k]) for k in ('xx','yy','xy')]
        for row in projection.read(out/f'points-0001-r{rank}.csv'):
            key = row['cell'], int(row['q'])
            assert key not in accepted
            accepted[key] = [float(row['tau'+k]) for k in ('xx','yy','xy')]
            if key[1]==0:
                index = int(float(row['x'])*8), int(float(row['y'])*8)
                assert index not in cells
                cells[index] = key[0]
    assert len(cells)==128 and len(source)==len(accepted)==128*36
    fields = read(out)
    values = components(fields)
    # Keep each VTK cell patch separate. Identify it by the lower left
    # corner, then match local Lobatto indices by physical coordinates.
    xy = np.column_stack((fields['x'],fields['y'])).reshape(128,9,2)
    errors = np.zeros(3)
    for points, actual in zip(xy,values.reshape(128,9,5)):
        start = points.min(axis=0)
        cell = cells.pop(tuple(8*start))
        local = (points-start)*16
        index = (local @ [1,3]).astype(int)
        np.testing.assert_array_equal(np.sort(index),np.arange(9))
        native = np.array([source[cell,q] for q in range(36)])
        published = np.array([accepted[cell,q] for q in range(36)])
        coefficients, _ = projection.projection(shape, weights, native, native[0])
        resampled = shape @ coefficients
        np.testing.assert_allclose(published,resampled,rtol=0,atol=2*projection.COHESIVE,err_msg=cell)
        expected = plane_strain(coefficients)[index]
        np.testing.assert_allclose(actual,expected,rtol=1.2e-7,atol=2*projection.COHESIVE,err_msg=cell)
        errors = np.maximum(errors,[np.max(abs(native-resampled)),np.max(abs(published-resampled)),
                                    np.max(abs(actual-expected))])
    assert not cells and errors[0]>1.
    _, keys = np.unique(xy.reshape(-1,2),axis=0,return_inverse=True)
    jump = max(np.ptp(values[keys==i,2]) for i in np.unique(keys))
    assert jump>1.
    # With stationary transport the incoming shear is zero and the
    # midpoint shear is half the endpoint. This loading separates them.
    np.testing.assert_array_equal(read(out,0)['fault_tau_xy'],0.)
    assert np.max(abs(values[:,2]))>1000.
    print(out.parent.name,'raw to DG, DG resampling error, VTU error, xy jump (Pa)',*errors,jump)
    return values


def verify(root,n):
    def out(case):
        return root/f'{case}-{n}/out'

    for mature, cases in [(True,('shear','trace','pressure')), (False,('initial','normal','datum'))]:
        for step in range(2 if mature else 1):
            uniform(out(cases[0]),step,False,2.,mature)
            a = uniform(out(cases[1]),step,True,2.,mature)
            b = uniform(out(cases[2]),step,True,12.,mature)
            np.testing.assert_array_equal(a,b)

    np.testing.assert_array_equal(signed(out('signed'),n),signed(out('repeat'),n))
    for name in ['ages-1.csv','nodes-1.csv']+[f'{k}-0001-r{i}.csv' for i in range(n) for k in ('points','fields')]:
        assert (out('signed')/name).read_bytes()==(out('repeat')/name).read_bytes()
    assert (out('repeat').parent/'log').read_text().count('Repeating the current time step')==1

    ordinary_fields = read(out('ordinary'),0)
    for name in ('stress','shear_stress'):
        np.testing.assert_allclose(ordinary_fields[name][:,[1,3]],-8.,rtol=0,atol=2.e-5)
    np.testing.assert_allclose(ordinary_fields['stress_second_invariant'],8.,rtol=0,atol=2.e-5)


if __name__=='__main__':
    baseline = '--baseline' in sys.argv
    args = [Path(arg) for arg in sys.argv[1:] if arg!='--baseline']
    if len(args)==1:
        for ranks in (1,2):
            if baseline:
                check_baseline(args[0],ranks)
            else:
                verify(args[0],ranks)
    else:
        generate(*args,baseline=baseline)
