"""Compare all six normalized CTest failures and the physical fields behind them."""
from pathlib import Path
import math
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'physical-fields'))
from reference import read

current, release, traces = map(Path, sys.argv[1:4])
box = 'prescribed_solution_velocity_function_box'
shell = 'ascii_data_boundary_velocity_residual_shell'
mobility = 'simple_shear_output_the_mobility'
viscoelastic = 'viscoelastic_stress_postprocessor'


def files(root):
    return {f.relative_to(root) for f in root.rglob('*') if f.is_file()}


def differences(folder):
    return {p.name: p.read_text().replace(str(folder.parent), 'TEST_BUILD')
            for p in folder.rglob('*.diff.failed')}


for case in (shell, box, 'heat_flux_map', mobility, viscoelastic, 'pressure_constraint'):
    a, b = (root/('output-'+case) for root in (current, release))
    assert files(a) == files(b), (case, files(a)^files(b))
    failures = differences(a)
    assert failures and failures == differences(b), case
    print(case, len(files(a)), 'files, normalized failures', list(failures))
    for name in sorted(files(a)):
        if name.suffix == '.notime' or 'heat_flux_map' in name.parts:
            assert (a/name).read_bytes() == (b/name).read_bytes(), name
        if name.suffix == '.gnuplot':
            x, y = (np.loadtxt(root/name) for root in (a, b))
            np.testing.assert_array_equal(x, y)
            if case == viscoelastic and (Path('tests')/case/name).exists():
                ref = np.loadtxt(Path('tests')/case/name)
                assert x.shape == ref.shape
                np.testing.assert_array_equal(x[:,:2],ref[:,:2])
                diff = abs(x-ref)
                print(' ', name, x.shape, 'stress scale, max abs by column (Pa)',
                      abs(ref[:,6:]).max(), diff[:,6:].max(axis=0))
            if case == shell and "surface" not in name.name:
                print(' ', name, 'velocity range (m/yr)', x[:,3:6].min(), x[:,3:6].max(),
                      'temperature range (K)', x[:,7].min(), x[:,7].max())
        if name.suffix == '.vtu' and case == box:
            step = int(name.stem.split('-')[1].split('.')[0])
            x, y = read(a,step), read(b,step)
            assert x.keys() == y.keys()
            for key in x:
                np.testing.assert_array_equal(x[key], y[key])
            print(' ', name, 'T range (K)', x['T'].min(), x['T'].max(),
                  'velocity range (m/s)', x['velocity'].min(), x['velocity'].max())
            if step:
                print('max change in written T (K)', abs(x['T']-read(a,0)['T']).max())
    stats = [line.split() for line in (a/'statistics').read_text().splitlines() if line and line[0]!='#']
    print(' clocks', [row[:3] for row in stats])
    if case == mobility:
        value = float(stats[0][30])
        print(' mobility, absolute error', value, abs(value-math.sqrt(3)))
        assert abs(value-math.sqrt(3)) < 5e-9
    if case == 'heat_flux_map':
        for path in sorted((a/case).glob('heat*')):
            values = np.loadtxt(path)[:,-1]
            print(' ', path.name, 'face density range', min(values), max(values), 'mean', values.mean())


def samples(case, key):
    return np.array([list(map(float, row.split()[1:]))
                     for row in (traces/case/'log').read_text().splitlines() if row.startswith(key+' ')])


# Heat statistics and the map both assemble the same CBF rows.
rows = samples(box, 'cbf')
for step in (0, 1):
    for wall in (2, 3):
        parts = rows[(rows[:,0]==step)&(rows[:,1]==wall),2:]
        assert parts.shape == (2*16*9, 3)
        first, second = np.split(parts, 2)
        np.testing.assert_array_equal(first, second)
        print('CBF', step, wall, 'diffusion, advection, time (W)', list(map(math.fsum,first.T)),
              'absolute sums (W)', abs(first).sum(axis=0))
        path = traces/box/'output/heat_flux_map'/('heat_flux_'+('bottom' if wall==2 else 'top')+f'.{step:05d}')
        print('absolute face powers (W)', 125000*abs(np.loadtxt(path)[:,-1]).sum())
south = samples(shell, 'south')
normal_speed = (south[:,1:4]*south[:,4:7]).sum(axis=1)
print('south', len(south), 'max speed, max normal speed (m/s)',
      np.linalg.norm(south[:,1:4],axis=1).max(), abs(normal_speed).max(),
      'south power (W)', math.fsum(normal_speed*south[:,7]), 'absolute sum', abs(normal_speed*south[:,7]).sum())
