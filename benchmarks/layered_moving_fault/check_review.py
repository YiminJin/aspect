"""Run the 4C review reproducers using ordinary ASPECT inputs in fresh directories."""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from check import Frame, basis, gauss, read, require, same, section_rates

here = Path(__file__).resolve().parent


def check_wall_loading(output, contrast, translation):
    # The column computes q even when another provider supplies the actual
    # Stokes boundary load. Verify the providers selected for x on the box top.
    parameters = json.loads((output/'parameters.json').read_text())
    selection = parameters['Boundary traction model']['Prescribed traction boundary indicators']['value']
    providers = []
    for entry in filter(str.strip, selection.split(',')):
        indicator, _, provider = entry.partition(':')
        boundary, *components = indicator.split()
        if boundary in ('top', '3') and (not components or 'x' in components[0]):
            providers.append(provider.strip())
    require(providers == ['layered background'],
            f'Expected layered background for the top horizontal traction, got {providers}')
    # The side Dirichlet boundaries include both end heights. Reconstruct the
    # actual Q2 velocity there from its nine Gauss samples on each incident cell.
    corners = np.array([[-6., -2.], [-6., 2.], [6., -2.], [6., 2.]])
    expected = np.tile([translation - contrast/2, translation + contrast/2], 2)
    for step in (0, 1):
        frame = Frame(output, step)
        vx = frame.at(corners)[:, 1]
        same(vx, expected, 1e-12, 'horizontal side-wall end speeds')
        # Initialization applies 0.1 s without committing stress. The first
        # physical parent is also unstressed. Uniform traction then gives
        # du/dy = traction/kappa(y), with integral equal to the imposed jump.
        u, w = gauss(160)
        viscosity = 5.5 + 4.5*np.tanh((-2 + 4*u)/.35)
        dt = .1 if step == 0 else .0125
        kappa = 5*dt/(1+5*dt/viscosity)
        predicted = contrast/(4*np.dot(w, 1/kappa))
        measured = read(output/'layered-background.csv')['q'][step]
        same(measured, predicted, 1e-12, 'background shear traction in Pa')
        print(f'{step}: wall speeds {vx[0]:.12g}, {vx[1]:.12g} m/s, '
              f'contrast {vx[1]-vx[0]:.12g} m/s, prescribed column traction '
              f'{measured:.12g}/{predicted:.12g} Pa')


def check_normalization(original, scaled, factor):
    # Identical initial FE phase/geometry. The raw projected integral is in m
    # and the normalized slip weight consumed by mechanics is in 1/m.
    old, new = Frame(original, 0), Frame(scaled, 0)
    same(new.X, old.X, 0., 'seed positions')
    same(new.rows['phi'], old.rows['phi'], 0., 'initial phase')
    integrals = old.normal_mass(24)
    same(old.surface['I_m'], integrals, 5e-12, 'independent raw normal integral')
    integral_error = same(new.surface['I_m']/factor, integrals, 5e-12, 'scaled raw normal integral')
    pts = np.column_stack([old.rows[k] for k in ('x', 'y')])
    _, _, expected, _ = old.transfer(pts, old.rows['phi'])
    require(np.max(expected) > 0., 'No active slip weight')
    same(old.rows['chi'], expected, 5e-12, 'independent normalized weight')
    weight_error = same(new.rows['chi'], old.rows['chi'], 5e-12, 'normalized slip weight')
    print(f"magnitude factor {factor}: ID 9 integrals {old.surface['I_m'][9]:.12g}, "
          f"{new.surface['I_m'][9]:.12g} m; scaled integral error {integral_error:.3g} m; "
          f"maximum weight {max(expected):.12g}/m, change {weight_error:.3g}/m")


def check_projection_veto(gate, log):
    """Isolate the stress veto at 12.5 ms and check the resulting endpoint."""
    first, *later = log.split('Timestep 1:')[-1].split('Solving Stokes system')[1:]
    parameters = json.loads((gate/'parameters.json').read_text())
    report = parameters['Material model']['Phase field fault']['Report section convergence']['value']
    require(str(report).lower() == 'true', 'Missing Picard rate diagnostics')
    require('Fault Picard rate change:' not in first, 'Rate disagreement obscured the stress veto')
    residual = float(re.search(r'after nonlinear iteration 1: (\S+)', first)[1])
    change = float(re.search(r'Relative change in returned fault stress projection: (\S+)', first)[1])
    require(residual < .001 and change > .4, 'Expected a converged bulk solve and inconsistent stress')
    veto = 'Coupled Stokes unknowns require another Picard iteration'
    require(veto in first and later and 'accepted parent published' not in first,
            'Missing stress veto or next Stokes assembly')
    final = later[-1]
    converged = float(re.search(r'after nonlinear iteration \d+: (\S+)', final)[1])
    require(converged < .001 and veto not in final and 'accepted parent published' in final,
            'Expected coupled convergence before publication')

    parent, frame = Frame(gate, 0), Frame(gate, 1)
    frame.label_step(parent, .0125)
    rates = section_rates(gate, 1, parent, .0125, damping=1.e16)
    rate_error = same(frame.surface['V_m_s'], rates, 1.e-16, 'traction-step section rates')
    cell, actual = (gate/'load-1.txt').read_text().split()
    data = frame.rows[frame.rows['cell']==cell]
    w = .25*np.outer(gauss(3)[1],gauss(3)[1]).ravel()
    k = .0625/(1+.0625/data['eta'])
    shear = 1.4+data['x']
    implicit = w@(2*k*(data['y']*(data['Lxx']-(data['Lxx']+data['Lyy'])/3) +
                       .5*shear*(data['Lxy']+data['Lyx'])))
    xx, _, xy = frame.at(np.column_stack([data['x'], data['y']]),frame.stage_grid).T
    returned = -w@(data['y']*xx+shear*xy)
    work_error = same(float(actual)-implicit, returned, 1.e-10, 'traction-step weak work at returned stage')
    print(f'traction step: Stokes {residual}, returned change {change}, '
          f'{1+len(later)} assemblies, final cell work error {work_error:.3g}, '
          f'rate error {rate_error:.3g} m/s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('aspect', 'plugin', 'destination'):
        parser.add_argument(arg, type=lambda x: Path(x).resolve())
    args = parser.parse_args()
    root = args.destination
    root.mkdir(parents=True, exist_ok=False)
    env = os.environ | dict(ASPECT_SOURCE_DIR=str(here.parents[1]), DEAL_II_NUM_THREADS='1',
                            OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

    def run(name, parameters, diagnostic=None):
        directory = root/name
        directory.mkdir()
        out = directory/'output'
        prm = directory/'input.prm'
        prm.write_text(parameters + f'\nset Additional shared libraries = {args.plugin}\nset Output directory = {out}\n')
        with (directory/'log').open('w') as log:
            result = subprocess.run([args.aspect, prm], stdout=log, stderr=subprocess.STDOUT, env=env)
        if diagnostic:
            require(result.returncode != 0 and diagnostic in (directory/'log').read_text(), name)
        else:
            result.check_returncode()
        return out

    def fault(key, val):
        return f'\nsubsection Material model\n subsection Phase field fault\n  set {key} = {val}\n end\nend\n'

    base = (here/'layered.prm').read_text()
    principal = run('principal', base)
    half_contrast = base + """
subsection Postprocess
  subsection Layered background
    set Wall velocity contrast = 1
  end
end
"""
    lower_load = run('half-contrast', half_contrast)
    check_wall_loading(principal, 2., 2.)
    check_wall_loading(lower_load, 1., 2.)
    unloaded = run('zero-top-traction', half_contrast + """
subsection Boundary traction model
  set Prescribed traction boundary indicators = top:function
  subsection Function
    set Function expression = 0;0
  end
end
""")
    try:
        check_wall_loading(unloaded, 1., 2.)
    except ValueError as exc:
        if 'top horizontal traction' not in str(exc):
            raise
        print(f'Zero top-traction provider rejected: {exc}')
    else:
        raise ValueError('A zero top-traction provider passed the column-load check')
    scaled = run('scaled-profile', base + fault('Degradation magnitude', 200))
    check_normalization(principal, scaled, 4.)
    gate = run('traction-step', (here/'projection_veto.prm').read_text())
    log = (gate.parent/'log').read_text()
    check_projection_veto(gate, log)
    # Model a premature decision after the first returned projection.
    trial = log.split('Timestep 1:')[-1].split('Coupled Stokes unknowns')[0]
    try:
        check_projection_veto(gate, 'Timestep 1:'+trial+'accepted parent published')
    except ValueError as exc:
        require('veto' in str(exc), str(exc))
    else:
        raise ValueError('Early publication escaped the projection check')

    horizontal = (here/'translated_horizontal.prm').read_text()
    for name, width in [('full',0.), ('finite',2.1)]:
        out = run(name,horizontal+fault('Profile half width',width))
        labels = read(out/'material-1-surface-0.csv')
        same(labels['y'], .0125, 2e-8, 'translated y')
        d = 50*.35*1.35/.65**2
        same(labels['I_m']/d,4.,1e-9,'entire in-box normal length')
        same(labels['width_m'],width,2e-8,'transport of finite width or full-ray convention')
        print(f'{name} translated y {labels["y"]}, normal length {labels["I_m"]/d}, '
              f'width {labels["width_m"]}',flush=True)
    cropped = run('cropped',horizontal+fault('Profile half width',2.),'omitted fraction')
    # A unit vertical speed clips the 4 m ray at the incoming half-step.
    lost = re.search(r'omitted fraction ([0-9.]+)', (cropped.parent/'log').read_text())
    same(float(lost[1]), .00625/4., 5.01e-7, 'cropped midpoint fraction at printed precision')
    require(not (cropped/'material-1-surface-0.csv').exists(), 'Published a cropped strip')

    # For a deforming finite strip compute F^{-T} n independently from the
    # two one-sided Q2 velocity gradients at the seed's horizontal cell face.
    deformation = "\nsubsection Boundary velocity model\n subsection Function\n  set Function expression = -.1*x;1+.1*y\n end\nend\n"
    out = run('deformed', horizontal + deformation + fault('Profile half width', 2.1))
    before, after = (read(out/f'material-{step}-surface-0.csv') for step in (0,1))
    bulk = read(out/'material-0-rank0.csv')
    def velocity_and_gradient(point):
        samples = []
        for cell in np.unique(bulk['cell']):
            rows = np.sort(bulk[bulk['cell']==cell],order='q')
            center = np.array([rows['x'].mean(),rows['y'].mean()])
            unit = (point-center)/.5+.5
            if np.all(unit>=-1e-12) and np.all(unit<=1+1e-12):
                weights = np.outer(basis(unit[1]),basis(unit[0])).ravel()
                samples.append([weights@rows[k] for k in ('vx','vy','Lxx','Lxy','Lyx','Lyy')])
        require(len(samples)==(2 if point[1]==0 else 1), 'Missing one-sided velocity gradient')
        values = np.mean(samples, axis=0)
        return values[:2], values[2:].reshape(2,2)

    points = np.column_stack((before['x'], before['y']))
    radius = np.full(2, 2.1)
    for half in range(2):
        edge = points[1]-points[0]
        normal = np.array([-edge[1],edge[0]])/np.linalg.norm(edge)
        for j, point in enumerate(points):
            velocity, gradient = velocity_and_gradient(point)
            deformation = np.eye(2)+.00625*gradient
            radius[j] /= np.linalg.norm(np.linalg.solve(deformation.T, normal))
            points[j] += .00625*velocity
    same(np.column_stack((after['x'], after['y'])), points, 2e-12, 'two half-step positions')
    same(after['width_m'], radius, 2e-12, 'deformation of normal radius')
    require(np.all(abs(radius-2.1)>1e-4), 'The material width must measurably deform')
    print('deformed widths',after['width_m'],flush=True)

    frozen = run('frozen',base+fault('Fault geometry','fixed interior'))
    initial, final = Frame(frozen,0), Frame(frozen,2)
    same(initial.X,final.X,0.,'frozen vertices')
    initial_load = lambda path: float((path/'load-0.txt').read_text().split()[1])
    same(initial_load(frozen),initial_load(principal),1e-14,'zero-duration weak action')
    same(initial.rows['offset_xy'],Frame(principal,0).rows['offset_xy'],1e-12,'initial projected shear')
    # A uniform polynomial gives the same bulk iterate in both nodal and Bernstein bases.
    static = horizontal + fault('Fault geometry', 'fixed interior')
    with_transport = run('constant-frozen', static)
    no_transport = static + """
set Nonlinear solver scheme = single Advection, iterated Stokes
subsection Compositional fields
  set Compositional field methods = explicit DG SSPRK3, explicit DG SSPRK3, explicit DG SSPRK3, static
end
"""
    without_transport = run('static-frozen',no_transport)
    same(initial_load(with_transport),initial_load(without_transport),1e-12,'independent mechanical selection')
    run('invalid-selection', no_transport+fault('Fault geometry','advected interior'),
        'requires bounded SSPRK3 transport')
    print('initial assembled weak action, fixed and advected',initial_load(frozen),initial_load(principal),
          'constant, selected and static',initial_load(with_transport),initial_load(without_transport),flush=True)

    # Swap phase and xx, including their roles, methods and nonuniform initial data.
    settings = json.loads((principal/'parameters.json').read_text())
    fields = settings['Compositional fields']
    phase = (settings['Phase field']['Phase composition']['value'] or
             settings['Postprocess']['Phase field surface energy']['Phase composition']['value'] or
             'phase_field')
    names = [name.strip() for name in fields['Names of fields']['value'].split(',')]
    order = list(range(len(names)))
    phase_slot, stress_slot = names.index(phase), names.index('stress_xx')
    order[phase_slot], order[stress_slot] = stress_slot, phase_slot

    def reordered(value, separator):
        pieces = [piece.strip() for piece in value.split(separator)]
        require(len(pieces) == len(names), 'Need one value per named composition')
        return separator.join(pieces[i] for i in order)

    ordered = base + '\nsubsection Compositional fields\n'
    for key in ('Names of fields', 'Types of fields', 'Compositional field methods'):
        ordered += f"  set {key} = {reordered(fields[key]['value'], ',')}\n"
    ordered += 'end\n'
    for model in ('Initial composition model', 'Boundary composition model'):
        expression = settings[model]['Function']['Function expression']['value']
        ordered += (f"subsection {model}\n subsection Function\n"
                    f"  set Function expression = {reordered(expression, ';')}\n end\nend\n")
    permuted = run('permuted',ordered)
    worst = 0.
    for step in (0,1,2):
        a,b = Frame(principal,step),Frame(permuted,step)
        np.testing.assert_array_equal(a.rows['cell'],b.rows['cell'])
        for key in a.rows.dtype.names:
            if key!='cell':
                worst = max(worst,same(a.rows[key],b.rows[key],1e-10,key))
        for key in a.surface.dtype.names:
            worst = max(worst,same(a.surface[key],b.surface[key],1e-10,key))
    print(f'permuted named bulk and surface columns, maximum difference {worst:.4g}')


if __name__ == '__main__':
    main()
