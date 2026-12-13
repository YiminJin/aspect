"""Run from the source root with a matched executable and private BP3 plugin."""
from pathlib import Path
import os, sys, subprocess, re, shutil

build, root = map(Path, sys.argv[1:3])
base = Path('benchmarks/fixed_fault/midpoint_age/balanced.prm').resolve()
root.mkdir()
for ranks in (1, 2):
    def run(name, ceiling='1', budget='0', recording=True, restart=None):
        work = root / f'{name}-{ranks}'
        work.mkdir()
        out = work / 'output'
        if restart:
            shutil.copytree(restart / 'restart/02', out / 'restart/02')
        param = work / 'case.prm'
        param.write_text(f'''include {base}
set Output directory = {out}
set Additional shared libraries = {build}/compression/libbp3_qd.release.so
set Resume computation = {str(bool(restart)).lower()}
set Nonlinear solver failure strategy = cut timestep size
subsection Checkpointing
  set Steps between checkpoint = 1
  set Number of checkpoints to keep = 4
  {"set Resume checkpoint = 2" if restart else ""}
end
subsection Boundary traction model
  subsection Function
    set Function expression = 0;-2e6+10000*t
  end
end
subsection Initial composition model
  subsection Function
    set Function expression = 100000;100000;0;.35
  end
end
subsection Time stepping
  set List of model names = function, fault RSF
  subsection Fault RSF
    set Maximum slip fraction = {budget}
    set Maximum logarithmic state change = 0
    set Report timestep limits = true
  end
  subsection Function
    set Function expression = {ceiling}
  end
end
subsection Material model
  subsection Phase field fault
    set Record section tractions = {str(recording).lower()}
    set Friction normal stress = resolved normal traction
    set Background compression = 48000000
  end
end
subsection Postprocess
  set List of postprocessors = {"BP3 first event profiles" if recording else ""}
  subsection BP3 profiles
    set Time interval = 0
  end
end
''')
        env = os.environ.copy()
        if name == 'veto':
            env['VETO_RECOVERY'] = '1'
        with (work/'log').open('w') as log:
            subprocess.run(['mpirun', '-np', str(ranks), build/'aspect-release', param],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
        return out

    veto = run('veto')
    manager = run('manager', budget='1.251e-7')
    regions = 'band junction patch edge_inside edge_outside site plane surface bottom'.split()

    def observations(out):
        return (out/'bp3-compression.txt').read_text().splitlines()[1:]

    def physical(line):
        fields = line.split()
        return fields[:5] + fields[6:]  # omit cuts

    for trial, mechanism in [(veto, 'Test veto after traction measurement'), (manager, 'retry_reason=slip')]:
        log = (trial.parent/'log').read_text()
        assert log.count(mechanism) == log.count('Repeating the current time step') == 1
        attempts = (trial/'recoveries').read_text().split('attempt ')[1:]
        assert len(attempts) == 3 and attempts[0].startswith('1 1\n')
        rows = observations(trial)
        if '--baseline' in sys.argv:
            assert [s.split()[6] for s in rows if s.startswith('accepted 1 1 1 0 ')] == regions
            assert attempts[0].splitlines()[1:] == rows[9:18]
            print(trial, 'published discarded observations', len(rows)-27)
            continue

        duration = attempts[1].split()[1]
        assert float(duration) == (0.5 if trial == veto else float(re.search(r'retry_dt=(\S+)', log)[1]))
        clean = run(trial.parent.name.split('-')[0]+'-clean', duration)
        assert len(rows) == 27
        assert list(map(physical, rows)) == list(map(physical, observations(clean)))
        for step, end, dt in [(0, 0, 0), (1, float(duration), float(duration)), (2, 1, 1-float(duration))]:
            group = rows[step*9:(step+1)*9]
            assert [s.split()[6] for s in group] == regions
            for line in group:
                fields = line.split()
                assert fields[0] == 'accepted'
                assert list(map(float, fields[1:6])) == [step, end, dt, end-dt, int(step == 1)]
                assert (fields[8] == '-1') == (fields[6] in ('site', 'plane'))
                raw, pressure, normal = map(float, fields[-3:])
                assert abs(raw-(48e6+pressure+normal)) < 2e-8
                # Uniform 100 kPa in-plane prestress, unit normal. The small
                # slip perturbation adds <0.02 Pa to the hydrostatic solution.
                expected = 2.1e6-1.e4*(end-dt/2)
                tolerance = .0001 if not step else .02
                assert abs(pressure-expected) < tolerance and abs(normal+1e5) < tolerance
            # The previous accepted view must survive both failed attempts.
            assert attempts[step].splitlines()[1:] == (rows[:9] if step < 2 else rows[9:18])
        event = (trial/'bp3-95-years.txt').read_text().splitlines()
        assert event[5:] == rows[9:18] and event[0].split()[1] == duration
        for line in event[1:4]:
            assert abs(float(line.split()[3])-(5.e7-5000*float(duration))) < .02
        for file in [*trial.glob('fields*'), *trial.glob('fault-profile*'), trial/'age-patch.csv']:
            assert file.read_bytes() == (clean/file.name).read_bytes(), file
        print(trial, 'accepted states match clean run at', duration, 'and 1 s')

    if '--baseline' not in sys.argv:
        resumed = run('resumed', '.5', restart=veto)
        assert observations(resumed) == observations(veto)[-9:]
        assert (resumed/'fault-profile-0000002.txt').read_bytes() == (veto/'fault-profile-0000002.txt').read_bytes()
        disabled = run('disabled', '.5', recording=False)
        assert not (disabled/'bp3-compression.txt').exists()
        assert 'accepted' not in (disabled/'recoveries').read_text()
        for file in veto.glob('fields*'):
            assert file.read_bytes() == (disabled/file.name).read_bytes()
