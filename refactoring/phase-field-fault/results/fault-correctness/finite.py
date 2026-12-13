"""Exercise section convergence and both comparison sites in a private Release executable."""
import os
from pathlib import Path
import subprocess
import sys

build, layered, root = map(Path, sys.argv[1:4])
root.mkdir()
baseline = '--baseline' in sys.argv
for ranks in (1, 2):
    def run(label, flags=(), error='', newton=False, resolved=False, interior=False):
        work = root/f'{label}-{ranks}'
        work.mkdir()
        if interior:
            base = 'layered_moving_fault/layered.prm'
            plugin = layered
            settings = ''
        else:
            base = 'fixed_fault/picard_section/section.prm'
            plugin = build/'plugin/libpicard_section.release.so'
            settings = 'set Nonlinear solver scheme = single Advection, iterated ' + ('Newton ' if newton else '') + 'Stokes\n'
            if resolved:
                settings += '''set Pressure normalization = no
subsection Boundary velocity model
  set Prescribed velocity boundary indicators = left:function, right:function, bottom:function, top x:function
end
subsection Boundary traction model
  set Prescribed traction boundary indicators = top y:function
end
subsection Material model
  subsection Phase field fault
    set Friction normal stress = resolved normal traction
    set Background compression = 5
  end
end
'''
        prm = work/'case.prm'
        out = work/'output'
        prm.write_text(f'''include {Path('benchmarks').resolve()}/{base}
set Additional shared libraries = {plugin}
set Output directory = {out}
set End time = 0
{settings}''')
        with (work/'log').open('w') as log:
            status = subprocess.run(['mpirun', '-np', str(ranks), build/'aspect-release', prm],
                                    env=os.environ | dict.fromkeys(flags, '1'),
                                    stdout=log, stderr=subprocess.STDOUT, timeout=35)
        log = (work/'log').read_text(errors='replace')
        published = (out/'accepted-0.csv').exists() if not interior else 'Postprocessing:' in log
        print(work.name, status.returncode, published, flush=True)
        if baseline:
            assert published == (label not in ('newton', 'missing')), work
            return
        if not interior:
            assert 'Zero load scale 0 diagonal 0.25' in log and 'Zero load scale 0 diagonal 0\n' in log
            assert 'Center sample force 0 scale 1' in log and 'Center sample force 0.25 scale 1' in log
        if error:
            assert status.returncode and error in log and not published, work
        else:
            assert not status.returncode and published, work

    for flag, label in [('BAD_TRACTION','traction'), ('BAD_SLOPE','slope'), ('BAD_AGE','age')]:
        run(label, [flag]+([] if label == 'traction' else ['FIX_ALL']), 'Nonfinite fault section sample')
    run('prescribed', ['FIX_ALL', 'BAD_TRACTION'], 'Nonfinite fault section sample')
    run('newton', ['BAD_TRACTION'], 'Nonfinite fault section sample', newton=True)
    run('missing', ['NO_COMPRESSION'], 'derivative with respect to compression', newton=True, resolved=True)
    run('adiabat', ['NO_COMPRESSION'], newton=True)
    run('picard', ['NO_COMPRESSION'], resolved=True)
    run('finite')
    run('returned', ['BAD_RETURN'], 'Nonfinite fault rate')
    run('projection', ['BAD_STRESS'], 'Nonfinite interior fault projection', interior=True)
    run('norm', ['BAD_NORM'], 'Nonfinite interior fault projection', interior=True)
