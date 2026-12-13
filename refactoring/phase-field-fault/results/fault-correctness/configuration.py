"""Configuration controls. Use a signed translating clock deck and its saved generations."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

exe, plugin, deck, checkpoints, root = map(Path,sys.argv[1:6])
baseline = '--baseline' in sys.argv
root.mkdir()
for ranks in (1,2):
    def run(shape, start=.02, steps=0, error='', extra='', restart=False):
        work = root/f'{shape}-{start}-{ranks}'
        work.mkdir()
        out = work/'output'
        if restart:
            shutil.copytree(checkpoints/f'clean-{ranks}/output/restart/02',out/'restart/02')
            extra += '\nset Resume computation = true\nsubsection Checkpointing\n set Resume checkpoint = 2\nend\n'
        prm = work/'case.prm'
        prm.write_text(f'''include {deck}
set Additional shared libraries = {plugin}
set Start time = {start}
set End time = {start+.01*steps}
set Output directory = {out}
{extra}''')
        with (work/'log').open('w') as log:
            result = subprocess.run(['mpirun','-np',str(ranks),exe,prm], env=os.environ | {'TEST_CURVE':shape},
                                    stdout=log, stderr=subprocess.STDOUT, timeout=90)
        log = (work/'log').read_text(errors='replace')
        initialized = (out/'points-0000-r0.csv').exists()
        print(work.name, 'exit', result.returncode, 'initial export', initialized, flush=True)
        if baseline:
            if shape == 'adiabat':
                assert result.returncode and initialized and 'Signed curve resistance requires prescribed compression.' in log
            elif not steps:
                assert not result.returncode and initialized
            return
        if error:
            assert result.returncode and error in log and not list(out.glob('balance-*.csv')), work
            assert initialized == (steps > 0 and shape != 'adiabat' and not restart), work
        else:
            assert not result.returncode and initialized, work

    adiabatic = '''subsection Material model
 subsection Phase field fault
  set Friction normal stress = adiabatic pressure
  set Prescribed fault compression =
  {}
 end
end'''
    run('adiabat',steps=1,error='Nonlinear cohesive resistance requires prescribed compression',extra=adiabatic.format(''))
    for curve in ('bend','reverse','outside'):
        run(curve, error='Prescribed cohesive curve')
    for curve in ('horizontal','vertical','inclined','rotating'):
        run(curve)
    run('rotating',start=.04)
    # Motion failures on valid initial data. A fresh restart has no step-zero export.
    run('late',steps=1,error='Prescribed cohesive curve')
    run('endpoint',steps=1,error='Prescribed cohesive curve')
    run('late',start=.03,steps=1,error='Prescribed cohesive curve',restart=True)
    if not baseline:
        run('changed',steps=1,error='Prescribed cohesive curve')
        run('signed',steps=1)
        run('linear',steps=1,extra=adiabatic.format('''set Resistance law = linear dashpot
  set Dashpot impedance = 30000
  set Initial curve vertex ages ='''))
