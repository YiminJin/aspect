"""Fresh runs from the balanced audit inputs. Each rank has one thread."""
import os
from pathlib import Path
import subprocess
import sys


def run(exe, root, name, n, settings, error=None):
    work = root / f'{name}-{n}'
    work.mkdir(parents=True)
    out = work/'out'
    prm = work/'case.prm'
    prm.write_text(settings+f'\nset Output directory = {out}\n')
    print(work.name, flush=True)
    with (work/'log').open('w') as log:
        result = subprocess.run(['mpirun','-np',str(n),exe,prm],stdout=log,stderr=subprocess.STDOUT,
                                env=os.environ | {'ASPECT_SOURCE_DIR': str(Path.cwd())}, timeout=120)
    if error:
        assert result.returncode and error in (work/'log').read_text(errors='replace'), work
    else:
        result.check_returncode()
    return out


def balanced(audit, plugins, case='lift'):
    return f'''include {audit}/{case}.prm
set Additional shared libraries = {plugins}/compression/libbp3_qd.release.so, {plugins}/probe/libthermal_probe.release.so
subsection Material model
  subsection Simple model
    set Thermal expansion coefficient = 0
  end
end
'''


mixed = '''
set End time = 20000000
subsection Discretization
  subsection Stabilization parameters
    set alpha = 1
  end
end
subsection Boundary velocity model
  set Prescribed velocity boundary indicators = left:BP3 balanced loading, right:BP3 balanced loading, bottom:BP3 balanced loading, left:function, right:function, bottom:function
  subsection Function
    set Function expression = 3.5e-10;-1e-10
  end
end
'''

if __name__ == '__main__':
    exe, plugins, audit, root = map(Path,sys.argv[1:5])
    for n in (1,2):
        for name in sys.argv[5:] or ('dg','inflow','lift','mixed','changing','supg','wall'):
            settings = balanced(audit, plugins, name if name in ('dg','inflow') else 'lift')
            if name in ('mixed','changing','wall','supg'):
                settings += mixed
            if name == 'changing':
                settings = settings.replace('3.5e-10;-1e-10','3.5e-10+1e-17*t;-1e-10')
            if name == 'supg':
                settings += '''
subsection Discretization
  subsection Stabilization parameters
    set Stabilization method = SUPG
  end
end
subsection Material model
  subsection Simple model
    set Thermal conductivity = 0.02
  end
end
subsection Boundary temperature model
  set Fixed temperature boundary indicators = left, right, top, bottom
  set List of model names = function
  subsection Function
    set Function expression = 300+x
  end
end
'''
            if name == 'wall':
                settings += '''
subsection Boundary temperature model
  set Allow fixed temperature on outflow boundaries = false
  set Fixed temperature boundary indicators = right, top
  set List of model names = function
  subsection Function
    set Function expression = 300+x
  end
end
'''
            run(exe,root,name,n,settings)
