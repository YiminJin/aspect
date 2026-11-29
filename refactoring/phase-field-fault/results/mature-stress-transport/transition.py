"""Run a BP3 diagnostic reaching both friction-transition knots on the physical fault."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'benchmarks/bp3_qd_thrust'))
from make_historical_vertices import output_rows


def run(package, directory, ranks):
    directory.mkdir()
    (directory/'plugins').symlink_to(package/'plugins')
    height = 18000.
    sine = math.sqrt(.75)
    stations = [height/sine, 18000., 15000., 0.]
    anchors = [(.5*s, height-sine*s) for s in stations]
    with (directory/'historical-vertices.txt').open('x') as table:
        print(*output_rows(anchors, 125.), sep='\n', file=table)
    # Same dip, AT1 profile, depth-dependent RSF and 20 m filter. Root squares
    # are 2 km; the finest mesh is 31.25 m (the historical intermediate control).
    (directory/'case.prm').write_text((package/'production.prm').read_text() + """
set End time = 900
set Maximum first time step = 400
set Maximum time step = 500
subsection Geometry model
  subsection Box
    set Box origin X coordinate = -4000
    set X extent = 20000
    set Y extent = 18000
    set X repetitions = 10
    set Y repetitions = 9
  end
end
subsection Mesh refinement
  set Initial global refinement = 6
  set Minimum refinement level = 1
end
subsection Material model
  subsection Phase field fault
    set Profile half width = 83
  end
end
subsection Postprocess
  subsection Visualization
    set Time between graphical output = 0
  end
  subsection BP3 profiles
    set Time interval = 0
  end
end
""")
    env = os.environ | dict(OMP_NUM_THREADS="1", DEAL_II_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (directory/'run.log').open('x') as output:
        subprocess.run(['mpiexec', '-n', str(ranks), package/'plugins/aspect-release', 'case.prm'],
                       cwd=directory, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('extracted_package', type=Path)
    p.add_argument('new_directory', type=Path)
    p.add_argument('--ranks', type=int, choices=(1,2), default=2)
    a = p.parse_args()
    run(a.extracted_package.resolve(), a.new_directory.resolve(), a.ranks)
