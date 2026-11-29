"""Confirm that DG stress transport queries the measured incoming point at each contact."""
import argparse
import csv
import os
from pathlib import Path
import subprocess


def check(crop, inflow_table, destination):
    destination.mkdir()
    with inflow_table.open() as file:
        samples = [r for r in csv.DictReader(file) if r['parent_step']=='0']
    for face, y in (('bottom', 0.), ('top', 125.)):
        row, = [r for r in samples if r['face'] == face]
        x = float(row['closest_incoming_x_m'])
        if abs(float(row['contact_offset_m'])) > 1. or float(row['contact_un_m_s']) >= 0.:
            raise ValueError(f'Expected a native incoming sample within 1 m of the {face} contact')
        directory = destination / face
        directory.mkdir()
        for name in ('plugins', 'historical-vertices.txt'):
            (directory/name).symlink_to(crop/name)
        # An invalid shear value in a 2 mm window around *one* Q8 boundary
        # point marks whether production actually calls the parsed exterior.
        shear = f'if(abs(y-{y})<1e-8,if(abs(x-({x:.17g}))<0.001,sqrt(-abs(x)-1),0),0)'
        (directory/'case.prm').write_text((crop/'step-1-input.txt').read_text()+f"""
subsection Material model
  subsection Phase field fault
    subsection Exterior parent stress
      set Function expression = 0; 0; {shear}
    end
  end
end
""")
        env=os.environ | dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", DEAL_II_NUM_THREADS="1")
        with (directory/'run.log').open('x') as stream:
            run=subprocess.run(['mpiexec','-n','2',crop/'plugins/aspect-release','case.prm'],cwd=directory,
                               env=env, stdout=stream, stderr=subprocess.STDOUT)
        text=' '.join((directory/'run.log').read_text().split())
        expected='Nonfinite exterior parent stress xy on 1 of 2 ranks at SSPRK stage 1, time 0 s.'
        profiles=list((directory/'historical-output').glob('fault-profile-*.txt'))
        if not run.returncode or expected not in text or [p.name for p in profiles]!=['fault-profile-0000000.txt']:
            raise ValueError(f'{face}: missing expected stage-1 detection before publication; see {directory}/run.log')
        print(f'{face}: x={x:.12f} m, y={y:g} m, u.n={float(row["contact_un_m_s"]):.8g} m/s; {expected}')


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('crop','inflow_table','new_directory'):
        p.add_argument(key,type=lambda value:Path(value).resolve())
    args=p.parse_args()
    check(args.crop,args.inflow_table,args.new_directory)
