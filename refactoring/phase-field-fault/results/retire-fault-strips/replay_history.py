"""Replay the small curve checkpoint, controller and ordinary post-accept refinement controls."""
import argparse
import filecmp
import os
from pathlib import Path
import shutil
import subprocess
import sys


PILOT = Path(__file__).resolve().parents[4] / 'benchmarks/growing_fault/nodal_friction/run.py'
CHECKPOINT = 'subsection Checkpointing\n set Steps between checkpoint = 1\nend\n'
CONTROLLER = '''subsection Time stepping
 set List of model names = fault RSF
 subsection Fault RSF
  set Slip resolution policy = weakening dependent
  set Report timestep limits = true
 end
end
'''
REFINE = '''subsection Mesh refinement
 set Initial adaptive refinement = 0
 set Time steps between mesh refinement = 0
 set Additional refinement times = .015
 set Refinement fraction = 1
 set Coarsening fraction = 0
 set Strategy = minimum refinement function
 subsection Minimum refinement function
  set Function expression = 1
 end
end
'''


def compare(left, right, files):
    for name in files:
        if not filecmp.cmp(left / name, right / name, shallow=False):
            raise ValueError(f'{name} differs between {left} and {right}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('baseline_exe', 'baseline_plugin', 'candidate_exe', 'candidate_plugin', 'output'):
        parser.add_argument(arg, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', DEAL_II_NUM_THREADS='1')
    for tier, exe, plugin in [('baseline', args.baseline_exe, args.baseline_plugin),
                              ('candidate', args.candidate_exe, args.candidate_plugin)]:
        root = args.output / tier
        subprocess.run([sys.executable, PILOT, exe, plugin, root/'first',
                        '--mode', 'signed-rsf', '--cells', '16', '--speed', '0'], check=True)
        base = (root/'first/case.prm').read_text()
        cases = [('parent', .01, CHECKPOINT, None), ('clean', .02, CHECKPOINT, None),
                 ('continued', .02, CHECKPOINT, root/'parent/output/restart'),
                 ('controller', .02, CHECKPOINT+CONTROLLER, None),
                 ('refined', .03, REFINE, None)]
        if tier == 'candidate':
            cases.append(('continued-old', .02, CHECKPOINT, args.output/'baseline/parent/output/restart'))
        for name, end, settings, restart in cases:
            case = root / name
            case.mkdir()
            if restart:
                shutil.copytree(restart, case/'output/restart')
            (case/'case.prm').write_text(base + f'\nset End time = {end}\nset Output directory = output\n'
                                        + f'set Resume computation = {str(bool(restart)).lower()}\n' + settings)
            with (case/'log').open('w') as log:
                subprocess.run([exe, 'case.prm'], cwd=case, stdout=log, stderr=subprocess.STDOUT, check=True)
            output = case / 'output'
            if restart:
                compare(root/'clean/output', output, ['nodes-2.csv', 'ages-2.csv', 'fields-0002-r0.csv',
                                                     'points-0002-r0.csv', 'balance-0002.csv'])
            if name == 'refined' and 'Number of active cells: 512' not in (case/'log').read_text():
                raise ValueError('The accepted 128-cell mesh did not refine to 512 cells')
            if tier == 'candidate' and name != 'continued-old':
                reference = args.output / 'baseline' / name / 'output'
                files = sorted(p.name for p in reference.glob('*.csv'))
                if not files or files != sorted(p.name for p in output.glob('*.csv')):
                    raise ValueError(f'{name}: physical file inventory differs')
                compare(reference, output, files)
                print(f'{name}: {len(files)} matched CSVs')
            if name == 'continued-old':
                print('Baseline checkpoint continued to the candidate clean endpoint at 20 ms.')


if __name__ == '__main__':
    main()
