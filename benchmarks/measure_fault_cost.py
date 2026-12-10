"""Pair two Linux Release builds on the same installed mature input."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "growing_fault"))
from parameter_file import historical_transport_input


def measure_rank(aspect):
    # wait4 reports the solver child's lifetime high-water mark on this rank.
    child = os.fork()
    if child == 0:
        os.execl(aspect, aspect, 'input.prm')
    _, status, usage = os.wait4(child, 0)
    if status:
        raise SystemExit(os.waitstatus_to_exitcode(status) or 1)
    rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
    Path(f'rank-{rank}.rss').write_text(str(usage.ru_maxrss))


def run(binary, directory, settings, ranks, launcher):
    directory.mkdir()
    (directory/'input.prm').write_text(settings)
    command = [launcher, '--map-by', 'core', '--bind-to', 'core', '-np', str(ranks),
               sys.executable, str(Path(__file__).resolve()), '--rank', str(binary)]
    start = time.monotonic()
    with (directory/'log').open('w') as log:
        subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env=os.environ | dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', DEAL_II_NUM_THREADS='1'))
    seconds = time.monotonic() - start
    log = (directory/'log').read_text()
    frames = re.split(r'^\*\*\* Timestep \d+:', log, flags=re.MULTILINE)[1:]
    clocks = [float(re.match(r'\s*t=([\d.eE+-]+) seconds', frame)[1]) for frame in frames]
    expected = [0, .0125, .025]
    if clocks != expected:
        raise ValueError(f'{directory}: observed clocks {clocks}')
    marker = 'Solving Stokes system'
    counts = tuple(frame.count(marker) for frame in frames)
    if any(count == 0 for count in counts[1:]):
        raise ValueError(f'{directory}: missing solver iterations')
    wall = float(re.findall(r'Total wallclock time elapsed since start\s*\|\s*([\d.eE+-]+)s', log)[-1])
    peaks = [int((directory/f'rank-{i}.rss').read_text()) for i in range(ranks)]
    return counts, seconds, wall, peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('baseline', 'current', 'destination'):
        parser.add_argument(arg, type=lambda p: Path(p).resolve())
    parser.add_argument('--mpiexec', default='mpirun')
    args = parser.parse_args()
    if args.baseline.samefile(args.current):
        parser.error('supply distinct executables')
    args.destination.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    cases = [('mature', 'fixed_fault/fixed_fault.prm', 1, 'fixed fault statistics, velocity statistics')]
    with (args.destination/'cost.csv').open('w') as result:
        writer = csv.writer(result)
        writer.writerow(['case', 'pair', 'build', 'elapsed_s', 'aspect_s', 'rss_KiB_by_rank', 'assemblies_by_clock'])
        for name, fixture, ranks, reports in cases:
            reporting = f'''
set Output directory = output
subsection Postprocess
  set List of postprocessors = {reports}
end
'''
            inputs = {label: (here/fixture).read_text() + reporting for label in ('baseline', 'current')}
            if name == 'mature':
                inputs['baseline'] = historical_transport_input(inputs['current'])
            times = {'baseline': [], 'current': []}
            reference = {}
            for pair in range(5):  # Discard one warm-up pair. Alternate first launch.
                order = list(times) if pair % 2 == 0 else list(reversed(times))
                for label in order:
                    run_dir = args.destination/f'{name}-{pair}-{label}'
                    counts, elapsed, wall, peaks = run(getattr(args, label), run_dir, inputs[label], ranks,
                                                       args.mpiexec)
                    observed = ((run_dir/'output/statistics').read_bytes(), counts)
                    # Across ASPECT versions the statistics schema and Newton
                    # reports differ. Check repeatability within each version.
                    key = 'matched'
                    if observed != reference.setdefault(key, observed):
                        raise ValueError(f'{run_dir}: statistics or nonlinear work differ from the matched control')
                    writer.writerow([name, pair, label, f'{elapsed:.6f}', wall, ' '.join(map(str, peaks)),
                                     ' '.join(map(str, counts))])
                    result.flush()
                    if pair:
                        times[label].append(elapsed)
            for label, samples in times.items():
                print(f'{name} {label}: median end-to-end {statistics.median(samples):.4f} s', flush=True)
if __name__ == '__main__':
    if sys.argv[1:2] == ['--rank']:
        measure_rank(sys.argv[2])
    else:
        main()
