"""Build a scratch copy of the selector that exports its inputs and chosen scores."""
import argparse
import json
import shlex
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[3]
solver = Path('source/simulator/solver/fault_growth_direction.cc')
baseline = 'd9364255aa0c279c5f45580848f923409cee975d'


def substitute(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(anchor)
    return text.replace(anchor, replacement)


def build_binary(release, scratch):
    target = release/'CMakeFiles/aspect.exe.release.dir'
    unity, = [p for p in (target/'Unity').glob('*.cxx') if str(repo/solver) in p.read_text()]
    unit = scratch/unity.name
    unit.write_text(substitute(unity.read_text(), str(repo/solver), str(scratch/solver.name)))
    entry, = [c for c in json.loads((release/'compile_commands.json').read_text()) if c['file'] == str(unity)]
    compile_cmd = shlex.split(entry['command'])
    obj = compile_cmd[compile_cmd.index('-o')+1]
    compile_cmd[compile_cmd.index(obj)] = str(scratch/'direction.o')
    compile_cmd[compile_cmd.index(str(unity))] = str(unit)
    subprocess.run(compile_cmd, cwd=release, check=True)
    link = shlex.split((target/'link.txt').read_text())
    link[link.index(obj)] = str(scratch/'direction.o')
    link[link.index('-o')+1] = str(scratch/'aspect-directions')
    link = [('-Wl,--dependency-file='+str(scratch/'link.d') if arg.startswith('-Wl,--dependency-file=')
             else arg) for arg in link]
    subprocess.run(link, cwd=release, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('--baseline', action='store_true', help='observe the pinned selector and moment function')
    parser.add_argument('--impose', action='store_true', help='replay the captured outgoing plane map at every call')
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=False)
    if args.baseline:
        old = lambda path: subprocess.check_output(['git', 'show', f'{baseline}:{path}'], cwd=repo, text=True)
        source = old(solver)
        header = old('include/aspect/material_model/phase_field_fault/growth_criterion.h')
        # Add only the old overload. All other compiled physics is shared.
        moment = header[header.index('  inline std::array'):header.index('  struct OnsetScore')]
        source = substitute(source, '  namespace\n', moment + '  namespace\n')
    else:
        source = (repo/solver).read_text()
    source = '#include <fstream>\n#include <iomanip>\n' + source
    key = '    Values moments('
    source = substitute(source, key, r'''
    static unsigned int call = 0;
    ++call;
    const auto rank = Utilities::MPI::this_mpi_process(comm);
    const auto prefix = sim.get_output_directory()+"direction-"+std::to_string(call);
    std::ofstream pts(prefix+"-r"+std::to_string(rank));
    pts << std::setprecision(17);
''' + key)
    key = '            const auto local = onset_moments'
    source = substitute(source, key, r'''            pts << k << ' ' << id << ' ' << q << ' ' << p.area << ' ' << p.kernel
                << ' ' << stage_phase << ' ' << u << ' ' << v << '\n';
''' + key)
    key = '          if (score(selected)'
    source = substitute(source, key, r'''          if (rank == 0)
            {
              std::ofstream out(prefix+"-choices",std::ios::app);
              out << std::setprecision(17) << sim.get_timestep_number() << ' ' << k << ' ' << angles[k] << ' '
                  << selected << ' ' << score(selected) << ' ' << score(angles[k]) << ' ' << m[8] << ' '
                  << material.maxwell().m << ' ' << h << ' ' << geometry.width(k) << ' '
                  << friction_pressures.values[k] << '\n';
            }
''' + key)
    if args.impose:
        source = substitute(source, '    ++call;', '    ++call;\n    const auto incoming = angles;')
        key = '    return changed;'
        source = substitute(source, key, r'''    std::ifstream schedule(prefix+"-impose");
    AssertThrow(schedule, ExcMessage("Missing plane schedule for selection call "+std::to_string(call)));
    std::ofstream log(prefix+"-installed-r"+std::to_string(rank));
    log << std::setprecision(17);
    changed = false;
    for (unsigned int k = 0; k < angles.size(); ++k)
      {
        unsigned int id;
        double before, after;
        AssertThrow((schedule >> id >> before >> after) && id==k && before==incoming[k] &&
                    std::isfinite(after) && (eligible[k] || before==after),
                    ExcMessage("Incompatible plane schedule"));
        log << k << ' ' << before << ' ' << angles[k] << ' ' << after << '\n';
        angles[k] = after;
        changed |= before != after;
      }
    std::string extra;
    AssertThrow(!(schedule >> extra), ExcMessage("Surplus plane schedule records"));
''' + key)
    (scratch/solver.name).write_text(source)
    build_binary(args.release.resolve(), scratch)


if __name__ == '__main__':
    main()
