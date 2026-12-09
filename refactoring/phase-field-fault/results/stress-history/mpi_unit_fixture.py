"""Exercise the complete unit suite on two ranks with three rank-aware fixtures."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess


def adjusted_case(path, name):
    text = path.read_text()
    before, marker, body = text.partition(f'TEST_CASE("{name}")')
    assert marker
    includes_and_helpers = before.partition('TEST_CASE(')[0]
    body = body.partition('\nTEST_CASE(')[0]
    if name.startswith('CPO'):
        # The production CPO seed is the input plus the rank. These fixed
        # random-matrix expectations were generated with effective seed 1.
        setting = 'prm.set("Random number seed","1");'
        assert body.count(setting) == (1 if name.endswith('tensor') else 2)
        body = body.replace(setting, 'prm.set("Random number seed", '
                            'std::to_string(1-dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)));')
    else:
        # Rank zero supplies the file diagnostic. The other participants
        # receive the collective error flag and throw QuietException.
        prefix, marker, remainder = body.partition('  REQUIRE_THROWS_WITH(')
        assert marker and remainder.rstrip().endswith('}')
        body = prefix + '  if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)==0)\n    ' + (
            marker + remainder.rstrip()[:-1]).strip() + '''
  else
    REQUIRE_THROWS_AS(
      aspect::Utilities::read_and_distribute_file_content("does-not-exist.cc", MPI_COMM_WORLD),
      aspect::QuietException);
}
'''
    return includes_and_helpers + f'TEST_CASE("MPI fixture {name}")' + body


def build_fixture(source, entry, output):
    compiler = shlex.split(entry['command'])
    objects = []
    for name in ('CPO core: Spin tensor', 'CPO', 'Utilities::read_and_distribute_file_content'):
        path = source / ('crystal_preferred_orientation.cc' if name.startswith('CPO') else 'first.cc')
        cpp = output/f'case{len(objects)}.cc'
        cpp.write_text(adjusted_case(path, name))
        obj = cpp.with_suffix('.o')
        cmd = compiler.copy()
        cmd[cmd.index(entry['file'])] = str(cpp)
        cmd[cmd.index('-o')+1] = str(obj)
        cmd.insert(1, '-I'+str(source))
        subprocess.run(cmd, cwd=entry['directory'], check=True)
        objects.append(obj)
    library = output/'fixtures.so'
    subprocess.run([compiler[0], '-shared', *objects, '-o', library], check=True)
    return library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('revision_directory', type=Path)
    parser.add_argument('--mpiexec', required=True)
    parser.add_argument('--fixture', type=Path, help='Use the previously built test-only DSO')
    args = parser.parse_args()
    side = args.revision_directory.resolve()
    destination = side/'unit-2-full'
    destination.mkdir(exist_ok=False)
    if args.fixture:
        library = args.fixture.resolve(strict=True)
    else:
        entry = json.loads((side/'midpoint/compile_commands.json').read_text())[0]
        library = build_fixture(args.repository.resolve()/'unit_tests', entry, destination)
    exclude_originals = '~"CPO core: Spin tensor"~"CPO"~"Utilities::read_and_distribute_file_content"'
    log = side/'unit-2-full.log'
    with log.open('w') as f:
        subprocess.run([args.mpiexec, '-np', '2', 'env', f'LD_PRELOAD={library}', side/'prefix/bin/aspect-release',
                        '--test', exclude_originals], cwd=destination, stdout=f, stderr=subprocess.STDOUT, check=True)
    assert log.read_text().count('3461 assertions in 86 test cases') == 2


if __name__ == '__main__':
    main()
