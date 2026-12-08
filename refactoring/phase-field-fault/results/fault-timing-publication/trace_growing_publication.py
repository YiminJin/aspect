"""Count growing material publication and each signed age update during ordinary ASPECT repeats."""
import argparse
import os
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aspect', 'lifecycle_retry_deck', 'destination'):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    work = args.destination
    work.mkdir(parents=True)
    (work/'case.prm').write_text(args.lifecycle_retry_deck.read_text() + f'\nset Output directory = {work}/output\n')
    gdb = ['set pagination off', 'set confirm off', 'set auto-solib-add off', 'set debuginfod enabled off']
    # Release build, Linux x86-64 SysV. An entry-address breakpoint also
    # works without debug line numbers. The physical strip ID is the first
    # unsigned argument after the implicit this pointer (register esi).
    for symbol, log in (
            ('_ZN6aspect12GrowingFault20StripMaterialHistoryILi2EE15accept_endpointEd', '"Accept endpoint\\n"'),
            ('_ZN6aspect12GrowingFault20StripMaterialHistoryILi2EE21publish_stress_fieldsERN6dealii16TrilinosWrappers3MPI11BlockVectorERKSt5arrayIjLm3EE', '"Publish DG fields\\n"'),
            ('_ZN6aspect13MaterialModel8Rheology16RateStateHistory11accept_rateEjdd', '"Accept strip %u\\n", $esi')):
        gdb += [f'break *{symbol}', 'commands', 'silent', f'printf {log}', 'continue', 'end']
    # The first physical Newton step supplies the live path from Simulator through
    # the growing formulation to the shared correction loop.
    gdb += ['tbreak *_ZN6aspect11FaultNewton7iterateEjNS0_6SearchERKNS0_9EquationsERj',
            'commands', 'silent', 'bt 12', 'continue', 'end']
    script = work/'count.gdb'
    script.write_text('\n'.join(gdb + ['run','quit $_exitcode','']))
    env = dict(os.environ, DEBUGINFOD_URLS='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', DEAL_II_NUM_THREADS='1')
    with (work/'trace.log').open('w') as stream:
        subprocess.run(['gdb', '-nx', '-q', '--batch', '-iex', 'maint set worker-threads 1',
                        '-x', script, '--args', args.aspect, work/'case.prm'],
                       cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=180)

    attempts = []
    for line in (work/'trace.log').read_text().splitlines():
        match = re.match(r'\*\*\* Timestep (\d+):\s+t=([\de.+-]+) seconds, dt=([\de.+-]+) seconds',line)
        if match:
            attempts.append(dict(step=int(match[1]), t=float(match[2]), dt=float(match[3]),
                                 rejected=False, promote=0, publish=0, strips=[]))
        elif line=='Accept endpoint':
            attempts[-1]['promote'] += 1
        elif line=='Publish DG fields':
            attempts[-1]['publish'] += 1
        elif line.startswith('Accept strip '):
            attempts[-1]['strips'].append(int(line.split()[-1]))
        elif line.startswith('Repeating the current time step'):
            attempts[-1]['rejected'] = True

    if [a['step'] for a in attempts] != [0,1,2,2,2,3] or [a['rejected'] for a in attempts] != [False,False,True,True,False,False]:
        raise ValueError(f'Unexpected retry sequence {attempts}')
    if attempts[3]['dt'] != attempts[4]['dt'] or attempts[2]['dt'] <= attempts[3]['dt']:
        raise ValueError('Expected one cutback and a subsequent same-duration repeat')
    for a in attempts:
        accepted = int(not a['rejected'])
        if (a['promote'], a['publish']) != (accepted, accepted):
            raise ValueError(f'Unexpected material publication {a}')
        if a['strips'] != (list(range(9)) if accepted and a['dt'] else []):
            raise ValueError(f'Unexpected strip age update {a}')
        print(f"step {a['step']}, t={a['t']} s, dt={a['dt']} s, rejected={a['rejected']}: "
              f"{a['promote']} accept_endpoint calls, {a['publish']} DG publisher entries, {len(a['strips'])} strip age updates")


if __name__ == '__main__':
    main()
