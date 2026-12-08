"""Report accepted seed clocks, linear effort, and independent native-to-section work."""
import argparse
import re
from pathlib import Path

import numpy as np


def read(path):
    return np.genfromtxt(path, delimiter=',', names=True, encoding='utf-8', dtype=None, ndmin=1)


def points(output, step):
    rows = np.concatenate([read(p) for p in sorted(output.glob(f'points-{step:04}-r*.csv'))])
    return np.sort(rows, order=['cell','q'])


def measure(case):
    output = case/'output'
    log = (case/'log').read_text()
    clocks = re.split(r'^\*\*\* Timestep ', log, flags=re.M)[1:]
    steps = [int(chunk.partition(':')[0]) for chunk in clocks]
    if steps != list(range(4)):
        raise ValueError(f'{case} unexpected attempts {steps}')
    old = points(output, 0)
    for step in (1,2,3):
        new = points(output, step)
        np.testing.assert_array_equal(new[['cell','q','section','weight']], old[['cell','q','section','weight']])
        incoming = np.abs(old['Axy']).max()
        if step>1 and incoming == 0.:
            raise ValueError(f'{case} missing incoming shear at step {step}')
        book = read(output/f'balance-{step:04}.csv')[0]
        sections = read(output/f'sections-{step:04}.csv')
        dt = .005
        np.testing.assert_allclose(book['time'], step*dt, atol=1e-15, rtol=0.)
        shear = new['signed_shear']-old['signed_shear']
        k = new['section']
        native_rates = np.bincount(k, weights=new['weight']*shear)/(sections['ds']*dt)
        native_work = new['weight'] @ (sections['force'][k]*shear)
        strip_work = dt * sections['ds'] @ (sections['V']*sections['force'])
        np.testing.assert_allclose(native_rates, sections['V'], rtol=1e-7, atol=1e-11)
        np.testing.assert_allclose([native_work, strip_work], book['Df'], rtol=1e-6, atol=1e-11)
        calls = re.findall(r'Growing (?:UMFPACK factorizations|FGMRES iterations) (\d+), prescribed solves (\d+)',clocks[step])
        effort, solves = np.array(calls, dtype=int).sum(axis=0)
        print(f'{case.name},{step},{book["iterations"]},{solves},{effort},{book["mechanical_residual"]:.5g},'
              f'{book["phase_KKT"]:.5g},{incoming:.8g},{np.abs(native_rates-sections["V"]).max():.6g},'
              f'{book["Df"]:.12g},{native_work-strip_work:+.6g}')
        old = new


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='+', type=Path)
    args = parser.parse_args()
    print('case,step,Newton_iterations,prescribed_solves,factors_or_Krylov_iterations,mechanical_residual,'
          'projected_phase_residual,max_incoming_abs_Axy,max_rate_error_m_s,friction_work_J_m,native_minus_section_J_m')
    for case in args.directory:
        measure(case)
