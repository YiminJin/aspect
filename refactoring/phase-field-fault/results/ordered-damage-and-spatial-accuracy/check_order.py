"""Run the coupled parcel control and an independent nonzero boundary-flux check."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'shared-midpoint-transport'))
from parcel_checks import accepted_phase, main as parcel_suite
from translation import run as write_flux_input
from band import run as write_band_input


def main(a):
    a.work.mkdir(parents=True)
    options=dict(aspect=a.exe,checks=a.growing,probe=a.parcel,input_only=True,cells=16)
    flux=a.work/'flux-input'
    fixed=a.work/'frozen-input'
    grown=a.work/'grown-input'
    write_flux_input(SimpleNamespace(**options,work=flux,solver='distributed Krylov',gradient=0.))
    write_band_input(SimpleNamespace(**options,work=fixed,evolving=None))
    write_band_input(SimpleNamespace(**options,work=grown,evolving=fixed/'output'))
    p=flux/'case.prm'
    s=p.read_text().replace(str(a.parcel),f'{a.parcel}, {a.flux_plugin}')
    p.write_text(s.replace('phase field fault history, loaded translating parcel','phase field fault history, loaded translating parcel, ordered damage flux'))
    parcel_suite(SimpleNamespace(**vars(a),frozen=flux,band=fixed,evolving=grown))
    for n in (1,2):
        log=(a.work/f'flux-{n}/log').read_text()
        print(n,next(line for line in log.splitlines() if 'Ordered damage flux:' in line))
        frozen=accepted_phase(a.work/f'frozen-band-{n}/output')
        end=accepted_phase(a.work/f'growing-band-{n}/output')
        index=np.flatnonzero((end['cell']=='122_0:')&(end['local']==5)).item()
        production=end['value']-frozen['value']
        print(n,'formerly failing coefficient',frozen['value'][index],end['value'][index],
              'integrated production (m^2)',2*np.mean(production))
        assert min(production)>=-1e-13 and max(production)>1e-3


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('exe','mpi','growing','parcel','receivers','flux_plugin','work'):
        p.add_argument(key,type=lambda v:Path(v).resolve())
    main(p.parse_args())
