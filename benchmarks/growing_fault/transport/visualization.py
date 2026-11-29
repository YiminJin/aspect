"""Compare each DGQ2 patch of the growing output to accepted FE and native stress."""
import json

import numpy as np

from cartesian import basis
from check import table


def check_visualization(output):
    from vtkmodules.vtkIOXML import vtkXMLPUnstructuredGridReader

    native = table(output, 'points-0001-r*.csv', ('cell', 'q'))
    coefficients = table(output, 'fields-0001-r*.csv', ('cell', 'component', 'local'))
    names = json.loads((output/'parameters.json').read_text())['Compositional fields']['Names of fields']['value']
    names = [name.strip() for name in names.split(',')]
    cell_id = {int(row['x']): key[0] for key, row in native.items()}
    reader = vtkXMLPUnstructuredGridReader()
    reader.SetFileName(str(output/'solution/solution-00001.pvtu'))
    reader.Update()
    mesh = reader.GetOutput()
    if mesh.GetNumberOfCells() != 8 or mesh.GetNumberOfPoints() != 18:
        raise ValueError('Expected two separate quadratically sampled DG cells')
    for component in ('xx', 'yy', 'xy'):
        name = 'stress_' + component
        array = mesh.GetPointData().GetArray(name)
        if array is None or array.GetDataTypeAsString() != 'float':
            raise ValueError(f'Missing expected Float32 composition {name}')
        component_number = str(4+names.index(name))
        observed = {}
        for piece in range(mesh.GetNumberOfCells()):
            quad = mesh.GetCell(piece)
            slab = int((quad.GetBounds()[0]+quad.GetBounds()[1])/2)
            for j in range(quad.GetNumberOfPoints()):
                index = quad.GetPointId(j)
                x, y, _ = mesh.GetPoint(index)
                ix, iy = round(2*(x-slab)), round(2*y)
                key = (cell_id[slab], component_number, str(3*iy+ix))
                observed[key] = array.GetTuple1(index)
        expected = {key: row['value'] for key,row in coefficients.items() if key[1] == component_number}
        if observed.keys() != expected.keys():
            raise ValueError(f'Incomplete DG patch for {name}')
        for key, value in expected.items():
            if observed[key] != np.float32(value):
                raise ValueError(f'{key} {name} VTU={observed[key]} Pa, accepted={value} Pa')
        native_error = 0.
        for slab, cell in cell_id.items():
            points = [r for key,r in native.items() if key[0] == cell]
            xy = np.array([[r['x']-slab, r['y']] for r in points])
            shape = basis(*xy.T)[0]
            patch = [expected[(cell,component_number,str(ix+3*iy))] for ix in range(3) for iy in range(3)]
            error = np.max(abs(shape@patch - [r['tau'+component] for r in points]))
            if not error < 1e-10:
                raise ValueError(f'{cell} {name} native representation differs by {error} Pa')
            native_error = max(native_error, error)
        vtu_error = max(abs(observed[k]-v) for k,v in expected.items())
        print(f'{name}: 18 support values, native error {native_error:.4g} Pa, '
              f'VTU rounding {vtu_error:.4g} Pa')


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    check_visualization(parser.parse_args().output)
