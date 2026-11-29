"""Measure BP3 transport-on minus transport-off fields at contacts and the actual RSF knots."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'benchmarks/bp3_qd_thrust'))
from check_historical import profile
from native_frames import frames, read

HISTORY = ('rate_m_s', 'age_s', 'slip_m', 'shear_Pa', 'raw_compression_Pa', 'friction_compression_Pa')
STRESS = ('fault_tau_xx', 'fault_tau_yy', 'fault_tau_xy')


def cell_nodes(patches, fields):
    """Reassemble each owned DGQ2 trace from its four published visualization patches."""
    xmin, ymin = patches[:, :2].min(axis=0)
    width = 2*(patches[:, 2]-patches[:, 0])
    parent = np.column_stack((xmin+width*np.floor((patches[:, 0]-xmin)/width),
                              ymin+width*np.floor((patches[:, 1]-ymin)/width), width))
    cells, group = np.unique(parent, axis=0, return_inverse=True)
    np.testing.assert_array_equal(np.bincount(group), np.full(len(cells), 4))
    result = {}
    for name in ('velocity', *STRESS):
        data = fields[name].reshape(len(patches), 4, -1)
        nodes = np.empty((len(cells), 3, 3, data.shape[-1]))
        for q, (x, y) in enumerate(((0,1), (2,1), (2,3), (0,3))):
            i = np.rint(2*(patches[:, x]-parent[:, 0])/width).astype(int)
            j = np.rint(2*(patches[:, y]-parent[:, 1])/width).astype(int)
            nodes[group, j, i] = data[:, q]
        result[name] = nodes
    return cells, result


def basis(x):
    return np.array([(1-x)*(1-2*x), 4*x*(1-x), x*(2*x-1)])


def station_traces(cells, nodes, x, y):
    inside = ((cells[:, 0] <= x) & (x <= cells[:, 0]+cells[:, 2]) &
              (cells[:, 1] <= y) & (y <= cells[:, 1]+cells[:, 2]))
    traces = []
    for i in np.flatnonzero(inside):
        x0, y0, h = cells[i]
        vals = {f: (basis((y-y0)/h) @ nodes[f][i, :, :, 0] @ basis((x-x0)/h)) for f in STRESS}
        traces.append((x0, y0, vals))
    if not traces:
        raise ValueError(f"No native stress trace at ({x}, {y})")
    return traces


def inflow_faces(cells, nodes, profiles):
    """Use Q8 boundary abscissae and the accepted Q2 velocity for the following attempt."""
    minimum = cells[:,:2].min(axis=0)
    maximum = (cells[:,:2]+cells[:,2:3]).max(axis=0)
    gauss = (np.polynomial.legendre.leggauss(8)[0]+1)/2
    rows = []
    for face, axis, sign in (('left', 0, -1), ('right', 0, 1), ('bottom', 1, -1), ('top', 1, 1)):
        on = (cells[:,axis] == minimum[axis] if sign < 0 else cells[:,axis]+cells[:,2] == maximum[axis])
        indices = np.flatnonzero(on)
        side = 0 if sign < 0 else -1
        # Each edge has three velocity support points in increasing tangential coordinate.
        edge = nodes['velocity'][indices]
        trace = (edge[:, :, side, axis] if axis == 0 else edge[:, side, :, axis])
        un = sign * (trace @ basis(gauss))
        coordinate = cells[indices, 1-axis, None] + cells[indices, 2, None]*gauss
        incoming = un < 0
        row = dict(face=face, samples=un.size, incoming=int(incoming.sum()), minimum_un_m_s=un.min(),
                   closest_incoming_x_m='', contact_offset_m='', contact_un_m_s='')
        if face in ('top', 'bottom'):
            contact = profiles['x_m'][0 if face == 'top' else -1]
            index = np.unravel_index(np.argmin(np.where(incoming, abs(coordinate-contact), np.inf)), un.shape)
            if not incoming[index]:
                raise ValueError(f"No incoming rock on {face} boundary")
            row.update(closest_incoming_x_m=coordinate[index], contact_offset_m=coordinate[index]-contact,
                       contact_un_m_s=un[index])
        rows.append(row)
    return rows


def write(path, records):
    with path.open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def audit(old, new, destination):
    destination.mkdir()
    parameters = json.loads((new/'parameters.json').read_text())
    material = parameters['Material model']['Phase field fault']
    if ([float(x) for x in material['Exterior parent stress']['Function expression']['value'].split(';')] != [0., 0., 0.]
        or float(material['Background compression']['value']) != 5.e7
        or float(material['Background shear traction']['value']) != 26546122.365133367):
        raise ValueError('Expected zero exterior perturbations and the historical background loading')
    before = sorted(old.glob('fault-profile-*.txt'))
    after = sorted(new.glob('fault-profile-*.txt'))
    if not before or [p.name for p in before] != [p.name for p in after]:
        raise ValueError('Accepted frame numbers disagree')
    fa, fb = frames(old), frames(new)
    if len(fa) != len(before) or len(fb) != len(after):
        raise ValueError('Missing dense native frames')
    summaries, profiles, traces, inflow = [], [], [], []
    for step, (old_path, new_path, old_vtu, new_vtu) in enumerate(zip(before, after, fa.values(), fb.values())):
        ta, a = profile(old_path)
        tb, b = profile(new_path)
        np.testing.assert_array_equal(a['id'], b['id'])
        np.testing.assert_array_equal(a['s_m'], b['s_m'])
        if abs(ta-tb) > 1e-6:
            raise ValueError(f'Unmatched physical clocks at step {step}: {ta:.17g}, {tb:.17g}')
        ka, va, _ = read(old_vtu)
        kb, vb, _ = read(new_vtu)
        np.testing.assert_array_equal(ka, kb)
        cells, old_nodes = cell_nodes(ka, va)
        _, new_nodes = cell_nodes(kb, vb)
        summary = dict(step=step, off_time_s=ta, on_time_s=tb, cells=len(cells), labels=len(a))
        for key in HISTORY:
            summary['max_diff_'+key] = abs(b[key]-a[key]).max()
        for key in ('p', *STRESS):
            summary['max_diff_'+key+'_Pa'] = abs(vb[key]-va[key]).max()
        summaries.append(summary)
        for i in range(len(a)):
            row = dict(step=step, time_s=tb, id=i, station_m=b['s_m'][i])
            for key in HISTORY:
                row['off_'+key], row['on_'+key] = a[key][i], b[key][i]
            profiles.append(row)
        stations = [0., b['s_m'][-1]]
        if b['s_m'][-1] >= 18000:
            stations += [15000.,18000.]
        for station in sorted(stations):
            idx, = np.flatnonzero(np.isclose(b['s_m'], station, atol=1e-7, rtol=0))
            off = station_traces(cells, old_nodes, b['x_m'][idx], b['y_m'][idx])
            on = station_traces(cells, new_nodes, b['x_m'][idx], b['y_m'][idx])
            for (x0,y0,left), (_,_,right) in zip(off, on, strict=True):
                row = dict(step=step, time_s=tb, station_m=station, id=idx, cell_xmin_m=x0, cell_ymin_m=y0)
                for key in STRESS:
                    row['off_'+key+'_Pa'], row['on_'+key+'_Pa'] = left[key], right[key]
                for key in ('shear_Pa', 'raw_compression_Pa', 'friction_compression_Pa'):
                    row['off_'+key], row['on_'+key] = a[key][idx], b[key][idx]
                traces.append(row)
        for row in inflow_faces(cells, new_nodes, b):
            inflow.append(dict(parent_step=step, parent_time_s=tb, **row, exterior_xx_Pa=0,
                               exterior_yy_Pa=0, exterior_xy_Pa=0))
    for name, data in (('steps',summaries), ('profiles',profiles), ('locations',traces), ('inflow',inflow)):
        write(destination/(name+'.csv'), data)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('old_output', 'new_output', 'new_directory'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    audit(a.old_output, a.new_output, a.new_directory)
