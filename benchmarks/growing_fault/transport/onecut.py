"""Recover the transported parent in a recorded nine-strip run using mapped native and DG data."""
import numpy as np

from .cartesian import advance, basis


class OnecutParcel:
    def __init__(self, cells, cell_positions, xi, area, stress_components):
        self.stress_components = stress_components
        self.area = area
        self.by_cell = {cell: np.flatnonzero(cells == cell) for cell in cell_positions}
        self.positions = cell_positions
        self.shape = {cell: basis(*xi[indices].T)[0] for cell,indices in self.by_cell.items()}

    def project(self, physical):
        result = {}
        for cell,indices in self.by_cell.items():
            shape = self.shape[cell]
            weighted = shape.T * self.area[indices]
            result[self.positions[cell]] = np.linalg.solve(weighted @ shape, weighted @ physical[indices])
        return result

    def evaluate(self, coefficients):
        sample = next(iter(coefficients.values()))
        field = np.empty((len(self.area), sample.shape[1]))
        for cell,indices in self.by_cell.items():
            field[indices] = self.shape[cell] @ coefficients[self.positions[cell]]
        return field

    def transport(self, fields, old_stress, old_strain, angles, formed, old_phi, strip, start, dt):
        """Transport the authoritative FE stress and the DG-resolved part of the native strain."""
        old = self.project(old_strain[:, [0, 1, 3]])
        velocities = {}
        parents = {}
        for cell, pos in self.positions.items():
            # The signed DGQ2 storage uses x-fast tensor indices. Velocity uses
            # the continuous element's vertices, edges and center.
            stress = np.array([[float(fields[cell, c, j]['value']) for c in self.stress_components]
                               for j in (0,3,6,1,4,7,2,5,8)])
            parents[pos] = np.column_stack([stress, old[pos]])
            velocities[pos] = np.array([[float(fields[cell,c,j]['value']) for c in (0, 1)]
                                        for j in (0,4,2,6,8,7,1,5,3)])
        native = self.evaluate(parents)
        np.testing.assert_allclose(native[:, :3], old_stress[:, [0,1,3]], atol=1e-9, rtol=1e-12)
        carried = self.evaluate(advance(parents,velocities,lambda _t, _points:np.zeros(6),.25,start,dt))
        stress = np.column_stack((carried[:,0],carried[:,1],-carried[:,0]-carried[:,1],carried[:,2]))
        delta = carried[:,3:]-native[:,3:]
        a = 2*(np.pi/6 + angles[strip])
        c,s = np.cos(a),np.sin(a)
        signed = (delta[:,1]-delta[:,0])*s + 2*delta[:,2]*c
        signed[(old_phi <= 0) | (formed[strip] == 0)] = 0.
        strain = old_strain + signed[:,None]*np.column_stack((-.5*s,.5*s,np.zeros_like(s),.5*c))
        return stress, strain
