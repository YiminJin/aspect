/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_phase_field_fault_stress_fields_h
#define _aspect_material_model_phase_field_fault_stress_fields_h

#include <aspect/simulator_access.h>

namespace aspect::MaterialModel
{
  /**
   * Write provisional in-plane stress (xx, yy, xy in Pa) to the caller's
   * private DG fields. ASPECT decides on acceptance later. Each locally
   * owned cell supplies symmetric coefficients in scalar base-element order.
   * The caller owns the projection and its measure. All ranks take part in the
   * three insert compressions, including ranks without a contributing cell.
   */
  template <int dim, typename CellCoefficients>
  void write_fault_stress_fields(const SimulatorAccess<dim>       &sim,
                                 const std::array<unsigned int,3> &fields,
                                 LinearAlgebra::BlockVector       &destination,
                                 const CellCoefficients           &cell_coefficients)
  {
    const auto &intro = sim.introspection();
    const auto &fe = sim.get_fe();
    const auto coefficients_per_cell = fe.base_element(intro.base_elements.compositional_fields[fields[0]]).n_dofs_per_cell();
    std::array<LinearAlgebra::Vector,3> owned;
    std::array<std::vector<unsigned int>,3> local_indices;
    for (unsigned int c=0; c<fields.size(); ++c)
      {
        const auto block = intro.block_indices.compositional_fields[fields[c]];
        owned[c].reinit(destination.block(block).locally_owned_elements(), sim.get_mpi_communicator());
        for (unsigned int j=0; j<coefficients_per_cell; ++j)
          local_indices[c].push_back(fe.component_to_system_index(intro.component_indices.compositional_fields[fields[c]],j));
      }
    constexpr unsigned int tensor_indices[3][2] = {{0,0}, {1,1}, {0,1}};
    std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto &coefficients = cell_coefficients(cell);
          AssertDimension(coefficients.size(), coefficients_per_cell);
          cell->get_dof_indices(indices);
          for (unsigned int c=0; c<fields.size(); ++c)
            {
              const auto block = intro.block_indices.compositional_fields[fields[c]];
              const auto offset = destination.get_block_indices().block_start(block);
              for (unsigned int j=0; j<coefficients_per_cell; ++j)
                owned[c][indices[local_indices[c][j]]-offset] = coefficients[j][tensor_indices[c][0]][tensor_indices[c][1]];
            }
        }
    for (unsigned int c=0; c<fields.size(); ++c)
      {
        owned[c].compress(VectorOperation::insert);
        destination.block(intro.block_indices.compositional_fields[fields[c]]) = owned[c];
      }
  }
}

#endif
