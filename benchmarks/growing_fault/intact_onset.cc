/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator_signals.h>

#include <fstream>

namespace aspect::Postprocess
{
  namespace
  {
    // The 2 m by 1 m fixture has a horizontal seed ending at x=0.75 m.
    // Use four interior cells in [1.25,1.75] x [.25,.75]. All their face
    // neighbors are intact, so every SIPG flux and phase gradient vanishes.
    void sample_intact_rows(const SimulatorAccess<2> &sim)
    {
      const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model()).strip_history();
      const GrowingFault::FaultStageSystem system(sim, material, sim.get_solution());
      const auto &fe = sim.get_fe();
      const auto &components = sim.introspection().component_indices;
      const auto vx = components.velocities[0];
      const auto phase = components.compositional_fields[system.field];
      const auto &velocity_shape = fe.base_element(fe.component_to_base_index(vx).first);
      const auto &phase_shape = fe.base_element(fe.component_to_base_index(phase).first);
      std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
      const auto rank = Utilities::MPI::this_mpi_process(system.comm);
      std::ofstream out(sim.get_output_directory()+"intact-onset-r"+std::to_string(rank)+".csv");
      out << std::setprecision(17) << "cell,basis,area_m2,force_Pa,row_m2\n";

      // Prescribe interior trial displacements h*u_x=gamma*y and h*u_y=0.
      // The calibrated specimen has G=1e6 Pa, eta=1e8 Pa s, no incoming
      // stress or strain and zero dashpot impedance. Hence f=B*G*gamma.
      for (const double force :
      {
        -1010., 990., 1000., 1010.
      })
      {
        auto trial = system.initial;
        trial.zero_out_ghost_values();
        const double shear = force*(1.+system.h*1.e6/1.e8)/1.e6;
        for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(indices);
              for (unsigned int j=0; j<velocity_shape.n_dofs_per_cell(); ++j)
                {
                  const auto i = indices[fe.component_to_system_index(vx,j)];
                  if (system.owned.is_element(i) && !system.fixed.count(i))
                    trial[i] = shear*sim.get_mapping().transform_unit_to_real_cell(cell,velocity_shape.unit_support_point(j))[1];
                  const auto iy = indices[fe.component_to_system_index(components.velocities[1],j)];
                  if (system.owned.is_element(iy) && !system.fixed.count(iy))
                    trial[iy] = 0.;
                }

              if (cell->center()[0] > 1.)
                {
                  for (unsigned int j=0; j<phase_shape.n_dofs_per_cell(); ++j)
                    {
                      const auto i = indices[fe.component_to_system_index(phase,j)]-system.solution_phase_begin;
                      AssertThrow(trial.block(2)[i] == 0. && system.lower.block(2)[i] == 0.,
                                  ExcMessage("Onset specimen requires an intact phase and zero incoming obstacle."));
                    }
                  for (const auto &parent : material.transported_parent(cell->id()))
                    AssertThrow(parent.stress.norm() == 0. && parent.cohesive_strain.norm() == 0.,
                                ExcMessage("Onset specimen requires zero incoming stress and strain."));
                }
            }
        trial.update_ghost_values();
        const auto physical = system.assemble_stage(trial, GrowingFault::FaultStageSystem::EvaluationMode::residual);
        for (const auto &section : physical.roots)
          AssertThrow(section.resistance == 0., ExcMessage("Onset specimen requires zero resistance."));
        for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned() &&
              cell->center()[0] > 1.25 && cell->center()[0] < 1.75 &&
              cell->center()[1] > .25 && cell->center()[1] < .75)
            {
              cell->get_dof_indices(indices);
              for (unsigned int j=0; j<phase_shape.n_dofs_per_cell(); ++j)
                {
                  const auto i = indices[fe.component_to_system_index(phase,j)]-system.solution_phase_begin;
                  out << cell->id() << ',' << j << ',' << cell->measure() << ',' << force << ','
                      << physical.residual.block(2)[i] << '\n';
                }
            }
      }
      out.close();
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(!out.fail()),system.comm),
                  ExcMessage("Could not write the homogeneous onset rows."));
    }
  }

  template <int dim>
  class IntactOnsetRows : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim == 2)
          this->get_signals().post_advection_solver.connect(
            [this](const SimulatorAccess<2> &sim, const bool temperature, const unsigned int field, const SolverControl &)
          {
            if (!temperature && field == sim.introspection().compositional_index_for_name("stress_xx") &&
                this->get_timestep_number() == 1)
              sample_intact_rows(sim);
          });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(IntactOnsetRows, "intact onset rows",
                                "Sample the assembled lower-obstacle reaction on a homogeneously loaded intact patch.")
}
