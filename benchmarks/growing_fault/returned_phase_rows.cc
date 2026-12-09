/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator_signals.h>

namespace aspect::Postprocess
{
  namespace
  {
    void write_returned_phase_rows(const SimulatorAccess<2> &sim)
    {
      const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model()).strip_history();
      const auto &solution = sim.get_solution();
      GrowingFault::FaultStageSystem op(sim,material,solution);
      op.freeze_direction_neighborhood();
      const auto &sections = *material.staged_sections();
      for (unsigned int k=0; k<sections.size(); ++k)
        op.angles[k] = sections[k].angle;

      auto stage = op.initial;
      for (const auto i : op.owned)
        {
          if (i < op.nv)
            stage[i] = op.h*solution.block(0)[i];
          else if (i < op.phase_begin)
            stage[i] = solution.block(1)[i-op.nv]/op.G;
          else
            stage[i] = .5*(op.lower[i]+solution.block(op.phase_block)[i-op.phase_begin]);
        }
      stage.update_ghost_values();
      const auto physical = op.assemble_stage(stage, GrowingFault::FaultStageSystem::EvaluationMode::residual);
      const auto fixed = op.prescribed_newton_increments(stage,physical.residual);
      const auto &fe = sim.get_fe();
      const auto comp = sim.introspection().component_indices.compositional_fields[op.field];
      const auto rank = Utilities::MPI::this_mpi_process(op.comm);
      std::ofstream out(sim.get_output_directory()+"phase-rows-"+Utilities::int_to_string(sim.get_timestep_number(),4)
                        +"-r"+std::to_string(rank)+".csv");
      out << "cell,local,x0,y0,x1,y1,parent,stage,endpoint,mass_m2,residual_J_m,status\n" << std::setprecision(17);
      std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(indices);
            const auto box = cell->bounding_box().get_boundary_points();
            for (unsigned int j=0; j<9; ++j)
              {
                const auto dof = indices[fe.component_to_system_index(comp,j)]-op.solution_phase_begin;
                const auto i = op.phase_begin+dof;
                const auto status = fixed.count(i)==0 ? 0 : (stage[i]-physical.residual[i]/op.mass[i]<=op.lower[i] ? -1 : 1);
                out << cell->id() << ',' << j << ',' << box.first[0] << ',' << box.first[1] << ','
                    << box.second[0] << ',' << box.second[1] << ',' << op.lower[i] << ',' << stage[i] << ','
                    << solution.block(op.phase_block)[dof] << ',' << op.mass[i] << ',' << op.Kf*physical.residual[i]
                    << ',' << status << '\n';
              }
          }
      out.close();
      AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(!out.fail()),op.comm),
                  ExcMessage("Could not write the returned phase rows."));
    }
  }

  /** Record physical phase reactions at the returned midpoint while the accepted
   * parent is still available. Keys identify DG coefficients across partitions. */
  template <int dim>
  class ReturnedPhaseRows : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim == 2)
          this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &)
          {
            if (this->get_timestep() > 0.)
              write_returned_phase_rows(*this);
          });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }

  };

  ASPECT_REGISTER_POSTPROCESSOR(ReturnedPhaseRows, "returned phase rows",
                                "Record original physical phase rows, bounds and reactions before publication.")
}
