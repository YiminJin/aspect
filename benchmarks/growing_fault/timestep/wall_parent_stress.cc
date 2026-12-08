/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/strip_material_history.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_access.h>
#include <aspect/simulator_signals.h>

namespace aspect::Postprocess
{
  /** Record the incoming parcel stress after transport and before mechanics.
   * Repeats replace the attempted step's shard. Its clock and duration
   * identify the parent used in the final wall-work check. */
  template <int dim>
  class WallParentStress : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim == 2)
          this->get_signals().post_advection_solver.connect([](const SimulatorAccess<2> &sim,
                                                               const bool temperature,
                                                               const unsigned int field,
                                                               const SolverControl &)
          {
            if (temperature || sim.get_timestep() == 0. || field != sim.introspection().compositional_index_for_name("stress_xx"))
              return;
            const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model()).strip_history();
            const auto rank = Utilities::MPI::this_mpi_process(sim.get_mpi_communicator());
            const std::string file = sim.get_output_directory() + "wall-parent-" + Utilities::int_to_string(sim.get_timestep_number(),4)
                                     + "-r" + std::to_string(rank) + ".csv";
            std::ofstream out(file);
            out << std::setprecision(17) << "cell,q,time,dt,tauxx,tauyy,tauzz,tauxy\n";
            for (const auto &[id, cell] : material.sections().cells)
              {
                const auto &incoming = material.transported_parent(id);
                for (unsigned int q = 0; q < incoming.size(); ++q)
                  {
                    const auto &stress = incoming[q].stress;
                    out << id << ',' << q << ',' << sim.get_time() << ',' << sim.get_timestep()
                        << ',' << stress[0][0] << ',' << stress[1][1] << ',' << stress[2][2] << ',' << stress[0][1] << '\n';
                  }
              }
            out.close();
            AssertThrow(!Utilities::MPI::max(static_cast<unsigned int>(out.fail()), sim.get_mpi_communicator()),
                        ExcMessage("Could not write transported wall-work stress."));
          });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(WallParentStress,"wall work transported stress",
                                "Export the tension-positive incoming stress (Pa) at the growing material's native quadrature.")
}
