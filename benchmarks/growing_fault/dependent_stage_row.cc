/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_access.h>
#include <aspect/simulator_signals.h>
#include <deal.II/dofs/dof_tools.h>

namespace aspect::Postprocess
{
  /** Try to impose a datum directly on a hanging Q1 pressure slave. */
  template <int dim>
  class DependentStageDatum : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        this->get_signals().post_constraints_creation_at_time.connect(
          [](const SimulatorAccess<dim> &sim, const double time, AffineConstraints<double> &stage)
        {
          if (time == sim.get_time())
            return;
          const auto &blocks = sim.introspection().index_sets.system_partitioning;
          for (const auto i : DoFTools::extract_hanging_node_dofs(sim.get_dof_handler()))
            if (i >= blocks[0].size() && i < blocks[0].size() + blocks[1].size() && stage.can_store_line(i))
              {
                stage.set_inhomogeneity(i, stage.get_inhomogeneity(i) + 1.);
                break;
              }
        });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(DependentStageDatum, "test dependent stage datum",
                                "Attempt to overwrite a hanging pressure constraint at an explicit stage.")
}
