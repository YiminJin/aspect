/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_access.h>
#include <aspect/simulator_signals.h>

namespace aspect::Postprocess
{
  /** Observe the ordinary solve notifications for one attempted physical step. */
  template <int dim>
  class FaultStepSignals : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &control)
        {
          this->get_pcout() << "Step probe completion " << this->get_timestep_number() << ' '
                            << control.last_step() << ' ' << (control.last_check() == SolverControl::success)
                            << std::endl;
        });
        this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &)
        {
          this->get_pcout() << "Step probe accepted " << this->get_timestep_number() << std::endl;
        });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {};
      }
  };

  ASPECT_REGISTER_POSTPROCESSOR(FaultStepSignals, "fault step signals",
                                "Record solve notifications for the fault solver lifecycle test.")
}
