#include <aspect/time_stepping/interface.h>
#include <aspect/simulator_access.h>

namespace aspect::TimeStepping
{
  template <int dim>
  class RejectGraniteTrial : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override { return std::numeric_limits<double>::max(); }
      std::pair<Reaction,double> determine_reaction(const TimeStepInfo &info) override
      {
        if (this->get_timestep_number()==2569 && !rejected)
          {
            rejected=true;
            return {Reaction::repeat_step,.5*this->get_timestep()};
          }
        return Interface<dim>::determine_reaction(info);
      }
    private:
      bool rejected=false;
  };
  ASPECT_REGISTER_TIME_STEPPING_MODEL(RejectGraniteTrial,"reject granite trial","Reject one converged candidate in the private qualification.")
}
