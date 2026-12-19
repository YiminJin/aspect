/* Additional test-only time stepping model for local refinement on restart. */
#include <aspect/simulator_access.h>
#include <aspect/time_stepping/interface.h>

#include <algorithm>
#include <fstream>

namespace aspect::TimeStepping
{
  /**
   * Request intermediate times (s) without modifying loading targets. ASPECT
   * takes the minimum with the other models, including any entry retry.
   * No state is consumed by a proposal, rejection or repeat.
   */
  template <int dim>
  class WindowPartition : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override
      {
        if (times.empty())
          {
            std::ifstream file(this->get_output_directory()+"partition.txt");
            double time;
            while (file >> time)
              {
                AssertThrow(std::isfinite(time) && time>0 && (times.empty() || time>times.back()),
                            ExcMessage("Window endpoints must increase strictly."));
                times.push_back(time);
              }
            AssertThrow(file.eof() && !times.empty(),ExcMessage("Expected window endpoint times in seconds."));
          }
        const double now=this->get_time();
        const auto next=std::upper_bound(times.begin(),times.end(),now);
        return next==times.end() ? std::numeric_limits<double>::max() : *next-now;
      }

      std::pair<Reaction,double> determine_reaction(const TimeStepInfo &) override
      {
        // A checkpoint includes the next proposal already. If it spans
        // an inserted endpoint, ask ASPECT to repeat from the same parent.
        const double start=this->get_time()-this->get_timestep();
        const auto next=std::upper_bound(times.begin(),times.end(),start);
        if (next!=times.end() && *next<this->get_time())
          {
            this->get_pcout() << "   Repeating to land on the first inserted endpoint." << std::endl;
            return {Reaction::repeat_step,*next-start};
          }
        return {Reaction::advance,std::numeric_limits<double>::max()};
      }

    private:
      std::vector<double> times;
  };

  ASPECT_REGISTER_TIME_STEPPING_MODEL(WindowPartition,"window partition",
                                      "Subdivide proposals at an ordered set of absolute times in seconds.")
}
