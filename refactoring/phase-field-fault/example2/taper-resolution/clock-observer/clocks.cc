#include <aspect/simulator_access.h>
#include <aspect/time_stepping/interface.h>

#include <fstream>

namespace aspect::TimeStepping
{
  template <int dim>
  class ArchivedGraniteClock : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override
      {
        if (duration.empty())
          {
            std::ifstream input("../coarse-clocks.txt");
            unsigned int step;
            double time, dt;
            while (input >> step >> time >> dt)
              {
                AssertThrow(step == duration.size()+1 && dt > 0, ExcMessage("Invalid granite clock."));
                duration.push_back(dt);
                endpoint.push_back(time);
              }
            AssertThrow(duration.size() == 3318, ExcMessage("Incomplete granite clock archive."));
          }
        const unsigned int n = this->get_timestep_number();
        if (n > 0)
          AssertThrow(n <= endpoint.size() && std::abs(this->get_time()-endpoint[n-1]) < 1e-13,
                      ExcMessage("Replay departed from the accepted granite clocks at step " + std::to_string(n)));
        if (n == duration.size())
          return duration.back();
        // Apply the original duration when it rounds to the archived endpoint.
        // Across an original retry the two different floating-point addition
        // paths can differ by one ulp. Target the archived endpoint in that case.
        return this->get_time()+duration[n] == endpoint[n] ? duration[n] : endpoint[n]-this->get_time();
      }

    private:
      std::vector<double> endpoint, duration;
  };

  ASPECT_REGISTER_TIME_STEPPING_MODEL(ArchivedGraniteClock,"archived granite clock",
                                      "Use published granite endpoints for the private diagnostic replay.")
}
