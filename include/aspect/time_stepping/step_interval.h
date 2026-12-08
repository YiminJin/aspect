/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_time_stepping_step_interval_h
#define _aspect_time_stepping_step_interval_h

#include <aspect/simulator_access.h>

namespace aspect::TimeStepping
{
  /**
   * ASPECT's current physical attempt in seconds. The simulator clock is
   * the attempted endpoint, including after a repeat or checkpoint restore.
   * Keep its explicit duration even when adding it to a large absolute time
   * loses significant digits. The initialization solve has zero duration.
   */
  struct StepInterval
  {
    template <int dim>
    explicit StepInterval(const SimulatorAccess<dim> &sim)
      : end(sim.get_time()), duration(sim.get_timestep())
    {}

    double start() const
    {
      return end - duration;
    }

    double midpoint() const
    {
      return end - .5 * duration;
    }

    const double end, duration;
  };
}

#endif
