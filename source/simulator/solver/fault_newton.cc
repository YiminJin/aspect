/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/simulator/solver/fault_newton.h>
#include <aspect/simulator.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace aspect::FaultNewton
{
  bool Residual::converged() const
  {
    return std::isfinite(mechanical) && mechanical <= mechanical_target &&
           std::isfinite(secondary) && secondary <= secondary_target;
  }

  double Residual::merit() const
  {
    if (!std::isfinite(mechanical) || !std::isfinite(secondary))
      return std::numeric_limits<double>::infinity();
    // A zero target requires exact equilibrium. Use a finite scale only
    // when ranking trials for the line search.
    const auto scale = [](const double target)
    {
      return target > 0. ? target : std::numeric_limits<double>::epsilon();
    };
    return std::max(mechanical / scale(mechanical_target), secondary / scale(secondary_target));
  }

  void iterate(const unsigned int max_corrections,
               const Search       search,
               const Equations   &equations,
               unsigned int      &backtracks)
  {
    unsigned int iteration = 0;
    while (true)
      {
        const bool can_correct = iteration < max_corrections;
        const Residual residual = equations.current(iteration, can_correct);
        if (residual.converged())
          {
            if (equations.finish(iteration))
              return;
            continue;
          }
        AssertThrow(can_correct, ExcNonlinearSolverNoConvergence());

        const double current_merit = residual.merit();
        double best_merit = current_merit;
        bool found = false, compare_direction = true;
        for (unsigned int index = 0; index < search.max_directions && compare_direction; ++index)
          {
            if (!equations.direction(index))
              continue;
            double fraction = 1.;
            for (unsigned int cut = 0; cut <= search.max_halvings; ++cut, fraction *= .5)
              {
                const auto candidate = equations.trial(fraction);
                if (candidate)
                  {
                    const double merit = candidate->merit();
                    const double threshold = (1. - 1.e-4 * fraction) * current_merit;
                    const bool decreases = search.inclusive_decrease ? merit <= threshold : merit < threshold;
                    if (candidate->converged() || (std::isfinite(merit) && decreases))
                      {
                        if (!found || candidate->converged() || merit < best_merit)
                          {
                            equations.remember();
                            found = true;
                            best_merit = merit;
                          }
                        // A heavily damped physical direction can leave growing
                        // phase rows saturated. Compare its feasible alternative.
                        compare_direction = fraction < .5 && !candidate->converged();
                        break;
                      }
                  }
                backtracks += cut < search.max_halvings;
              }
          }
        AssertThrow(found, ExcNonlinearSolverNoConvergence());
        equations.accept();
        ++iteration;
      }
  }
}
