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

  namespace
  {
    // The formulation retains the trial fields and their residual or working set.
    struct Trial
    {
      double fraction, merit;
      bool converged;
    };

    std::optional<Trial> line_search(const Equations &equations,
                                     const Search     search,
                                     const double     current_merit,
                                     unsigned int    &backtracks)
    {
      double fraction = 1.;
      for (unsigned int halvings = 0; ; ++halvings)
        {
          if (const auto residual = equations.evaluate_trial(fraction))
            {
              const double merit = residual->merit();
              const double threshold = (1. - 1.e-4 * fraction) * current_merit;
              const bool decreases = search.inclusive_decrease ? merit <= threshold : merit < threshold;
              const bool converged = residual->converged();
              if (converged || (std::isfinite(merit) && decreases))
                return Trial {fraction, merit, converged};
            }

          if (halvings == search.max_halvings)
            return std::nullopt;
          fraction *= .5;
          ++backtracks;
        }
    }
  }

  unsigned int iterate(const unsigned int max_corrections,
                       const Search       search,
                       const Equations   &equations,
                       unsigned int      &backtracks)
  {
    Assert(search.max_directions == 1 || equations.save_best_trial, ExcInternalError());
    for (unsigned int corrections = 0; ; ++corrections)
      {
        const bool can_correct = corrections < max_corrections;
        const Residual current = equations.evaluate_current(corrections, can_correct);
        if (current.converged())
          return corrections;
        AssertThrow(can_correct, ExcNonlinearSolverNoConvergence());

        const double current_merit = current.merit();
        std::optional<double> best_merit;
        for (unsigned int index = 0; index < search.max_directions; ++index)
          {
            if (!equations.compute_direction(index))
              continue;
            const auto trial = line_search(equations, search, current_merit, backtracks);
            if (!trial)
              continue;

            if (!best_merit || trial->converged || trial->merit < *best_merit)
              {
                if (equations.save_best_trial)
                  equations.save_best_trial();
                best_merit = trial->merit;
              }
            // Compare an alternative after a qualifying step only if the
            // correction needed more than one halving and has yet to converge.
            if (trial->converged || trial->fraction >= .5)
              break;
          }

        AssertThrow(best_merit, ExcNonlinearSolverNoConvergence());
        equations.install_next_iterate();
      }
  }
}
