/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/simulator/solver/fault_newton.h>
#include <aspect/simulator.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace aspect::FaultNewton
{
  bool ConvergenceTest::converged() const
  {
    return std::isfinite(mechanics.error) && mechanics.error <= mechanics.tolerance &&
           std::isfinite(secondary.error) && secondary.error <= secondary.tolerance;
  }

  double ConvergenceTest::merit() const
  {
    if (!std::isfinite(mechanics.error) || !std::isfinite(secondary.error))
      return std::numeric_limits<double>::infinity();
    // A zero target requires exact equilibrium. Use a finite scale only
    // when ranking trials for the line search.
    const auto scaled_error = [](const Measure &measure)
    {
      const double scale = measure.tolerance > 0. ? measure.tolerance : std::numeric_limits<double>::epsilon();
      return measure.error / scale;
    };
    return std::max(scaled_error(mechanics), scaled_error(secondary));
  }

  namespace
  {
    // The formulation retains the trial fields and their residual or working set.
    struct Trial
    {
      double fraction;
      ConvergenceTest test;
    };

    std::optional<Trial> line_search(const Callbacks &callbacks,
                                     const Search     search,
                                     const double     current_merit,
                                     unsigned int    &backtracks)
    {
      double fraction = 1.;
      for (unsigned int halvings = 0; ; ++halvings)
        {
          if (const auto test = callbacks.evaluate_trial(fraction))
            {
              const double merit = test->merit();
              const double threshold = (1. - 1.e-4 * fraction) * current_merit;
              const bool decreases = search.inclusive_decrease ? merit <= threshold : merit < threshold;
              if (test->converged() || (std::isfinite(merit) && (decreases || search.accept_feasible_pivot)))
                return Trial {fraction, *test};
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
                       const Callbacks   &callbacks,
                       unsigned int      &backtracks)
  {
    Assert(search.max_directions == 1 || callbacks.save_best_trial, ExcInternalError());
    // Keep the selected test with its fields. A later direction can overwrite
    // the trial storage without improving the selected correction.
    ConvergenceTest current = callbacks.evaluate_initial(max_corrections > 0);
    // Only installation completes a correction. Even the last allowed
    // correction gets a convergence check at the newly retained fields.
    for (unsigned int corrections = 0; ; ++corrections)
      {
        const bool can_correct = corrections < max_corrections;
        if (callbacks.report_iteration)
          callbacks.report_iteration(corrections,current);
        if (current.converged())
          return corrections;
        AssertThrow(can_correct, ExcNonlinearSolverNoConvergence());

        const double current_merit = current.merit();
        std::optional<ConvergenceTest> best;
        for (unsigned int index = 0; index < search.max_directions; ++index)
          {
            if (!callbacks.compute_direction(index))
              continue;
            const auto trial = line_search(callbacks, search, current_merit, backtracks);
            if (!trial)
              continue;

            if (!best || trial->test.converged() || trial->test.merit() < best->merit())
              {
                if (callbacks.save_best_trial)
                  callbacks.save_best_trial();
                best = trial->test;
              }
            // Compare an alternative after a qualifying step only if the
            // correction needed more than one halving and has yet to converge.
            if (trial->test.converged() || trial->fraction >= .5)
              break;
          }

        AssertThrow(best, ExcNonlinearSolverNoConvergence());
        callbacks.install_next_iterate();
        current = *best;
      }
  }
}
