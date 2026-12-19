/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_fault_newton_h
#define _aspect_simulator_solver_fault_newton_h

#include <functional>
#include <optional>

namespace aspect::FaultNewton
{
  /**
   * Two scalar tests at one set of fields. Each formulation retains its
   * signed equations for the correction and supplies just the measured
   * errors and their absolute tolerances to the iteration.
   */
  struct ConvergenceTest
  {
    struct Measure
    {
      double error, tolerance;
    };

    Measure mechanics; //!< Free bulk rows.
    Measure secondary; //!< Free section force error (mature) or projected phase gradient (cohesive).

    /** Both finite errors must satisfy their own absolute tolerances. */
    bool converged() const;
    /** Largest scaled error for comparing trials in the line search. */
    double merit() const;
  };

  /** Both formulations damp the mechanical correction. The growing fault
   * may also propose a direction from its positive phase metric. */
  struct Search
  {
    unsigned int max_halvings, max_directions;
    bool inclusive_decrease;
    /** A feasible active-set pivot can expose a new, larger free reaction.
     * In that case take a full constrained step and check all rows again. */
    bool accept_feasible_pivot=false;
  };

  /** Callbacks in execution order for a correction with fixed incoming history.
   * Each direction can require several trial evaluations before installation. */
  struct Callbacks
  {
    /** Evaluate the initial fields, forming a Jacobian if needed. */
    std::function<ConvergenceTest(bool can_correct)> evaluate_initial;
    /** Report both errors at the initial fields and after each installation.
     * The selected trial test must describe the installed fields exactly. */
    std::function<void(unsigned int corrections, const ConvergenceTest &test)> report_iteration;
    /** Form the physical correction or an eligible alternative. Return false
     * if the formulation cannot supply this direction. */
    std::function<bool(unsigned int index)> compute_direction;
    /** Start from the retained fields for every fraction. An inadmissible
     * trial returns no test and may be retried at a shorter fraction. */
    std::function<std::optional<ConvergenceTest>(double fraction)> evaluate_trial;
    /** Preserve the selected fields across further trials. A single-direction
     * search can leave them in the trial storage and omit this operation. */
    std::function<void()> save_best_trial;
    /** Make the selected fields the base of the next Newton correction. */
    std::function<void()> install_next_iterate;
  };

  /**
   * Return the number of installed corrections when both residuals converge.
   * Count each halving in backtracks, including those on unsuccessful directions.
   * The caller recovers the provisional endpoint. Only the Simulator's
   * timestep acceptance hook publishes physical history.
   */
  unsigned int iterate(unsigned int     max_corrections,
                       Search           search,
                       const Callbacks &callbacks,
                       unsigned int    &backtracks);
}

#endif
