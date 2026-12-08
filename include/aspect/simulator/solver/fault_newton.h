/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_fault_newton_h
#define _aspect_simulator_solver_fault_newton_h

#include <functional>
#include <optional>

namespace aspect::FaultNewton
{
  /**
   * The two physical residual norms and their own absolute stopping targets.
   * The second norm measures section balance for a mature fault and the
   * projected phase residual for a growing fault.
   */
  struct Residual
  {
    double mechanical, mechanical_target, secondary, secondary_target;

    bool converged() const;
    double merit() const;
  };

  /** Both formulations damp the mechanical correction. The growing fault
   * may also propose a direction from its positive phase metric. */
  struct Search
  {
    unsigned int max_halvings, max_directions;
    bool inclusive_decrease;
  };

  /** Operations of a fault formulation at a fixed physical parent. */
  struct Equations
  {
    /** Evaluate the current fields. A correction may need a Jacobian. */
    std::function<Residual(unsigned int iteration, bool can_correct)> current;
    /** Check the final physical state. Return false to reevaluate these fields. */
    std::function<bool(unsigned int iteration)> finish;
    /** Construct the physical direction (0) or its optional alternative (1). */
    std::function<bool(unsigned int index)> direction;
    /** Evaluate a fraction of this direction from the current fields. */
    std::function<std::optional<Residual>(double fraction)> trial;
    /** Save this trial while the driver compares another direction. */
    std::function<void()> remember;
    /** Install the selected trial as the new Newton iterate. */
    std::function<void()> accept;
  };

  /**
   * Solve the physical rows for one fixed parent. current() can reuse an
   * accepted trial's residual or assemble the next linearization. At apparent
   * convergence finish() can request reevaluation on changed physical planes.
   * Each trial is formed from the same current iterate. remember() retains
   * the best trial and accept() makes it the base of the next correction.
   * Physical-time publication belongs to the Simulator acceptance hook.
   */
  void iterate(const unsigned int max_corrections,
               const Search       search,
               const Equations   &equations,
               unsigned int      &backtracks);
}

#endif
