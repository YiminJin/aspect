/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_midpoint_krylov_h
#define _aspect_midpoint_krylov_h

#include <aspect/simulator/solver/midpoint_system.h>

namespace aspect::GrowingFault
{
  /**
   * Distributed linearization at one growing-fault midpoint iterate.
   * Eliminate the increment of each converged strip resistance from the
   * bordered tangent, retaining the two independent bulk/strip derivatives.
   * The physical rows use the stage units and numbering of MidpointSystem.
   * All operations are collective on the simulator communicator.
   */
  class MidpointKrylov
  {
    public:
      MidpointKrylov(const MidpointSystem             &system,
                     const MidpointSystem::Evaluation &evaluation);
      ~MidpointKrylov();

      /** Apply the condensed physical tangent before imposing the correction
       * constraints. The input and result include locally relevant ghosts. */
      MidpointSystem::StageVector apply(const MidpointSystem::StageVector &direction) const;

      /** Solve the constrained linearized obstacle problem at stage_fields.
       * Reconstruct dependent hanging coefficients after solving for masters. */
      MidpointSystem::StageVector solve(const MidpointSystem::StageVector &stage_fields,
                                        const FreePhaseRows                  *hint,
                                        FreePhaseRows                        *free_rows) const;

    private:
      struct Impl;
      std::unique_ptr<Impl> impl;
  };
}

#endif
