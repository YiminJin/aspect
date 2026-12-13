/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_fault_stage_krylov_h
#define _aspect_simulator_solver_fault_stage_krylov_h

#include <aspect/simulator/solver/phase_field_fault_assembly.h>

namespace aspect::GrowingFault
{
  namespace internal
  {
    struct CondensedFaultStageOperator;
  }

  /**
   * Distributed linearization at one growing-fault midpoint iterate.
   * Eliminate the increment of each converged border resistance from the
   * bordered tangent, retaining the two independent bulk/border derivatives.
   * The physical rows use the stage units and numbering of CohesiveFaultSystem.
   * All operations are collective on the simulator communicator.
   */
  class FaultStageKrylov
  {
    public:
      FaultStageKrylov(const CohesiveFaultSystem             &system,
                       const CohesiveFaultSystem::Evaluation &evaluation);
      ~FaultStageKrylov();

      /** Apply the condensed physical tangent before imposing the correction
       * constraints. The input and result include locally relevant ghosts. */
      CohesiveFaultSystem::MidpointVector apply(const CohesiveFaultSystem::MidpointVector &direction) const;

      /** Solve on the free rows for the supplied increments on locally owned
       * independent rows. Include all wall and pressure datum increments.
       * Return the physical correction with hanging coefficients reconstructed.
       * When requested, reaction receives the unmasked residual r + (A-BC)d
       * on the independent rows, with locally relevant ghosts. */
      CohesiveFaultSystem::MidpointVector solve_prescribed_rows(
        const std::map<CohesiveFaultSystem::Index,double> &prescribed_increments,
        CohesiveFaultSystem::MidpointVector               *reaction = nullptr) const;

    private:
      std::unique_ptr<internal::CondensedFaultStageOperator> op;
  };
}

#endif
