/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_fault_coupling_krylov_h
#define _aspect_simulator_solver_fault_coupling_krylov_h

#include <aspect/simulator/solver/fault_coupling_system.h>

namespace aspect::GrowingFault
{
  namespace internal
  {
    struct CondensedMidpointOperator;
  }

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

      /** Solve on the free rows for the supplied increments on locally owned
       * independent rows. Include all wall and pressure datum increments.
       * Return the physical correction with hanging coefficients reconstructed.
       * When requested, reaction receives the unmasked residual r + (A-BC)d
       * on the independent rows, with locally relevant ghosts. */
      MidpointSystem::StageVector solve_prescribed_rows(
        const std::map<MidpointSystem::Index,double> &prescribed_increments,
        MidpointSystem::StageVector                  *reaction = nullptr) const;

    private:
      std::unique_ptr<internal::CondensedMidpointOperator> op;
  };
}

#endif
