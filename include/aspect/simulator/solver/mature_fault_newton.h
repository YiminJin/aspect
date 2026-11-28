/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_mature_fault_newton_h
#define _aspect_simulator_solver_mature_fault_newton_h

#include <aspect/global.h>
#include <aspect/linear_algebra_types.h>
#include <deal.II/lac/solver_control.h>

namespace aspect
{
  template <int dim> class SimulatorAccess;
  template <int dim> class FaultStokesCoupling;

  namespace MaterialModel
  {
    template <int dim> class Interface;
  }

  namespace StokesSolver
  {
    /**
     * Return the configured mature Newton operator, or nullptr for materials
     * using another Stokes solver. Query after material parameter parsing so
     * assembler setup and timestep dispatch use the same selection.
     */
    FaultStokesCoupling<2> *mature_fault_newton_operator(MaterialModel::Interface<2> &material);

    /**
     * Solve the boundary-spanning section and bulk Stokes equations at one
     * fixed Maxwell interval. The input/output iterate is a ghosted physical
     * FE field (pressure in Pa). assemble_rhs rebuilds the ordinary Stokes load
     * for its current projected slip stress and boundary lift. Preconditioners
     * refer to the bulk Stokes system for this interval. All ranks participate.
     * Only attempt-local rates are staged here; publication follows acceptance.
     */
    SolverControl
    solve_mature_fault_newton(const SimulatorAccess<2>               &sim,
                              FaultStokesCoupling<2>                 &fault,
                              LinearAlgebra::BlockVector             &iterate,
                              const LinearAlgebra::BlockVector       &assembled_rhs,
                              const LinearAlgebra::PreconditionAMG   &velocity_amg,
                              const LinearAlgebra::PreconditionBase  &pressure_preconditioner,
                              const double                           pressure_adjustment,
                              const std::function<void()>            &assemble_rhs,
                              unsigned int                           &iteration);
  }
}
#endif
