// Only the private Simulator build includes this additional solve hook.
#pragma once
#include <aspect/global.h>
#include <deal.II/lac/solver_control.h>

namespace aspect::Inclined
{
  struct MechanicalStep
  {
    virtual ~MechanicalStep() = default;
    virtual SolverControl solve(LinearAlgebra::BlockVector &solution) = 0;
  };
}
