/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#ifndef _aspect_simulator_solver_fault_section_balance_h
#define _aspect_simulator_solver_fault_section_balance_h

#include <aspect/simulator/solver/fault_stokes_coupling.h>

namespace aspect
{
  /**
   * Linearization on one boundary-spanning trace at fixed accepted stress,
   * age, phase, geometry and timestep. Residual and section coefficients
   * are replicated by material vertex ID. The bulk couplings are stored
   * only on ranks owning cells in the normal support.
   */
  template <int dim>
  class FaultStokesCoupling<dim>::SectionLinearization
  {
    public:
      std::vector<double> residual, scale; ///< Driving minus resistance, and traction scale (Pa m).
      std::vector<bool> active; ///< Vertices at minimum speed with nonpositive driving residual.
      /** Maximum absolute free-row residual divided by the local traction scale. */
      double norm() const;
      /** K dV, the negative derivative of the unconstrained force balance. Local. */
      std::vector<double> rate_tangent(const std::vector<double> &rate_direction) const;
      /** Invert K on the free section rows. Prescribed speeds and active
       * lower bounds have zero correction. Local. */
      std::vector<double> solve_rates(std::vector<double> rhs) const;
      /** Apply the section derivative G to a ghosted, physically constrained
       * bulk increment (m/s, Pa). Includes the normal-traction filter. Collective. */
      std::vector<double> bulk_to_fault(const LinearAlgebra::BlockVector &physical_direction) const;
      /** Add B dV, the derivative of the assembled Stokes RHS (positive slip
       * work), to an owned two-block Stokes vector. Collective. */
      void add_slip_rhs(const std::vector<double> &rate_direction,
                        LinearAlgebra::BlockVector &rhs) const;

    private:
      friend class FaultStokesCoupling<dim>;
      explicit SectionLinearization(const FaultStokesCoupling<dim> &coupling) : coupling(coupling) {}
      bool rate_correction_is_fixed(unsigned int vertex) const;
      const FaultStokesCoupling<dim> &coupling;
      struct CellBlock
      {
        std::vector<types::global_dof_index> dofs;
        std::vector<unsigned int> vertices;
        // Local columns are physical velocity and pressure DoFs. Rows are
        // supported material vertices. load is B transposed before scatter.
        FullMatrix<double> shear, normal, load;
      };
      std::vector<CellBlock> cells;
      std::vector<double> diagonal, upper, free_diagonal, free_upper;
      std::vector<double> filter_diagonal, filter_upper;
      std::vector<double> friction_mass_diagonal, friction_mass_upper;
  };
}

#endif
