/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_dg_transport_h
#define _aspect_simulator_solver_dg_transport_h
#include <aspect/simulator_access.h>

namespace aspect
{
  namespace Transport
  {
    /** Physical xx, yy and xy stress in Pa at the scalar DG support points
     * of each locally owned cell, in base-element order. */
    using CellStress = std::map<CellId,std::vector<SymmetricTensor<2,2>>>;

    /** Collectively advect the three DGQ2 stress compositions with the velocity in
     * accepted, on a fixed Cartesian box, integrating hanging interfaces over
     * individual active subfaces. The stress field indices
     * are ordered xx, yy, xy. At incoming physical faces evaluate exterior
     * (same components, Pa) at the stage time in seconds. Return the candidate
     * coefficients after duration seconds without modifying accepted. If supplied,
     * advance the companion cohesive strain coefficients in the same stage halo.
     * Incoming rock has zero cohesive strain. Return the strain increment in
     * companion so a native residual survives identity transport exactly. */
    CellStress advect_stress(const SimulatorAccess<2> &sim,
                             const std::array<unsigned int,3> &fields,
                             const LinearAlgebra::BlockVector &accepted,
                             Function<2> &exterior,
                             double start_time,
                             double duration,
                             CellStress *companion = nullptr);

    /** Scalar coefficients on owned cells in base-element order. The bounded
     * route uses native quadratic Bernstein coefficients and mapped means. */
    using CellScalar = std::map<CellId,std::vector<double>>;

    /** Physical boundary value at an incoming face point and stage time (s). */
    template <int dim>
    using ScalarInflow = std::function<double(types::boundary_id,const Point<dim>&,double)>;

    /** Collectively advance one composition from the old solution using its
     * velocity throughout the attempted timestep. The bounded path limits the
     * Bernstein phase at entry and after each stage. Signed tracers use nodal
     * coefficients. Both paths return the trial field on locally owned cells. */
    template <int dim>
    CellScalar advect_scalar(const SimulatorAccess<dim> &sim,
                             unsigned int                field,
                             const ScalarInflow<dim>    &inflow,
                             bool                        bounded_bernstein);
  }
}
#endif
