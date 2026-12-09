/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_dg_transport_h
#define _aspect_simulator_solver_dg_transport_h
#include <aspect/simulator_access.h>
#include <optional>

namespace aspect
{
  namespace Transport
  {
    /** Physical xx, yy and xy stress in Pa at the scalar DG support points
     * of each locally owned cell, in base-element order. */
    using CellStress = std::map<CellId,std::vector<SymmetricTensor<2,2>>>;

    /** Fill three Cartesian stress components (xx, yy, xy in Pa) at a stage
     * time in seconds. Return false if the incoming boundary is unprescribed. */
    using StressInflow = std::function<bool(types::boundary_id,const Point<2> &,double,Vector<double> &)>;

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
                             const StressInflow &exterior,
                             double start_time,
                             double duration,
                             CellStress *companion = nullptr);

    /** Advance stress and a dimensionless Cartesian companion on the same DG
     * stages with separately prescribed inflow. The accepted FE vector supplies
     * velocity throughout the leg. When supplied, source_stress replaces its
     * three stress components at the start of the leg. Return the companion increment. */
    CellStress advect_stress(const SimulatorAccess<2> &sim,
                             const std::array<unsigned int,3> &fields,
                             const LinearAlgebra::BlockVector &accepted,
                             const StressInflow &exterior,
                             double start_time,
                             double duration,
                             CellStress *companion,
                             const StressInflow &companion_exterior,
                             const CellStress *source_stress = nullptr);

    /** Scalar coefficients on owned cells in base-element order. The bounded
     * route uses native quadratic Bernstein coefficients and mapped means. */
    using CellScalar = std::map<CellId,std::vector<double>>;

    /** Physical boundary value at an incoming face point and stage time (s),
     * or an empty value if that boundary is unprescribed. */
    template <int dim>
    using ScalarInflow = std::function<std::optional<double>(types::boundary_id,const Point<dim>&,double)>;

    /** Collectively advance one composition from the old solution using its
     * velocity throughout the attempted timestep. The bounded path limits the
     * Bernstein phase at entry and after each stage. Signed tracers use nodal
     * coefficients. Both paths return the trial field on locally owned cells. */
    template <int dim>
    CellScalar advect_scalar(const SimulatorAccess<dim> &sim,
                             unsigned int                field,
                             const ScalarInflow<dim>    &inflow,
                             bool                        bounded_bernstein);

    /** Transport a source phase over one explicit leg, with the accepted
     * velocity held fixed. Source and destination may alias. */
    template <int dim>
    void advect_scalar_into(const SimulatorAccess<dim> &sim,
                            unsigned int field,
                            const ScalarInflow<dim> &inflow,
                            bool bounded_bernstein,
                            const LinearAlgebra::BlockVector &source,
                            double start_time,
                            double duration,
                            LinearAlgebra::BlockVector &trial);

    /** Transport inherited damage and the nonnegative recovered increment
     * with the same accepted velocity and upwind flux. Inflow carries the
     * prescribed damage and zero local production. Each stage preserves both
     * cell means under limiting and orders the recovered field above the
     * transported inherited field. Write their sum into the trial phase. */
    void advect_phase_with_production(const SimulatorAccess<2>         &sim,
                                      unsigned int                      field,
                                      const ScalarInflow<2>            &inflow,
                                      const LinearAlgebra::BlockVector &inherited,
                                      const LinearAlgebra::BlockVector &recovered,
                                      double                            start_time,
                                      double                            duration,
                                      LinearAlgebra::BlockVector       &trial);

    /** Import the advected coefficients into the selected block of a trial FE
     * solution, including its ghost values. Collective. */
    template <int dim>
    void advect_scalar_into(const SimulatorAccess<dim> &sim,
                            unsigned int                field,
                            const ScalarInflow<dim>    &inflow,
                            bool                        bounded_bernstein,
                            LinearAlgebra::BlockVector &trial);

  }
}
#endif
