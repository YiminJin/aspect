/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_midpoint_fault_h
#define _aspect_midpoint_fault_h
#include <aspect/global.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/base/conditional_ostream.h>
#include <optional>
#include <vector>
#include <set>

namespace aspect
{
  template <int dim> struct Parameters;
  template <int dim> class SimulatorAccess;
  namespace MaterialModel
  {
    template <int dim> class Interface;
  }
}

namespace aspect::GrowingFault
{
  /** Global stage rows of locally owned, unconstrained Bernstein phase coefficients. */
  using FreePhaseRows = std::set<types::global_dof_index>;

  /** First physical correction's working set on the current DoF layout.
   * Only timestep acceptance promotes a candidate. A disengaged set means
   * there is no hint, even on ranks that own no free coefficients. */
  struct PhaseWorkingSet
  {
    std::optional<FreePhaseRows> accepted;
    std::optional<FreePhaseRows> candidate;

    /** Promote the completed first correction. Only adaptive reuse retains older sets. */
    void accept_candidate(bool adaptive);

    /** Select a hint from available accepted history and report its source.
     * Collectively score prior predictions if at least two accepted sets exist.
     * A null return requests a cold solve. Requires an engaged accepted set. */
    const FreePhaseRows *select_hint(MPI_Comm comm, const ConditionalOStream &out) const;

    private:
      /** Older accepted first corrections on this layout, newest first. */
      std::vector<FreePhaseRows> older;

  };

  /** Read the wall function for an independent midpoint clock. */
  template <int dim>
  void parse_midpoint_wall_velocity(ParameterHandler &prm, Parameters<dim> &parameters);

  /** Validate the configured phase method against the top-level material
   * after plugin parsing, before any independent composition can be skipped. */
  template <int dim>
  void validate_midpoint_material(const Parameters<dim>               &parameters,
                                  const MaterialModel::Interface<dim> &material);

  /** Assemble and solve the plane-strain stage on the fixed material mesh.
   * The accepted history and old FE fields remain immutable. Trial history
   * is returned to the material owner pending the ordinary repeat decision. */
  SolverControl advance_midpoint(const SimulatorAccess<2>    &sim,
                                 MaterialModel::Interface<2> &material,
                                 LinearAlgebra::BlockVector  &solution,
                                 PhaseWorkingSet             &working_set);
}
#endif
