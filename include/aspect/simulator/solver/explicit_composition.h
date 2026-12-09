/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_explicit_composition_h
#define _aspect_simulator_solver_explicit_composition_h

#include <aspect/global.h>
#include <deal.II/base/array_view.h>

namespace aspect
{
  template <int dim> struct Parameters;
  template <int dim> class SimulatorAccess;

  namespace Transport
  {
    /** Check collectively that the explicit transport fields have no prescribed
     * DoFs. Report the first constrained compositional field by index, even if
     * only one rank owns its constraint. */
    template <int dim>
    void require_unconstrained_fields(const SimulatorAccess<dim>    &sim,
                                      ArrayView<const unsigned int>  fields,
                                      const std::string             &method);

    /** Validate independently advanced scalar compositions and their solver requirements. */
    template <int dim>
    void validate_explicit_composition_parameters(const Parameters<dim> &parameters);

    /** Advance one selected DG field from its accepted coefficients
     * and accepted velocity. Write only its candidate solution block. */
    template <int dim>
    void advance_composition(const SimulatorAccess<dim> &sim,
                             unsigned int                field,
                             LinearAlgebra::BlockVector &solution);
  }
}
#endif
