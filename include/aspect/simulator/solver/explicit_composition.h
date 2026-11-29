/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_simulator_solver_explicit_composition_h
#define _aspect_simulator_solver_explicit_composition_h

#include <aspect/global.h>

namespace aspect
{
  template <int dim> struct Parameters;
  template <int dim> class SimulatorAccess;

  namespace Transport
  {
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
