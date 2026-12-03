// This file is part of ASPECT, distributed under the GNU GPL v2 or later.
#ifndef _aspect_reconstructed_fault_loading_reference_h
#define _aspect_reconstructed_fault_loading_reference_h

#include <aspect/boundary_velocity/interface.h>

namespace aspect
{
  template <int dim> class MaterialFaultTrace;

  /**
   * A stationary, divergence-free simple shear supplied by the wall-loading
   * plugin. The Stokes unknown is the correction to this physical velocity.
   * The normal derivative of its tangential speed is reference_speed()*density().
   */
  template <int dim>
  class FaultLoadingReference
  {
    public:
      virtual ~FaultLoadingReference() = default;
      virtual Tensor<1,dim> velocity(const Point<dim> &position) const = 0;
      virtual double density(const Point<dim> &position) const = 0; // 1/m
      virtual double reference_speed() const = 0; // m/s in the positive slip sense
      virtual double normal_integral() const = 0; // metres at unit degradation magnitude
      virtual void validate_trace(const MaterialFaultTrace<dim> &trace, int slip_sense) const = 0;
      virtual std::string checkpoint_identity() const = 0;

      // A boundary model can have one instance per face. All such instances
      // must describe the same lift throughout the volume.
      static const FaultLoadingReference *get(const BoundaryVelocity::Manager<dim> &manager);
  };
}
#endif
