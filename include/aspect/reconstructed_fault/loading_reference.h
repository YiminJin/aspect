// This file is part of ASPECT, distributed under the GNU GPL v2 or later.
#ifndef _aspect_reconstructed_fault_loading_reference_h
#define _aspect_reconstructed_fault_loading_reference_h

#include <aspect/boundary_velocity/interface.h>

namespace aspect
{
  template <int dim> class MaterialFaultTrace;

  /** Optional analytic spatial derivative of a balanced provider's velocity
   * (1/s). A provider using this interface can supply physical strain rates
   * independently of a fault material or trace. */
  template <int dim>
  class FaultLoadingVelocityGradient
  {
    public:
      virtual ~FaultLoadingVelocityGradient() = default;
      virtual Tensor<2,dim> velocity_gradient(const Point<dim> &position) const = 0;
  };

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

      /**
       * Recover the gradient of physical velocity (1/s) at a sample of
       * the stored Stokes field. With an existing simple-shear provider,
       * its speed, density and validated mature trace determine the exact
       * lift gradient. A provider may also supply its analytic derivative.
       */
      class PhysicalVelocityGradient
      {
        public:
          explicit PhysicalVelocityGradient(const SimulatorAccess<dim> &sim);

          Tensor<2,dim> operator()(Tensor<2,dim> stored, const Point<dim> &position) const
          {
            if (analytic)
              stored += analytic->velocity_gradient(position);
            else if (reference)
              stored += reference->density(position) * shear;
            return stored;
          }

        private:
          const FaultLoadingReference *reference;
          const FaultLoadingVelocityGradient<dim> *analytic;
          Tensor<2,dim> shear; ///< Signed slip dyad times the reference speed (m/s).
      };

      // A boundary model can have one instance per face. All such instances
      // must describe the same lift throughout the volume.
      static const FaultLoadingReference *get(const BoundaryVelocity::Manager<dim> &manager);
  };
}
#endif
