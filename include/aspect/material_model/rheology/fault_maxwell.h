/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_rheology_fault_maxwell_h
#define _aspect_material_model_rheology_fault_maxwell_h

#include <aspect/global.h>

#include <deal.II/base/symmetric_tensor.h>

#include <cmath>

namespace aspect::MaterialModel::Rheology
{
  /**
   * Implicit-midpoint Maxwell response at fixed local shear modulus G (Pa),
   * viscosity eta (Pa s) and half-duration h (s). A transported parent T
   * gives stage stress B*T + 2*kappa*D, where D includes the signed slip
   * strain rate. Endpoint recovery applies equally to stress moments.
   */
  struct MaxwellStageCoefficients
  {
    double G, eta, h;

    double parent_weight() const
    {
      return 1. / (1. + h * G / eta);
    }

    double stage_viscosity() const
    {
      return (h * G) * parent_weight();
    }

    template <typename Value>
    static Value endpoint(const Value &parent, const Value &stage)
    {
      return 2. * stage - parent;
    }
  };

  /**
   * Local deviatoric stress response of the Maxwell rock to bulk deformation
   * and slip on one oriented plane. The caller chooses the time level. With
   * rate inputs the shear coefficient is the stage viscosity (Pa s). With
   * strain increments the coefficient is the shear modulus (Pa).
   * All returned stresses are tension-positive in the spatial frame (Pa).
   */
  struct FaultMaxwellStress
  {
    const double shear_coefficient;

    /** Add the elastic loading to a reference deviatoric stress. The midpoint
     * response may scale this trial by B, or supply an already weighted
     * reference and the corresponding rate coefficient. */
    template <int dim>
    SymmetricTensor<2,dim>
    trial_stress(const SymmetricTensor<2,dim> &reference_stress,
                 const SymmetricTensor<2,dim> &deviatoric_deformation) const
    {
      return reference_stress + 2. * shear_coefficient * deviatoric_deformation;
    }

    /** Project a symmetric tensor onto P = sym(t ⊗ n). Applied to stress,
     * this gives the signed shear traction (Pa). Applied to a strain
     * variation, it gives the work-conjugate component of that variation. */
    template <int dim>
    static double resolved_shear(const SymmetricTensor<2,dim> &tensor,
                                 const SymmetricTensor<2,dim> &slip_plane)
    {
      return tensor * slip_plane;
    }

    /** Return the stress after the given engineering shear is accommodated by
     * slip. Its stress contribution is negative. Since P:P = 1/2, the shear
     * traction is reduced by exactly shear_coefficient * engineering_shear.
     * The same map acts on variations at fixed plane and time coefficient. */
    template <int dim>
    SymmetricTensor<2,dim>
    stress_after_slip(const SymmetricTensor<2,dim> &trial_stress,
                      const SymmetricTensor<2,dim> &slip_plane,
                      const double                  engineering_shear) const
    {
      return trial_stress - (2. * shear_coefficient * engineering_shear) * slip_plane;
    }

    /** Stress variation in Pa at fixed parent, plane and integration weights.
     * Scale the bulk deformation by the integrator's reference-state weight
     * (B for strain increments, one for stage viscosity). Subtract the engineering
     * slip variation at this same time level. */
    template <int dim>
    SymmetricTensor<2,dim>
    stress_variation(const SymmetricTensor<2,dim> &bulk_variation,
                     const double                  bulk_weight,
                     const SymmetricTensor<2,dim> &slip_plane,
                     const double                  shear_variation) const
    {
      // The weak tangent subtracts the slip contribution from the already
      // time-weighted bulk strain. Keep that product as the rounded addend:
      // the opposite contraction changes the Newton direction in cold creep.
      auto stress = bulk_weight * bulk_variation;
      for (unsigned int c = 0; c < stress.n_independent_components; ++c)
        stress.access_raw_entry(c) = 2. * shear_coefficient *
                                     std::fma(-shear_variation, slip_plane.access_raw_entry(c), stress.access_raw_entry(c));
      return stress;
    }
  };
}
#endif
