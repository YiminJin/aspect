/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_rheology_fault_maxwell_h
#define _aspect_material_model_rheology_fault_maxwell_h

#include <aspect/global.h>

#include <deal.II/base/symmetric_tensor.h>

namespace aspect::MaterialModel::Rheology
{
  /**
   * Local deviatoric stress response of the Maxwell rock to bulk deformation
   * and slip on one oriented plane. The caller chooses the time level. With
   * the exponential endpoint rule the shear coefficient is the effective
   * viscosity (Pa s), and both deformations are rates. With the midpoint
   * rule it is the shear modulus (Pa), and both are strain increments.
   * All returned stresses are tension-positive in the spatial frame (Pa).
   */
  struct FaultMaxwellStress
  {
    const double shear_coefficient;

    /** Add the elastic loading to a reference deviatoric stress. The midpoint
     * integrator relaxes the resulting trial stress; the exponential integrator
     * supplies a relaxed reference and the integrated strain-rate coefficient. */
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
     * The integrator supplies the bulk and slip variations at the same
     * time level. Their difference is the elastic deviatoric deformation. */
    template <int dim>
    SymmetricTensor<2,dim>
    stress_variation(const SymmetricTensor<2,dim> &bulk_variation,
                     const SymmetricTensor<2,dim> &slip_plane,
                     const double                  shear_variation) const
    {
      return 2. * shear_coefficient * (bulk_variation - shear_variation * slip_plane);
    }
  };
}
#endif
