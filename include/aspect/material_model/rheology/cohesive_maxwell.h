/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_rheology_cohesive_maxwell_h
#define _aspect_material_model_rheology_cohesive_maxwell_h
#include <aspect/global.h>
#include <aspect/phase_field/degradation.h>

#include <optional>

namespace aspect::GrowingFault
{
  // Plane strain sets the out-of-plane strain increment to zero. Taking the
  // three-dimensional deviator still produces a zz stress and strain.
  using Stress = SymmetricTensor<2,3>;

  /** Local constitutive parent: tension-positive deviatoric stress in Pa and
   * recoverable cohesive strain, with zz retained in plane strain. */
  struct MaxwellState
  {
    Stress stress, cohesive_strain;
  };

  /** A point outside the phase domain cannot be used by the cohesive law. */
  DeclException1(ExcCohesivePhaseDomain, double, << "Native phase " << arg1 << " is outside the cohesive domain.");

  /** Evaluate the analytic endpoint for FE phase samples within roundoff of [0,1]. */
  double physical_phase(double value);

  struct PointResponse
  {
    Stress stress, cohesive_strain;
    double slip_strain;               //!< Engineering shear removed from the midpoint predictor, B*h*rate (dimensionless).
    double rate;                      //!< Signed native engineering shear rate (1/s).
    double driving;                   //!< Local phase driving force (Pa).
    double fraction;                  //!< Mobile fraction of the cohesive response.
    /** Predictor shear minus resistance, plus the traction remainder and
     * G*B times the incoming engineering cohesive shear (Pa). */
    double force;
    double driving_factor;
    struct PhaseDerivatives
    {
      double fraction, driving_factor;
    };
    std::optional<PhaseDerivatives> phase_derivatives; //!< Available only for a linearized response.
  };
  /** Evaluate stress (Pa), recoverable strain, shear rate (1/s) and damage
   * driving force (Pa) at the stage from the immutable material parent. */
  struct CohesiveMaxwell
  {
    enum class ResponseMode
    {
      physical, linearized
    };

    double G;   //!< Shear modulus (Pa).
    double eta; //!< Maxwell viscosity (Pa s).
    double m;   //!< Dimensionless cohesive degradation magnitude.
    double relaxation(double half_duration) const;
    /** Energetic degradation used by the point update and prospective plane
     * search at this native phase. Handles roundoff at the physical limits. */
    PhaseField::CohesiveDegradation degradation(double phase) const;
    /**
     * Return the native response at the midpoint, starting from the accepted
     * endpoint tensors. The strain increment is the 3-D deviator of the
     * symmetric gradient of the half-step displacement. The slip plane is sym(t ⊗ n),
     * so contracting stress with it gives signed shear traction in Pa.
     * The resistance is the signed full-strip traction in Pa. At endpoint
     * recovery, traction_remainder restores the low part of that difference.
     */
    PointResponse response(const MaxwellState &parent,
                           const Stress       &strain_increment,
                           double             phase,
                           double             half_duration,
                           const Stress       &slip_plane,
                           double             resistance,
                           double             traction_remainder = 0.,
                           ResponseMode       mode = ResponseMode::linearized) const;
    struct Variation
    {
      double slip_strain; //!< Variation of the engineering slip strain. Its contribution to stress is -2*G*slip_strain*P.
      double rate, driving;
    };
    /** Directional derivative of a linearized response at fixed parent, half-duration and slip plane. */
    Variation derivative(const PointResponse &stage,
                         const Stress        &strain_variation,
                         double              phase_variation,
                         double              half_duration,
                         const Stress        &slip_plane,
                         double              resistance_variation) const;
    double cohesive_energy(const Stress &cohesive_strain, double phase) const;
  };


}
#endif
