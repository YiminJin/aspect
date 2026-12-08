/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/rheology/cohesive_maxwell.h>
#include <aspect/material_model/rheology/fault_maxwell.h>

namespace aspect::GrowingFault
{
  double physical_phase(const double value)
  {
    constexpr double tolerance = 128.*std::numeric_limits<double>::epsilon();
    AssertThrow(value >= -tolerance && value <= 1. + tolerance, ExcCohesivePhaseDomain(value));
    return std::clamp(value, 0., 1.);
  }

  double CohesiveMaxwell::relaxation(const double half_duration) const
  {
    return MaterialModel::Rheology::MaxwellStageCoefficients {G, eta, half_duration} .parent_weight();
  }

  PhaseField::CohesiveDegradation CohesiveMaxwell::degradation(const double phase) const
  {
    return {physical_phase(phase), m};
  }

  PointResponse CohesiveMaxwell::response(const MaxwellState &parent,
                                          const Stress       &strain_increment,
                                          const double       phase,
                                          const double       half_duration,
                                          const Stress       &slip_plane,
                                          const double       resistance,
                                          const double       traction_remainder,
                                          const ResponseMode mode) const
  {
    const double B = relaxation(half_duration);
    const auto law = degradation(phase);
    PointResponse stage;
    stage.fraction = law.fraction();
    stage.driving_factor = law.driving_factor();
    if (mode == ResponseMode::linearized)
      stage.phase_derivatives = PointResponse::PhaseDerivatives {law.fraction_derivative(), law.driving_factor_derivative()};
    const MaterialModel::Rheology::FaultMaxwellStress maxwell
    {
      G
    };
    const double parent_shear = 2.*(parent.cohesive_strain * slip_plane);
    const Stress predictor = B * maxwell.trial_stress(parent.stress, strain_increment);
    const double traction = maxwell.resolved_shear(predictor, slip_plane) - resistance;
    const double relaxed_shear = B * parent_shear;
    stage.force = std::fma(G, relaxed_shear, traction) + traction_remainder;
    const double stage_shear = stage.fraction * stage.force / G;

    // Use the common denominator of F and 1-F. Rounding those ratios
    // separately before subtraction can destroy a balanced partial-damage
    // state. The locked numerator stays representable as F approaches one.
    const double elastic_shear = traction / G;
    const double locked_shear = law.intact_factor * relaxed_shear;
    const double balance = std::fma(law.excess_numerator, elastic_shear, -locked_shear)
                           + std::fma(-law.intact_factor, relaxed_shear, locked_shear);
    const double locked_fraction = law.locked_fraction();
    // A very large compliance numerator can overflow the unnormalized
    // balance even for finite slip. In that case the terms cannot cancel.
    const double shear_balance = std::isinf(balance)
                                 ? std::fma(stage.fraction, elastic_shear, -locked_fraction * relaxed_shear)
                                 : balance / (law.excess_numerator + law.intact_factor);
    // Restore the low parts of B*a and traction/G after the leading terms
    // cancel. Apply the independently supplied traction remainder last.
    const double history_error = std::fma(B, parent_shear, -relaxed_shear);
    const double traction_error = std::fma(-G, elastic_shear, traction);
    const double slip = std::fma(-locked_fraction, history_error, shear_balance);
    const double corrected_slip = std::fma(stage.fraction, traction_error / G, slip);
    stage.slip_strain = std::fma(stage.fraction, traction_remainder / G, corrected_slip);
    stage.stress = maxwell.stress_after_slip(predictor, slip_plane, stage.slip_strain);
    stage.cohesive_strain = stage_shear * slip_plane;
    stage.rate = stage.slip_strain / (B * half_duration);
    stage.driving = stage.driving_factor * stage.force * stage.force / (2.*G);
    return stage;
  }

  CohesiveMaxwell::Variation CohesiveMaxwell::derivative(const PointResponse &stage,
                                                         const Stress        &strain_variation,
                                                         const double        phase_variation,
                                                         const double        half_duration,
                                                         const Stress        &slip_plane,
                                                         const double        resistance_variation) const
  {
    const double B = relaxation(half_duration);
    const MaterialModel::Rheology::FaultMaxwellStress maxwell
    {
      G
    };
    const double traction_variation = 2.*G * B * maxwell.resolved_shear(strain_variation, slip_plane) - resistance_variation;
    const double shear_variation = (stage.fraction * traction_variation + stage.phase_derivatives.value().fraction * stage.force * phase_variation) / G;
    return
    {
      shear_variation,
      shear_variation / (B * half_duration),
      (stage.phase_derivatives.value().driving_factor *stage.force *stage.force *phase_variation
      + 2.*stage.driving_factor *stage.force * traction_variation) / (2.*G)
    };
  }

  double CohesiveMaxwell::cohesive_energy(const Stress &cohesive_strain, const double phase) const
  {
    const double phi = physical_phase(phase);
    if (phi == 0.)
      {
        AssertThrow(cohesive_strain.norm() == 0., ExcMessage("Intact material point carries cohesive strain."));
        return 0.;
      }
    return degradation(phi).cohesive_energy(G * (cohesive_strain * cohesive_strain));
  }
}
