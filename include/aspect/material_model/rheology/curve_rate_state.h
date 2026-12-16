/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_rheology_curve_rate_state_h
#define _aspect_material_model_rheology_curve_rate_state_h

#include <aspect/material_model/rheology/rate_and_state_friction.h>

namespace aspect::MaterialModel::Rheology
{
#ifdef ASPECT_WITH_QUADMATH
  using SectionNumber = __float128;
#else
  // Keep the feature-off interface compilable. Selection and evaluation
  // both reject stationary cuts without binary128 support.
  using SectionNumber = double;
#endif

  /** Collocated signed midpoint return. The force derivative is with
   * respect to the free half-step displacement, in Pa/m. */
  struct CutResponse
  {
    SectionNumber rate, traction, midpoint_age, traction_derivative;
  };

  /** Signed A with one age prediction, solving h V + c R = displacement.
   * All inputs in SI. The caller supplies the unmodified parent age. */
  CutResponse solve_signed_cut(const RateAndStateFriction &law,
                               SectionNumber               compression,
                               SectionNumber               age,
                               SectionNumber               h,
                               SectionNumber               compliance,
                               SectionNumber               displacement);

  /** Exact age at elapsed time (s), with the continuous limit at zero slip. */
  SectionNumber cut_age(const RateAndStateFriction &law, SectionNumber age, SectionNumber rate, SectionNumber duration);

  /** Signed RSF on a prescribed Q1 material curve. Each station retains its
   * age in seconds at fixed (element, xi). The solver supplies current lengths
   * in metres. No state changes during integration or condensation. */
  class CurveRateState final : public RateStateHistory
  {
    public:
      CurveRateState(const RateAndStateFriction &parameters, double age, std::vector<double> initial_vertex_ages);
      std::string name() const override
      {
        return "signed curve rate and state";
      }
      /** Uniform signed law for a collocated, stationary material rule. */
      const RateAndStateFriction &cut_law() const
      {
        return coefficients();
      }
      void initialize(unsigned int n_vertices) override;
      const std::vector<CurveStation> &curve_stations() const override
      {
        return rule;
      }
      FaultTraction at_signed_rate(unsigned int station, double rate, double h, double compression) const override;

      /** Evaluate with an explicit parent age (s), including for diagnostics after acceptance. */
      FaultTraction response(double rate, double age, double h, double compression) const;
    private:
      std::vector<double> initial_vertex_ages;
      std::vector<CurveStation> rule;
  };
}
#endif
