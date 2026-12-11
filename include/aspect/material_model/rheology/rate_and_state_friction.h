/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#ifndef _aspect_material_model_rheology_rate_and_state_friction_h
#define _aspect_material_model_rheology_rate_and_state_friction_h


#include <aspect/material_model/rheology/fault_resistance.h>

namespace aspect
{
  namespace MaterialModel
  {
    namespace Rheology
    {
      /** Regularized rate-and-state friction and the exact constant-speed
       * aging solution. Both routes evaluate traction at the physical midpoint.
       * Mature ages belong to vertices and signed ages to material quadrature
       * stations. Trial evaluations leave accepted history intact. All units are SI. */
      struct RateAndStateFriction
      {
        double reference_coefficient, direct_effect, evolution_effect;
        double reference_speed, slip_distance, damping;

        /** Traction and rate slope at fixed age and compression. Optionally
         * return the partial derivative with respect to age, in Pa/s. */
        FaultTraction resistance(double speed, double age, double compression, double *age_derivative = nullptr) const;

        /** Signed resistance and total speed derivative at exact trial midpoint age. */
        FaultTraction signed_response(double rate, double age, double h, double compression) const;

        /** Age in seconds after sliding at constant speed for dt seconds. */
        double advance_age(double speed, double age, double dt) const;
      };

      /** Read SI coefficients and the initial age (s) in the current material subsection. */
      std::pair<RateAndStateFriction, double>
      read_rate_state_parameters(const ParameterHandler &prm, FaultResistance::Route route);

      /** Regularized RSF and its accepted age in seconds, indexed by material
       * identity. The mature response interpolates age before evaluating the law. */
      class RateStateHistory : public FaultResistance
      {
        public:
          RateStateHistory(const RateAndStateFriction &law,
                           double                     initial_age,
                           std::vector<double>        initial_ages = {});
          std::string name() const override
          {
            return "rate and state";
          }
          FaultTraction at_speed(unsigned int i,
                                 double       xi,
                                 double       speed,
                                 double       pressure) const override;
          FaultTraction at_midpoint(const FaultSegmentCoordinate &point,
                                    double                        speed,
                                    const std::array<double,2>   &vertex_rates,
                                    double                        h,
                                    double                        pressure) const override;
          double characteristic_slip_distance() const override
          {
            return law.slip_distance;
          }
          std::optional<SlipResolutionParameters> slip_resolution_parameters(unsigned int /*id*/) const override
          {
            return SlipResolutionParameters{law.direct_effect, law.evolution_effect, law.slip_distance};
          }
          double predict_age(double rate, double age, double dt) const override;
          double state_time_limit(double rate, double age, double log_budget) const override;
          std::vector<double> parameters() const override;
          void set_initial_ages(std::vector<double> values) override
          {
            ages=std::move(values);
          }
          const std::vector<double> &ages_in_seconds() const override
          {
            return ages;
          }
          void initialize(unsigned int count) override;
          void accept_rate(unsigned int i, double rate, double dt) override;
          const std::vector<double> &state() const override
          {
            return ages;
          }
          void restore_state(std::vector<double> values) override;
        protected:
          /** Friction coefficients at this material coordinate. */
          virtual RateAndStateFriction coefficients_at(const FaultSegmentCoordinate &) const
          {
            return law;
          }
          /** Spatial interpolation of age in seconds and its dimensionless
           * derivatives with respect to the two vertex ages. */
          virtual double sample_age(const FaultSegmentCoordinate &point,
                                    const std::array<double,2>   &vertex_ages,
                                    std::array<double,2>         &derivatives) const;
          const RateAndStateFriction &coefficients() const
          {
            return law;
          }
        private:
          RateAndStateFriction law;
          double initial_age;
          std::vector<double> ages;
      };
    }

  }
}
#endif
