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
       * aging solution. The mature closure evaluates positive speed at the
       * incoming age. The signed strip closure evaluates the same traction
       * magnitude at the trial half-step age. Neither evaluation changes
       * the accepted history. All arguments use SI units. */
      struct RateAndStateFriction
      {
        double reference_coefficient, direct_effect, evolution_effect;
        double reference_speed, slip_distance, damping;

        /** Evaluate the traction and tangent at fixed age and compression. */
        FaultTraction resistance(double speed, double age, double compression) const;

        /** Signed resistance and total speed derivative at exact trial midpoint age. */
        FaultTraction signed_response(double rate, double age, double h, double compression) const;

        /** Eliminate the signed, stage-aged RSF relation on a material strip. */
        SectionRoot solve_strip(double free_rate,
                                double mobility,
                                double age,
                                double h,
                                double compression) const;

        /** Solve for signed slip rate (m/s) and resistance (Pa) with the given
         * incoming age and half-step duration h (s). A finite slip_fraction
         * bounds the full-step slip in units of the law's slip distance.
         * Both algorithms return the derivative of stage-aged resistance with
         * respect to signed free rate at fixed mobility and accepted age.
         * Accumulate local work in the optional counter; leave history untouched. */
        SectionRoot solve_strip(double           free_rate,
                                double           mobility,
                                double           age,
                                double           h,
                                double           compression,
                                GrowingRSFSolver solver,
                                double           slip_fraction = std::numeric_limits<double>::infinity(),
                                StripSolveWork  *work = nullptr) const;

        /** Does the full-step slip fraction or the global damping bound certify
         * monotonicity at this half-duration and compression? Infinity denotes
         * an uncapped strip. */
        bool admits_duration(double h, double pressure, double slip_fraction) const;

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
          SectionRoot solve_strip(unsigned int i,
                                  double       free_rate,
                                  double       mobility,
                                  double       h,
                                  double       compression) const override;
          /** Eliminate the signed speed using the strip's full-step slip budget. */
          SectionRoot solve_strip(unsigned int     i,
                                  double           free_rate,
                                  double           mobility,
                                  double           h,
                                  double           compression,
                                  GrowingRSFSolver solver,
                                  double           slip_fraction,
                                  StripSolveWork  *work = nullptr) const;
          bool admits_duration(double h, double pressure, double slip_fraction) const;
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
          void validate_strip_resistance() const override;
          bool admits_duration(double h, double pressure) const override;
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
