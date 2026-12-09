/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_rheology_curve_rate_state_h
#define _aspect_material_model_rheology_curve_rate_state_h

#include <aspect/material_model/rheology/rate_and_state_friction.h>
#include <aspect/reconstructed_fault/material_fault_trace.h>
#include <deal.II/lac/full_matrix.h>

namespace aspect::MaterialModel::Rheology
{
  /** Signed RSF on a prescribed Q1 material curve. Each station retains its
   * age in seconds at fixed (element, xi). The solver supplies current lengths
   * in metres. No state changes during integration or condensation. */
  class CurveRateState final : public RateStateHistory
  {
    public:
      struct Station
      {
        unsigned int element;
        double xi, weight; //!< Reference arclength coordinate and Gauss weight on [0,1].
        template <typename VectorType>
        double interpolate(const VectorType &vertices) const
        {
          return (1.-xi)*vertices[element]+xi*vertices[element+1];
        }
      };

      CurveRateState(const RateAndStateFriction &parameters, double age, std::vector<double> initial_vertex_ages);
      std::string name() const override
      {
        return "signed curve rate and state";
      }
      void validate_strip_resistance() const override;
      void initialize(unsigned int n_vertices) override;
      std::vector<double> station_rates(const std::vector<double> &vertex_rates) const;
      const std::vector<Station> &stations() const
      {
        return rule;
      }

      /** Integrate N R ds (Pa m) and N R' N^T ds at fixed parent age and compression.
       * Both arrays are replicated and the line integral enters once globally. */
      void integrate(const MaterialFaultTrace<2> &curve,
                     const Vector<double> &velocity,
                     double h,
                     double compression,
                     Vector<double> &force,
                     FullMatrix<double> &slope) const;

      FaultTraction response(double rate, double age, double h, double compression) const;
    private:
      std::vector<double> initial_vertex_ages;
      std::vector<Station> rule;
  };
}
#endif
