/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_prescribed_cohesive_curve_h
#define _aspect_material_model_prescribed_cohesive_curve_h
#include <aspect/material_model/phase_field_fault/stationary_cut_history.h>
#include <aspect/reconstructed_fault/planar_fault_frame.h>
#include <aspect/reconstructed_fault/material_fault_trace.h>

namespace aspect::GrowingFault
{
  struct History;

  /** Experimental material contract for a prescribed, straight, interior
   * cohesive curve. Transported vertices carry identity at frozen damage.
   * Stationary sections carry age and can acquire new material histories
   * when the provider supplies a finite seed. Times are seconds.
   * Providers return the same geometry on every rank for a given time.
   * CohesiveCurveHistory checks each supplied geometry before use. The
   * constitutive response uses one shear plane per instant. Transport carries
   * Cartesian strain and projects its increment onto the arriving plane.
   * A change of orientation does not rotate the stored strain with the curve. */
  class PrescribedCohesiveCurve
  {
    public:
      virtual ~PrescribedCohesiveCurve() = default;
      virtual MaterialFaultTrace<2> curve_at(double time) const = 0;
      /** Fixed L band data for stationary elastic cuts. */
      virtual StationaryBand stationary_band() const
      {
        AssertThrow(false,ExcMessage("Stationary elastic cuts require a prescribed stationary band."));
        return {};
      }
      /** Optional nodal diagnostics until Simulator accepts or retries the attempt. */
      virtual void stage_curve_endpoint(const dealii::Vector<double>  & /*rates*/,
                                        const std::vector<Point<2>> & /*midpoint_stations*/,
                                        const History               & /*endpoint*/) const {}
      static Stress plane(const MaterialFaultTrace<2> &curve)
      {
        const auto &t=curve.segment(0).tangent;
        return PlanarFaultFrame<3>::shear_plane(Tensor<1,3>({t[0],t[1],0.}));
      }
  };

  template <int dim>
  const PrescribedCohesiveCurve *prescribed_cohesive_curve(const SimulatorAccess<dim> &sim)
  {
    return dynamic_cast<const PrescribedCohesiveCurve *>(&sim.get_material_model());
  }
}
#endif
