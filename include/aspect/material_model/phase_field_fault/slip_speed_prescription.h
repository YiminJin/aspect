/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef _aspect_material_model_phase_field_fault_slip_speed_prescription_h
#define _aspect_material_model_phase_field_fault_slip_speed_prescription_h

#include <deal.II/base/parameter_handler.h>
#include <functional>
#include <optional>

namespace aspect::MaterialModel::SlipSpeedPrescription
{
  /**
   * Evaluate a local kinematic condition at the initial arclength (m) of a
   * material station, measured from the first input vertex. An empty result
   * leaves the station free. A prescribed speed is in m/s and has the
   * direction selected by Mature slip sense.
   */
  using Rule = std::function<std::optional<double>(double)>;

  /** Register the parameter declaration and reader for one named rule.
   * Both callbacks receive the Material model / Phase field fault subsection.
   * The material evaluates the returned rule once per initial vertex. */
  void register_rule(const std::string &name,
                     void (*declare)(dealii::ParameterHandler &),
                     Rule (*read)(const dealii::ParameterHandler &));

  void declare_parameters(dealii::ParameterHandler &prm);

  /** Read the selected rule. The default selection, none, returns an empty function. */
  Rule parse(const dealii::ParameterHandler &prm);
}
#endif
