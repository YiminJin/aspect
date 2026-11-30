/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/slip_speed_prescription.h>
#include <aspect/material_model/phase_field_fault/input_compatibility.h>

namespace aspect::MaterialModel::SlipSpeedPrescription
{
  using namespace dealii;

  namespace
  {
    struct Factory
    {
      void (*declare)(ParameterHandler &);
      Rule (*read)(const ParameterHandler &);
    };

    auto &registered_rules()
    {
      static std::map<std::string,Factory> rules;
      return rules;
    }
  }

  void register_rule(const std::string &name,
                     void (*declare)(ParameterHandler &),
                     Rule (*read)(const ParameterHandler &))
  {
    AssertThrow(name != "none" && registered_rules().emplace(name, Factory{declare, read}).second,
                ExcMessage("Duplicate or reserved fault slip speed prescription: " + name));
  }

  void declare_parameters(ParameterHandler &prm)
  {
    std::string choices = "none";
    for (const auto &[name, factory] : registered_rules())
      {
        choices += "|" + name;
        factory.declare(prm);
      }
    FaultInputCompatibility::declare_entry(prm, FaultInputCompatibility::Use::both,
                                           "Slip speed prescription", "none", Patterns::Selection(choices),
                                           "Optional kinematic condition on a boundary-spanning mature trace. "
                                           "The rule selects positive speeds by initial station arclength in metres. "
                                           "The default leaves every station to the resistance law.");
  }

  Rule parse(const ParameterHandler &prm)
  {
    const std::string name = prm.get("Slip speed prescription");
    return name == "none" ? Rule{} : registered_rules().at(name).read(prm);
  }
}
