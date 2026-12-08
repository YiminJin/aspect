/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/interface.h>
#include <aspect/simulator_access.h>
#include <aspect/time_stepping/interface.h>

namespace aspect::TimeStepping
{
  /** Compare the persisted fault and old FE state across an unshortened retry. */
  template <int dim>
  class RepeatDuration : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override
      {
        return std::numeric_limits<double>::max();
      }

      std::pair<Reaction,double> determine_reaction(const TimeStepInfo &info) override
      {
        if (this->get_timestep_number() == 1)
          {
            std::map<std::string,std::string> material;
            this->get_material_model().save(material);
            std::vector<double> coefficients;
            const auto &old = this->get_old_solution();
            for (unsigned int block=0; block<old.n_blocks(); ++block)
              for (const auto index : old.block(block).locally_owned_elements())
                coefficients.push_back(old.block(block)[index]);
            AssertThrow(!material.empty() && !coefficients.empty(), ExcMessage("No physical parent to compare."));
            if (parent.empty())
              {
                parent = std::move(material);
                old_fields = std::move(coefficients);
                return {Reaction::repeat_step, this->get_timestep()};
              }
            AssertThrow(material == parent && coefficients == old_fields,
                        ExcMessage("Same-duration retry changed the accepted material or old solution."));
            this->get_pcout() << "Same-duration repeat retained the accepted material and old fields." << std::endl;
          }
        return Interface<dim>::determine_reaction(info);
      }

    private:
      std::map<std::string,std::string> parent;
      std::vector<double> old_fields;
  };

  ASPECT_REGISTER_TIME_STEPPING_MODEL(RepeatDuration, "repeat same duration",
                                      "Test the accepted fault history across a converged, repeated candidate.")
}
