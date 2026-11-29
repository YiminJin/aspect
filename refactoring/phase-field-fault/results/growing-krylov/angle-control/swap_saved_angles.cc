// Diagnostic for a scratch 5-ms checkpoint continuation. No production caller.
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/strip_material_history.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator_signals.h>
#include <cmath>
#include <fstream>

namespace aspect::Postprocess
{
  template <int dim>
  class SavedStripAngles : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize () override
      {
        AssertThrow(this->get_parameters().resume_computation,
                    ExcMessage("This probe requires a scratch copy of a 5 ms checkpoint."));
        this->get_signals().pre_nonlinear_solver.connect([this](const SimulatorAccess<dim> &)
        {
          if (installed)
            return;
          using Fault = MaterialModel::PhaseFieldFault<dim>;
          const auto &owner = dynamic_cast<const Fault &>(this->get_material_model()).strip_history();
          // This probe changes only a restored scratch parent in memory. Keep the
          // production read-only history interface and the source checkpoint intact.
          auto &history = const_cast<GrowingFault::History &>(owner.history());
          AssertThrow(history.step == 1 && std::abs(history.time-.005) < 1e-16,
                      ExcMessage("Expected the accepted 5 ms parent."));
          std::ifstream input(this->get_output_directory()+"5ms-angles.txt");
          unsigned int changed = 0;
          for (unsigned int k=0; k<history.sections.size(); ++k)
            {
              unsigned int id;
              double old_angle, substituted_angle;
              AssertThrow((input >> id >> old_angle >> substituted_angle)
                          && id == k && old_angle == history.sections[k].angle && std::isfinite(substituted_angle),
                          ExcMessage("Mismatch between saved angle, incoming angle or expected material ID."));
              changed += old_angle != substituted_angle;
              history.sections[k].angle = substituted_angle;
            }
          std::string extra;
          AssertThrow(!(input >> extra), ExcMessage("Extra material IDs."));
          this->get_pcout() << "   Controlled angular substitutions: " << changed << " of " << history.sections.size()
                            << " material IDs at 5 ms." << std::endl;
          installed = true;
        });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {"",""};
      }

    private:
      bool installed = false;
  };

  ASPECT_REGISTER_POSTPROCESSOR(SavedStripAngles,"substitute saved strip angles","Scratch angle-only checkpoint diagnostic.")
}
