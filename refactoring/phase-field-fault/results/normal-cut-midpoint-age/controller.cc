/* Appended to the private Stage 12 fixture. The executable owns the
 * converged arrays. Diagnostic residuals cannot replace either array. */
#include <aspect/time_stepping/interface.h>

namespace aspect::GrowingFault::experiment
{
  std::vector<double> &trial_rates();
  std::vector<double> &cut_rates();
}

namespace aspect::TimeStepping
{
  template <int dim>
  class SectionTravel : public Interface<dim>, public SimulatorAccess<dim>
  {
    double ceiling=0, limit=0, next=0;
    unsigned int attempts=0;
    bool projected=false, repeat=false;

    static double speed(const std::vector<double> &values)
    {
      double largest=0;
      AssertThrow(!values.empty(),ExcInternalError());
      for (const double v:values)
        {
          AssertThrow(std::isfinite(v),ExcInternalError());
          largest=std::max(largest,std::abs(v));
        }
      return largest;
    }

    public:
      double execute() override
      {
        if (ceiling==0.)
          {
            std::ifstream input("controller");
            input >> ceiling >> limit >> projected >> repeat;
            AssertThrow(input && ceiling>0.,ExcInternalError());
          }
        if (this->get_timestep_number()==0)
          return ceiling;

        const double dt=this->get_timestep(), t=this->get_time();
        const auto &material=Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<dim>>(this->get_material_model());
        const auto prediction=material.timestep_rates();
        const auto &stations=GrowingFault::experiment::trial_rates();
        const auto &cuts=GrowingFault::experiment::cut_rates();
        const double cut=speed(cuts), station=speed(stations), observer=speed(prediction.completed);
        const double measured=dt*1.e6*(projected ? observer : std::max(cut,station));
        const double factor=measured==0. ? 1.35 : std::clamp(.85*limit/measured,.1,1.35);
        next=limit>0. ? std::min(ceiling,dt*factor) : ceiling;
        const bool forced=repeat && attempts==0;
        discard=forced || (limit>0 && measured>limit);
        if (forced)
          next=.5*dt;
        // A repeat starts at the original time. No trial passes a corner.
        const double start=discard ? t-dt : t;
        if (start<.5)
          next=std::min(next,(start<.25 ? .25 : .5)-start);
        AssertThrow(++attempts<=4096 && next>0.,ExcMessage("Private trial budget exhausted."));
        if (Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
          std::ofstream("decisions.txt",std::ios::app) << std::setprecision(17)
            << attempts << ' ' << this->get_timestep_number() << ' ' << t << ' ' << dt << ' '
            << cut << ' ' << station << ' ' << observer << ' ' << measured << ' ' << next << ' '
            << discard << '\n';
        // ASPECT queries the next proposal even on the last completed step.
        return next;
      }

      std::pair<Reaction,double> determine_reaction(const TimeStepInfo &) override
      {
        return {discard ? Reaction::repeat_step : Reaction::advance,next};
      }

    private:
      bool discard=false;
  };

  ASPECT_REGISTER_TIME_STEPPING_MODEL(SectionTravel,"section travel","Limit travel at mechanical cuts and material stations.")
}
