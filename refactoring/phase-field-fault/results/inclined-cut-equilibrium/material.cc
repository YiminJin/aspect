// Private fixed-band material, acceptance and travel controller.
#include <aspect/material_model/simple.h>
#include <aspect/time_stepping/interface.h>
#include <aspect/simulator_signals.h>
#include "recovery.h"
#include "derivative.h"

namespace aspect::Inclined
{
  class TravelSource
  {
    public:
      virtual ~TravelSource()=default;
      virtual double travel_ratio() const=0;
      virtual void decision(bool discard,double next) const=0;
  };
}

namespace aspect::MaterialModel
{
  template <int dim>
  class InclinedBand : public Simple<dim>, public Inclined::MechanicalStep, public Inclined::TravelSource
  {
    public:
      static void declare_parameters(ParameterHandler &) {}

      void initialize() override
      {
        this->get_signals().post_accept_timestep.connect([this](LinearAlgebra::BlockVector &)
        {
          if (this->get_timestep_number()==0)
            return;
          AssertThrow(candidate && !veto && candidate->time==this->get_time(),ExcInternalError());
          accepted=std::move(candidate);
          if (!grid->mpi.rank)
            accepted->write("accepted-"+std::to_string(attempts));
        });
      }

      void save(std::map<std::string,std::string> &data) const override
      {
        if (accepted)
          data[key]=grid->layout+accepted->encode();
      }

      void load(const std::map<std::string,std::string> &data) override
      {
        checkpoint=data.at(key);
      }

      SolverControl solve(LinearAlgebra::BlockVector &solution) override
      {
        if constexpr (dim!=2)
          AssertThrow(false,ExcNotImplemented());
        else
          {
            if (this->get_timestep_number()==0)
              {
                SolverControl initial(1,1.);
                initial.check(0,0.);
                return initial;
              }
            if (!grid)
              {
                grid=std::make_unique<Inclined::Grid>(*this);
                accepted=std::make_unique<Inclined::State>(*grid);
                if (!checkpoint.empty())
                  {
                    AssertThrow(checkpoint.compare(0,grid->layout.size(),grid->layout)==0,
                                ExcMessage("Different material sample coordinates."));
                    accepted->restore(checkpoint.substr(grid->layout.size()));
                    checkpoint.clear();
                  }
              }
            if (candidate)
              {
                AssertThrow(veto && before==accepted->encode(),ExcMessage("Parent changed across rejection."));
                candidate.reset();
              }
            before=accepted->encode();
            const auto &settings=this->get_parameters();
            const double dt=this->get_timestep();
            Inclined::Attempt trial(*grid,*accepted,dt,this->get_time(),++attempts);
            const unsigned int count=trial.solve(settings.nonlinear_tolerance,settings.max_nonlinear_iterations);
            const bool hold=accepted->time==8*Inclined::ceiling && dt==Inclined::ceiling;
            if (hold)
              trial.audit_derivative();
            const bool corrupt=hold && std::ifstream("corrupt").good();
            candidate=std::make_unique<Inclined::State>(trial.recover(corrupt,ratio));
            AssertThrow(before==accepted->encode(),ExcInternalError());

            // ASPECT carries physical midpoint velocity and pressure on
            // its own distributed DoFs. Material history holds endpoints.
            const auto &sets=this->introspection().index_sets.system_partitioning;
            for (unsigned int block=0; block<2; ++block)
              {
                LinearAlgebra::Vector values(sets[block],grid->mpi.comm);
                const auto start=solution.get_block_indices().block_start(block);
                for (const auto &[id,i]:grid->output)
                  if ((i<Inclined::velocities)==(block==0))
                    values[id-start]=block==0 ? trial.z[i]/trial.h : trial.z[i]*Inclined::G;
                values.compress(VectorOperation::insert);
                solution.block(block)=values;
              }
            for (const auto &[id,i]:grid->output)
              AssertThrow(solution[id]==(i<Inclined::velocities ? trial.z[i]/trial.h : trial.z[i]*Inclined::G),
                          ExcMessage("Simulator field mismatch."));
            grid->report_communication(attempts);
            SolverControl control(settings.max_nonlinear_iterations,settings.nonlinear_tolerance);
            control.check(count,trial.current.residual.l2_norm());
            return control;
          }
        return SolverControl();
      }

      double travel_ratio() const override
      {
        AssertThrow(candidate && std::isfinite(ratio),ExcInternalError());
        return ratio;
      }

      void decision(bool discard,double next) const override
      {
        AssertThrow(candidate && accepted->encode()==before,ExcInternalError());
        veto=discard;
        if (!grid->mpi.rank)
          std::ofstream("decisions.txt",std::ios::app) << std::setprecision(17)
                                                       << attempts << ' ' << this->get_timestep_number() << ' ' << accepted->time << ' '
                                                       << candidate->time << ' ' << this->get_timestep() << ' ' << ratio*1.e-6/this->get_timestep()
                                                       << ' ' << ratio << ' ' << next << ' ' << veto << '\n';
      }

    private:
      const std::string key="13B stationary 30 degree N16 fitted Q8 by Q4 binary128";
      std::unique_ptr<Inclined::Grid> grid;
      std::unique_ptr<Inclined::State> accepted,candidate;
      std::string checkpoint,before;
      double ratio=0;
      mutable bool veto=false;
      unsigned int attempts=0;
  };

  ASPECT_REGISTER_MATERIAL_MODEL(InclinedBand,"inclined band","Private stationary inclined equilibrium.")
}

namespace aspect::TimeStepping
{
  template <int dim>
  class CutTravel : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override
      {
        using namespace Inclined;
        if (this->get_timestep_number()==0)
          return ceiling;
        const auto &material=dynamic_cast<const TravelSource &>(this->get_material_model());
        const double dt=this->get_timestep(),t=this->get_time();
        const double ratio=material.travel_ratio();
        discard=ratio>.25;
        const double factor=ratio==0 ? 1.35 : std::clamp(.85*.25/ratio,.1,1.35);
        const double start=discard ? t-dt : t;
        next=std::min(ceiling,dt*factor);
        for (const double knot:knots)
          if (knot>start)
            {
              next=std::min(next,knot-start);
              break;
            }
        // Clean replay can prescribe the first hold duration at its
        // accepted parent, before any rejected attempt exists.
        if (!discard && t==knots[2])
          {
            std::ifstream file("clean-duration");
            if (file)
              file >> next;
          }
        AssertThrow(next>0 && ++attempts<4096,ExcInternalError());
        material.decision(discard,next);
        return next;
      }

      std::pair<Reaction,double> determine_reaction(const TimeStepInfo &) override
      {
        return {discard ? Reaction::repeat_step : Reaction::advance,next};
      }

    private:
      bool discard=false;
      double next=0;
      unsigned int attempts=0;
  };

  ASPECT_REGISTER_TIME_STEPPING_MODEL(CutTravel,"inclined travel","Private collocated midpoint controller.")
}
