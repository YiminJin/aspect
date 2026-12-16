/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "strip.h"

namespace aspect::Postprocess
{
  namespace
  {
    void path(const Strip &strip, const std::string &mode, const unsigned int parts)
    {
      const std::string name=std::to_string(strip.nx)+"-"+mode+"-"+std::to_string(parts);
      std::ofstream out(name+".bin",std::ios::binary);
      const bool frozen=mode=="frozen";
      const double h=mode=="locked" || frozen ? 0. : strip.system.h/parts;
      const bool check=parts==1 && !frozen && mode.find("hold")!=0;
      State accepted=strip.parent;
      if (mode=="retry")
        {
          // Inject a singular endpoint trial after both private solves.
          // No field or counter from the rejected attempt can be published.
          const auto half=solve(strip,accepted,.5,strip.system.h,nullptr,"reject-mid",false,false);
          auto end=solve(strip,accepted,1.,strip.system.h,&half,"reject-end",false,false);
          // Saturate an intact interior cell so every native point would
          // have H = infinity. The coefficient check precedes division.
          for (unsigned int i=0; i<9; ++i)
            {
              const auto row=strip.phase_order[9*strip.nx+i];
              AssertThrow(strip.initial_phase[row]==0 && !strip.outer[row],ExcInternalError());
              end.state.fields[row]=1.;
            }
          try
            {
              strip.assemble(accepted,end.state.fields,1.,strip.system.h,half.response,false);
              throw std::runtime_error("Singular endpoint passed.");
            }
          catch (const std::domain_error &error)
            {
              std::cout << "Rejected private trial: " << error.what() << std::endl;
            }
        }

      for (unsigned int k=1; k<=parts; ++k)
        {
          const auto step=name+"-"+std::to_string(k);
          std::optional<Stage> midpoint;
          if (h>0)
            midpoint=solve(strip,accepted,(k-.5)/parts,h,nullptr,step+"-m",false,check);
          auto end=solve(strip,accepted,double(k)/parts,h,midpoint ? &*midpoint : nullptr,step+"-e",frozen,check);
          if (midpoint)
            record(strip,*midpoint,out);
          record(strip,end,out);
          accepted=std::move(end.state);
        }
      std::cout << "Completed private path " << name << std::endl;
    }

    void run(const SimulatorAccess<2> &sim)
    {
      const auto &model=dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model());
      const System system(sim,model.cohesive_history(),sim.get_solution());
      const Strip strip(system);
      std::ifstream jobs("jobs.txt");
      std::string mode;
      unsigned int parts;
      while (jobs>>mode>>parts)
        {
          AssertThrow(parts>0 && parts<=8,ExcInternalError());
          path(strip,mode,parts);
        }
      AssertThrow(jobs.eof() && system.material.history().step==0,ExcInternalError());
    }
  }

  template <int dim>
  class FirstDamage : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      void initialize() override
      {
        if constexpr (dim==2)
          this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &)
          {
            if (this->get_timestep_number()==1)
              run(*this);
          });
      }

      std::pair<std::string,std::string> execute(TableHandler &) override
      {
        return {"",""};
      }
  };
  ASPECT_REGISTER_POSTPROCESSOR(FirstDamage,"first damage","Private test on the untouched stationary parent.")
}
