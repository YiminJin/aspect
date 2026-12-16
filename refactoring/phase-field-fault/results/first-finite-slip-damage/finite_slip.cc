/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "../first-coupled-damage-increment/strip.h"

namespace aspect::Postprocess
{
  namespace
  {
    // Times in the experiment schedule are dimensionless multiples of D.
    constexpr double D=1./1024;

    double load_multiplier(const double q)
    {
      AssertThrow(q>=0. && q<=13.,ExcMessage("Outside the load cycle."));
      const double beta=q<=4 ? .9*q/4 : q<=8 ? .9+.1*(q-4)/4 : q<=9 ? 1. : (13-q)/4;
      return beta/(.9/64);
    }

    double half_duration(const double left, const double right, const bool hold=false)
    {
      AssertThrow(right>left,ExcMessage("Nonpositive step."));
      if (!hold)
        for (const double kink :
        {
          4.,8.,9.
        })
      AssertThrow(!(left<kink && right>kink),ExcMessage("Split at the load kink."));
      return D*(right-left)/2;
    }

    // Retain the reviewed 16-evaluation failure as a negative control.
    double zero_start_rate(const Strip &strip, const double force, const double age)
    {
      double speed=0;
      for (unsigned int iteration=0; iteration<16; ++iteration)
        {
          const auto r=strip.law.signed_response(speed,age,0.,strip.system.material.curve_compression());
          // Resolve even the sign of a nanopascal residual from the donor.
          if (r.traction==force || (iteration>0 && std::abs(r.traction-force)<1.e-8))
            return speed;
          speed+=(force-r.traction)/r.speed_derivative;
        }
      throw std::runtime_error("Endpoint friction inversion failed.");
    }

    void check_inputs(const Strip &strip)
    {
      const auto &s=strip.system;
      std::ofstream rates("inversion.csv");
      rates << "force,age,rate,residual,zero_start_failed\n" << std::setprecision(17);
      constexpr double forces[]= {0.,1.064e-9,917830.,20.e6,40.e6,52.5e6,60.e6};
      constexpr double signs[]= {-1.,1.};
      constexpr double ages[]= {1.,.985};
      for (const auto age : ages)
        for (const auto sign : signs)
          for (const auto magnitude : forces)
            {
              const double f=sign*magnitude;
              const double v=diagnostic_rate(strip,f,age);
              bool failed=false;
              try
                {
                  zero_start_rate(strip,f,age);
                }
              catch (const std::runtime_error &)
                {
                  failed=true;
                }
              const auto r=strip.law.signed_response(v,age,0.,s.material.curve_compression());
              rates << f << ',' << age << ',' << v << ',' << r.traction-f << ',' << failed << '\n';
            }

      Values load(s.phase_begin);
      for (const auto &element : strip.elements)
        {
          const auto &cell=element.mechanics;
          for (const auto i : cell.velocity_shapes)
            load[cell.indices[i]]+=cell.endpoint_load[i];
        }
      std::ofstream sample("load.csv");
      sample << std::setprecision(17);
      constexpr double ends[]= {1./16,3.5,4.,8.,9.,13.};
      double left=0;
      for (const auto right : ends)
        {
          const double times[]= {(left+right)/2,right};
          for (const double time : times)
            {
              sample << time << ',' << half_duration(left,right);
              for (const auto row : strip.mechanics_order)
                sample << ',' << load_multiplier(time)*load[row];
              sample << '\n';
            }
          left=right;
        }
      AssertThrow(sample.good() && rates.good(),ExcMessage("Failed input checks."));
    }

    // Same executable and native layout only. Keep the preceding midpoint
    // for extrapolation, separate from the physical endpoint and its clock.
    struct Checkpoint
    {
      double q=0, width=0;
      State accepted;
      Values preceding;
    };

    void save(const Strip &strip, const Checkpoint &point, const std::string &name)
    {
      const auto temporary=name+".partial";
      std::ofstream file(temporary,std::ios::binary);
      file << strip.nx << ' ' << std::setprecision(17) << strip.law.direct_effect
           << ' ' << point.q << ' ' << point.width << '\n';
      const auto write=[&](const auto &values)
      {
        file.write(reinterpret_cast<const char *>(values.data()),values.size()*sizeof(values.front()));
      };
      write(point.accepted.fields);
      write(point.accepted.stations);
      write(point.accepted.stress);
      write(point.accepted.shear);
      write(point.accepted.variation);
      write(point.preceding);
      file.close();
      AssertThrow(file.good() && std::rename(temporary.c_str(),name.c_str())==0,
                  ExcMessage("Could not publish continuation."));
    }

    Checkpoint restore(const Strip &strip, const std::string &name, const double q)
    {
      Checkpoint point {0,0,strip.parent,strip.parent.fields};
      if (q==0)
        {
          AssertThrow(name=="donor",ExcInternalError());
          return point;
        }
      std::ifstream file(name+".state",std::ios::binary);
      unsigned int nx;
      double a;
      file >> nx >> a >> point.q >> point.width;
      AssertThrow(file.good() && file.get()=='\n' && nx==strip.nx && a==strip.law.direct_effect && point.q==q,
                  ExcMessage("Mismatched parent "+name));
      const auto read=[&](auto &values)
      {
        file.read(reinterpret_cast<char *>(values.data()),values.size()*sizeof(values.front()));
      };
      read(point.accepted.fields);
      read(point.accepted.stations);
      read(point.accepted.stress);
      read(point.accepted.shear);
      read(point.accepted.variation);
      read(point.preceding);
      AssertThrow(file.good() && file.peek()==EOF,ExcMessage("Incomplete checkpoint."));
      return point;
    }

    // Extrapolate the preceding two equilibria for a numerical guess only.
    // A held phase stays exactly at the fork. Reclassify every lower row.
    Values predict(const Strip &strip,
                   const Values &previous,
                   const Values &earlier,
                   const double ratio,
                   const bool frozen)
    {
      Values x=previous;
      for (const auto i : strip.mechanics_order)
        x[i]+=ratio*(previous[i]-earlier[i]);
      if (!frozen)
        for (const auto i : strip.phase_order)
          x[i]+=ratio*std::max(0.,previous[i]-earlier[i]);
      return x;
    }

    void age_at_rest(Stage &stage,const double elapsed)
    {
      for (auto &station : stage.state.stations)
        {
          station.midpoint_age=station.age+elapsed/2;
          station.age+=elapsed;
          station.rate=0;
        }
    }

    // As in 16A, test rejection with an inadmissible endpoint after
    // computing both equilibria. Only private trial data can be destroyed.
    void reject(const Strip &strip,
                const State &old,
                const double load,
                const double h,
                const Stage &mid,
                Stage &end)
    {
      for (unsigned int i=0; i<9; ++i)
        {
          const auto row=strip.phase_order[9*strip.nx+i];
          AssertThrow(strip.initial_phase[row]==0 && !strip.outer[row],ExcInternalError());
          end.state.fields[row]=1.;
        }
      try
        {
          strip.assemble(old,end.state.fields,load,h,mid.response,false);
          throw std::runtime_error("Singular endpoint passed.");
        }
      catch (const std::domain_error &error)
        {
          std::ofstream("rejected") << error.what() << std::endl;
        }
    }

    void continue_strip(const Strip &strip, std::istream &tasks, const bool resolved)
    {
      std::string parent,step,mode;
      double left,right;
      bool reached=false;
      while (tasks >> parent >> step >> mode >> left >> right)
        {
          if (reached && mode=="coupled")
            continue;
          const auto point=restore(strip,parent,left);
          const auto &old=point.accepted;
          const bool frozen=mode=="frozen";
          const bool locked=mode=="locked";
          // For a hold, the force vector is the one at the incoming clock,
          // even if the elapsed time takes us through a ramp corner.
          double fork=-1.;
          bool tangent=false;
          if (resolved)
            {
              tasks >> fork >> tangent;
              AssertThrow(tasks.good() && fork<=left,ExcMessage("Bad hold origin."));
            }
          const bool hold=fork>=0.;
          const double half=half_duration(left,right,hold);
          const double h=locked ? 0. : half;
          const double load=load_multiplier(hold ? fork : right);
          const double center=load_multiplier(hold ? fork : (left+right)/2);
          const bool check=resolved ? tangent : right==3.75 && mode=="coupled";
          if (resolved)
            std::ofstream("loads.csv",std::ios::app) << std::setprecision(17)
                                                     << step << ',' << center << ',' << load << ',' << half << std::endl;
          const auto guess=predict(strip,old.fields,point.preceding,point.width ? (right-left)/point.width : 0.,frozen);
          auto mid=solve(strip,old,center,h,nullptr,step+"-m",frozen,check,guess);
          auto end=solve(strip,old,load,h,&mid,step+"-e",frozen,check,predict(strip,mid.state.fields,old.fields,1.,frozen));
          if (locked)
            {
              age_at_rest(mid,half);
              age_at_rest(end,2*half);
            }
          if (mode=="reject")
            {
              reject(strip,old,load,h,mid,end);
              continue;
            }
          double speed=0,travel=0;
          for (const auto &station : end.state.stations)
            {
              speed=std::max(speed,std::abs(double(station.rate)));
              travel=std::max(travel,double(station.travel));
            }
          std::ofstream out(step+".bin",std::ios::binary);
          record(strip,mid,out);
          record(strip,end,out);
          out.close();
          AssertThrow(out.good(),ExcMessage("Failed staging records."));
          if (!resolved && mode=="coupled" && travel>=1.e-8)
            reached=true;
          if (!reached || mode!="coupled")
            save(strip, {right,right-left,std::move(end.state),std::move(mid.state.fields)},step+".state");
          std::ofstream("progress",std::ios::app) << std::setprecision(17)
                                                  << step << ' ' << left << ' ' << right << ' '
                                                  << speed << ' ' << travel << std::endl;
        }
      AssertThrow(tasks.eof() && strip.system.material.history().step==0,ExcInternalError());
    }

    void run(const SimulatorAccess<2> &sim)
    {
      const auto &model=dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model());
      const System system(sim,model.cohesive_history(),sim.get_solution());
      const Strip strip(system);
      check_inputs(strip);
      std::ifstream tasks("task");
      std::string action;
      tasks >> action;
      if (action=="advance" || action=="resolved")
        continue_strip(strip,tasks,action=="resolved");
      else
        AssertThrow(action=="check",ExcInternalError());
    }
  }

  template <int dim>
  class FiniteSlip : public Interface<dim>, public SimulatorAccess<dim>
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
  ASPECT_REGISTER_POSTPROCESSOR(FiniteSlip,"finite slip","Check the first coupled finite-slip interval.")
}
