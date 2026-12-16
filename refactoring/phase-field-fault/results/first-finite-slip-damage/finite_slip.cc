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
      AssertThrow(q>=0. && q<=8.,ExcMessage("Outside the load ramp."));
      const double beta=q<=4 ? .9*q/4 : .9+.1*(q-4)/4;
      return beta/(.9/64);
    }

    double half_duration(const double left, const double right)
    {
      AssertThrow(right>left && !(left<4 && right>4),ExcMessage("Split at the load kink."));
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
      constexpr double ends[]= {1./16,3.5,4.,8.};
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

    void run(const SimulatorAccess<2> &sim)
    {
      const auto &model=dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model());
      const System system(sim,model.cohesive_history(),sim.get_solution());
      const Strip strip(system);
      check_inputs(strip);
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
