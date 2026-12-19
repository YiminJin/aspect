/* Test-only observers. Load this library in place of the example plugin. */
#include "loading.cc"
#include "assembly.h"
#include <fstream>

namespace aspect::GrowingFault::Audit
{
  // Compare actual A - B C actions to differences of independent residual
  // evaluations. Keep the active rows fixed, including one outward release.
  void check(Equilibrium &stage, const SectionEquilibrium &equilibrium, std::ostream &out)
  {
    auto &p=stage.problem;
    const auto &s=stage.s;
    stage.state=equilibrium;
    stage.classify();
    const auto active=stage.free;
    for (unsigned int mode=0; mode<3; ++mode)
      {
        stage.state=equilibrium;
        stage.evaluate();
        stage.free=active;
        Field direction(s.n);
        if (mode==0)
          for (unsigned int i=0; i<s.nv; ++i)
            if (!p.constrained(i))
              direction[i]=1.e-6*std::sin(i*.037);
        if (mode==1)
          for (unsigned int j=0; j<active.size(); ++j)
            if (active[j])
              direction[s.phase_begin+j]=std::min(.002L,equilibrium.phase[j]-stage.previous.phase[j])*std::cos(.712*j);
        if (mode==2)
          {
            unsigned int row=numbers::invalid_unsigned_int;
            for (unsigned int j=0; j<active.size(); ++j)
              if (p.permitted[j/9%p.nx] && p.surface.interior[j] && !active[j] && equilibrium.phase[j]==0 &&
                  (row==numbers::invalid_unsigned_int || equilibrium.reaction[j]<equilibrium.reaction[row]))
                row=j;
            AssertThrow(row!=numbers::invalid_unsigned_int,ExcInternalError());
            stage.free[row]=true;
            direction[s.phase_begin+row]=.001L;
          }

        Field scale;
        std::map<Row,double> fixed;
        const auto matrix=stage.linearization(scale,fixed);
        Field action(s.n+s.friction_dofs);
        for (const auto &[ij,value] : matrix.jacobian)
          if (ij.second<s.n)
            action[ij.first]+=value*direction[p.physical[ij.second]]/scale[ij.second];
        for (const auto &[ij,value] : matrix.jacobian)
          if (ij.second>=s.n)
            action[ij.first]-=value*action[ij.second];

        const auto residual=[&](long double step)
        {
          stage.state=equilibrium;
          for (unsigned int i=0; i<s.phase_begin; ++i)
            stage.state.mixed[i]+=step*direction[i];
          for (unsigned int i=0; i<active.size(); ++i)
            stage.state.phase[i]+=step*direction[s.phase_begin+i];
          stage.evaluate();
          Field values=stage.residual;
          for (const auto entry : stage.state.reaction)
            values.push_back(entry/s.G);
          return values;
        };
        const auto zero=residual(0);
        for (const auto epsilon :
        {
          2.e-4L,2.e-5L
        })
        {
          const auto plus=residual(epsilon), other=residual(mode==2 ? 2*epsilon : -epsilon);
          long double error[2]= {},norm[2]= {};
          for (Row i=0; i<s.n; ++i)
            if (!fixed.count(i))
              {
                const auto j=p.physical[i], block=unsigned(i>=s.phase_begin);
                const auto difference=(mode==2 ? 4*plus[j]-3*zero[j]-other[j] : plus[j]-other[j])/(2*epsilon);
                error[block]=std::max(error[block],std::abs(difference-action[i]/scale[i]));
                norm[block]=std::max(norm[block],std::abs(action[i]/scale[i]));
              }
          out << stage.midpoint << ' ' << mode << ' ' << epsilon << ' '
              << error[0]/norm[0] << ' ' << error[1]/norm[1] << ' ' << norm[0] << ' ' << norm[1] << std::endl;
        }
      }
  }

  void signed_cuts(const Problem &p, std::ostream &out)
  {
    const auto &law=p.law;
    for (const double rate :
    {
      -1.,-1.e-8,0.,1.e-8,1.
    })
    {
      const double C=1.e-12, age=1., h=1.e-8;
      const auto expected=law.signed_response(rate,age,h,p.compression);
      const auto result=solve_signed_cut(law,p.compression,age,h,C,h*rate+C*expected.traction);
      const double slope=expected.speed_derivative;
      AssertThrow(slope>0 && std::abs(double(result.rate)-rate)<1.e-12 &&
                  std::abs(double(result.traction_derivative)*(C+h/slope)-1)<1.e-12,
                  ExcMessage("Signed section slope or force mismatch."));
      out << rate << ' ' << double(result.rate) << ' ' << double(result.traction) << ' ' << slope << std::endl;
    }
  }
}

namespace aspect::TimeStepping
{
  template <int dim>
  class CheckGrowth : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override
      {
        if constexpr (dim==2)
          {
            using namespace GrowingFault::Audit;
            const auto &material=dynamic_cast<const MaterialModel::FiniteSeed<dim> &>(this->get_material_model()).cohesive_history();
            if (const auto *endpoint=material.staged_endpoint())
              {
                const auto &pair=*endpoint->stationary->growth;
                const System system(*this,material,this->get_solution());
                Problem p(system);
                // At proposal time ASPECT already has the midpoint velocity
                // and pressure and the endpoint DG coefficients. Compare all
                // owned rows, including nonzero boundary values and the pin.
                std::array<long double,3> error{};
                for (const auto i : system.owned)
                  {
                    const auto j=p.physical[i];
                    const auto &mid=pair.midpoint.mixed;
                    const auto &old=p.old.endpoint.mixed;
                    if (i<system.nv)
                      {
                        const auto velocity=(mid[j]-old[j])/system.h+p.lift(j);
                        error[0]=std::max(error[0],std::abs(velocity-this->get_solution()[i]));
                      }
                    else if (i<system.phase_begin)
                      error[1]=std::max(error[1],std::abs(system.G*mid[j]-this->get_solution()[i]));
                    else
                      {
                        const auto value=this->get_solution()[system.solution_phase_begin+i-system.phase_begin];
                        error[2]=std::max(error[2],std::abs(pair.endpoint.phase[j-system.phase_begin]-value));
                      }
                  }
                std::ofstream fields(this->get_output_directory()+"fields.txt");
                fields << error[0] << ' ' << error[1] << ' ' << error[2] << std::endl;
                AssertThrow(error[0]<1.e-12 && error[1]<1.e-5 && error[2]<1.e-14,
                            ExcMessage("ASPECT solution differs from the native growth pair."));
                std::ofstream fd(this->get_output_directory()+"fd.txt");
                Equilibrium middle(p,endpoint->time,nullptr), end(p,endpoint->time,&pair.midpoint);
                check(middle,pair.midpoint,fd);
                check(end,pair.endpoint,fd);
                std::ofstream response(this->get_output_directory()+"signed.txt");
                signed_cuts(p,response);
              }
          }
        return std::numeric_limits<double>::max();
      }
  };

  template <int dim>
  class VetoGrowth : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override
      {
        return std::numeric_limits<double>::max();
      }

      std::pair<Reaction,double> determine_reaction(const TimeStepInfo &) override
      {
        const auto &material=dynamic_cast<const MaterialModel::FiniteSeed<dim> &>(this->get_material_model()).cohesive_history();
        if (const auto *endpoint=material.staged_endpoint())
          {
            const auto &trial=*endpoint->stationary->growth;
            const auto &old=*material.history().stationary->growth;
            if (trial.retry_duration==0 && (!trial.pending.empty() || !old.pending.empty()))
              {
                const auto step=endpoint->step;
                const bool veto=discarded.insert(step).second;
                if (!Utilities::MPI::this_mpi_process(this->get_mpi_communicator()))
                  {
                    const auto prefix=this->get_output_directory()+std::to_string(step);
                    write_pair(prefix+(veto ? "-before.bin" : "-after.bin"),old);
                    if (veto)
                      write_pair(prefix+"-discarded.bin",trial);
                  }
                if (veto)
                  return {Reaction::repeat_step,this->get_timestep()};
              }
          }
        return {Reaction::advance,std::numeric_limits<double>::max()};
      }
    private:
      std::set<unsigned int> discarded;
  };

  ASPECT_REGISTER_TIME_STEPPING_MODEL(CheckGrowth,"check growth","Fixed-row tangent observer.")
  ASPECT_REGISTER_TIME_STEPPING_MODEL(VetoGrowth,"veto growth","Discard the grant and the following pair once each.")
}
