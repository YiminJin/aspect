/* Private, fixed, invariant elastic section only. Inserted in the scratch
 * assembly unit. The Newton solve and its physical convergence tests stand. */
#pragma once
#include <aspect/material_model/rheology/curve_rate_state.h>
#include <fstream>
#include <iomanip>

namespace aspect::GrowingFault::experiment
{
  // Single Simulator per process in the test executable. This scratch vector
  // belongs to the trial. begin_attempt discards it even on a shorter retry.
  std::vector<double> &trial_rates()
  {
    static std::vector<double> values;
    return values;
  }

  struct Recovery
  {
    bool equilibrate=false;
    double force=0.;
  };

  template <class Trials, class Solution>
  Recovery prepare(const CohesiveFaultSystem &system, const Trials &trials,
                   const Solution &solution, const Stress &plane)
  {
    const bool equilibrate=std::ifstream("equilibrium").good();
    const bool stations=std::ifstream("stations").good();
    if (!equilibrate && !stations)
      return {};
    const auto &material=system.material;
    const auto &law=dynamic_cast<const MaterialModel::Rheology::CurveRateState &>(material.friction());
    const auto &labels=law.curve_stations();
    AssertThrow(system.B==1. && solution.rates.size()==2 && labels.size()>0,
                ExcMessage("The signed slab needs one elastic segment."));
    const auto curve=material.curve_at(system.sim.get_time()-system.h);
    const double left=curve.labels().front().position[0], right=curve.labels().back().position[0];
    const double G=system.G, h=system.h, pressure=material.curve_compression();
    const double midpoint_rate=(solution.rates[0]+solution.rates[1])/2.;
    const double midpoint_force=(solution.tractions[0]+solution.tractions[1])/2.;
    // Reconstruct 2Z:P from the parent and actual Q2 wall solve. Test the
    // constant line mode with the physical bulk area. Shift the moments
    // by the midpoint reaction to resolve small increments.
    long double shifted=0., compliance=0., inventory=0.;
    std::vector<double> sums(2*labels.size());
    const QGauss<1> rule(8);
    for (const auto &[id,cell]:system.cells)
      {
        const auto &old=material.transported_parent(id);
        const auto &stage=trials.at(id);
        AssertThrow(stage.size()==64,ExcInternalError());
        const double dx=(cell.points[56].position[0]-cell.points[0].position[0])/
                        (rule.point(7)[0]-rule.point(0)[0]);
        const double origin=cell.points[0].position[0]-dx*rule.point(0)[0];
        for (unsigned int q=0; q<stage.size(); ++q)
          {
            const double weight=cell.points[q].area;
            const double a=2.*(old[q].cohesive_strain*plane);
            const auto d=material.maxwell().degradation(stage[q].phase);
            const double resolved=(old[q].stress*plane)+4.*G*(stage[q].strain_increment*plane);
            shifted+=weight*std::fma(d.fraction(),resolved-midpoint_force,-G*d.locked_fraction()*a);
            compliance+=weight*d.fraction();
            inventory+=weight*a;
          }
        if (!stations)
          continue;
        // At each fixed material x interpolate the actual FE strain
        // increment, quadratic at most in x. The accepted slab and phase
        // are invariant in x. The eight y sites remain the native Q8 rule.
        for (unsigned int i=0; i<labels.size(); ++i)
          {
            const double x=left+(right-left)*labels[i].xi;
            if (x<origin || x>=origin+dx)
              continue;
            std::array<double,8> shape;
            for (unsigned int j=0; j<8; ++j)
              {
                shape[j]=1.;
                for (unsigned int k=0; k<8; ++k)
                  if (j!=k)
                    shape[j]*=(x-cell.points[8*k].position[0])/
                              (cell.points[8*j].position[0]-cell.points[8*k].position[0]);
              }
            for (unsigned int k=0; k<8; ++k)
              {
                Stress strain;
                for (unsigned int j=0; j<8; ++j)
                  strain+=shape[j]*stage[8*j+k].strain_increment;
                const auto free=material.maxwell().response(old[k],strain,stage[k].phase,h,plane,0.);
                const double dz=cell.points[k].area/(dx*rule.weight(0));
                sums[2*i]+=dz*free.rate;
                sums[2*i+1]+=dz*free.fraction/(G*h);
              }
          }
      }
    const auto comm=system.comm;
    const double capacity=Utilities::MPI::sum(static_cast<double>(compliance),comm);
    AssertThrow(capacity>0.,ExcMessage("No mobile support for the one-mode solve."));
    const double moment=Utilities::MPI::sum(static_cast<double>(shifted),comm);
    const double end_force=midpoint_force+(moment-2.*h*G*(right-left)*midpoint_rate)/capacity;
    const double U=Utilities::MPI::sum(static_cast<double>(inventory),comm)/(right-left);
    double rate_error=0., force_error=0., power=0.;
    if (stations)
      {
        Utilities::MPI::sum(sums,comm,sums);
        trial_rates().resize(labels.size());
        for (unsigned int i=0; i<labels.size(); ++i)
          {
            const double load=sums[2*i], mobility=sums[2*i+1];
            double low=std::min(0.,load), high=std::max(0.,load);
            for (unsigned int j=0; j<96; ++j)
              {
                const double v=.5*(low+high);
                const double f=law.at_signed_rate(i,v,h,pressure).traction;
                if (v+mobility*f>load)
                  high=v;
                else
                  low=v;
              }
            const double v=trial_rates()[i]=.5*(low+high);
            const double f=law.at_signed_rate(i,v,h,pressure).traction;
            rate_error=std::max(rate_error,std::abs(v-labels[i].interpolate(solution.rates)));
            force_error=std::max(force_error,std::abs(f-labels[i].interpolate(solution.tractions)));
            power+=labels[i].weight*v*f;
          }
        AssertThrow(rate_error<1.e-10 && force_error<1.e-7,ExcMessage("Off-grid reaction disagrees with the invariant mechanical solve."));
      }
    const double theta=law.predict_age(midpoint_rate,law.ages_in_seconds()[0],2.*h);
    double low=-1., high=1.;
    for (unsigned int i=0; i<120; ++i)
      {
        const double v=.5*(low+high);
        if (law.response(v,theta,0.,pressure).traction>end_force)
          high=v;
        else
          low=v;
      }
    const double instant=.5*(low+high);
    AssertThrow(std::abs(law.response(instant,theta,0.,pressure).traction-end_force)<1.e-10,
                ExcMessage("Instantaneous end speed outside fixture range."));
    if (Utilities::MPI::this_mpi_process(comm)==0)
      std::ofstream("trial.txt",std::ios::app) << std::setprecision(17)
                                               << h << ' ' << U << ' ' << midpoint_rate << ' ' << midpoint_force << ' '
                                               << end_force << ' ' << instant << ' ' << theta << ' ' << rate_error << ' '
                                               << force_error << ' ' << power << ' ' << capacity << '\n';
    return {equilibrate,end_force};
  }
}
