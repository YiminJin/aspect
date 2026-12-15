/* Private horizontal, stationary, elastic test. Included by the scratch
 * assembly unit only. One Simulator per process, no concurrent trials. */
#pragma once
#include <aspect/material_model/rheology/curve_rate_state.h>
#include <fstream>
#include <iomanip>

namespace aspect::GrowingFault::experiment
{
  using System = CohesiveFaultSystem;
  using Law = MaterialModel::Rheology::CurveRateState;

  struct Configuration
  {
    unsigned int columns, edges, order;
    bool cuts, differences;
    std::vector<std::array<double,18>> load;

    Configuration()
    {
      std::ifstream input("case.txt");
      input >> columns >> edges >> order >> cuts >> differences;
      AssertThrow(input && columns%16==0 && order>=4 && edges>0,ExcInternalError());
      std::ifstream data("load.txt");
      load.resize(columns*columns/2);
      for (auto &cell:load)
        for (double &value:cell)
          data >> value;
      AssertThrow(data,ExcInternalError());
    }

    unsigned int size() const
    {
      return 3*columns/4*order;
    }
  };

  const Configuration &config()
  {
    static const Configuration parameters;
    return parameters;
  }

  struct Return
  {
    double rate, force, derivative;
  };

  // Positive direct effect exceeds the evolution effect in this test.
  // Use a bracket even at sign changes and at exponentially small speed.
  Return solve(const Law &law, const double pressure, const double half_step,
               const double age, const double b, const double capacity)
  {
    AssertThrow(capacity>0. && age>0.,ExcInternalError());
    double lo=std::min(0.,b), hi=std::max(0.,b);
    double rate=0.;
    for (unsigned int i=0; i<128; ++i)
      {
        const auto response=law.response(rate,age,half_step,pressure);
        const double error=std::fma(capacity,response.traction,rate-b);
        const double slope=1.+capacity*response.speed_derivative;
        AssertThrow(slope>0.,ExcInternalError());
        if (std::abs(error)<=8.e-16*std::abs(b))
          return {rate,response.traction,response.speed_derivative/slope};
        (error>0. ? hi : lo)=rate;
        const double trial=rate-error/slope;
        rate=trial>lo && trial<hi ? trial : .5*(lo+hi);
      }
    AssertThrow(false, ExcMessage("Signed normal return failed its balance check."));
    return {};
  }

  // The material accept hook consumes this vector once. begin_attempt
  // clears it before a retry. Nodal cases keep the original material path.
  std::vector<double> &trial_rates()
  {
    static std::vector<double> values;
    return values;
  }

  struct Columns
  {
    const Configuration &mesh=config();
    const QGauss<1> line {mesh.order};
    std::vector<double> x, ds, load, capacity, end_load, end_force, age;
    std::vector<Return> stage;
    std::vector<double> labels;
    dealii::Vector<double> nodal_end_force;
    double work;

    unsigned int index(const Point<2> &position, const unsigned int q) const
    {
      const unsigned int column=std::floor(position[0]*mesh.columns);
      const unsigned int k=(column-mesh.columns/8)*mesh.order+q/4;
      AssertThrow(k<x.size() && std::abs(x[k]-position[0])<1.e-13,ExcInternalError());
      return k;
    }

    void reset(const Law &law)
    {
      labels.clear();
      for (const auto &label:law.curve_stations())
        labels.push_back(.125+.75*(label.first_vertex+label.xi)/mesh.edges);
      const auto &ages=law.ages_in_seconds();
      AssertThrow(ages.size()==labels.size() && labels.size()>1,ExcInternalError());
      for (auto *v:
           {
             &x,&ds,&load,&capacity,&end_load,&end_force,&age
           })
        v->assign(mesh.size(),0.);
      stage.resize(x.size());
      work=0.;
      for (unsigned int k=0; k<x.size(); ++k)
        {
          x[k]=.125+(k/mesh.order+line.point(k%mesh.order)[0])/mesh.columns;
          ds[k]=line.weight(k%mesh.order)/mesh.columns;
          age[k]=interpolate_age(ages,x[k]);
        }
    }

    double interpolate_age(const std::vector<double> &ages, const double position) const
    {
      const unsigned int i=std::lower_bound(labels.begin(),labels.end(),position)-labels.begin();
      if (i==0 || i==labels.size())
        return i==0 ? ages.front() : ages.back();
      const double xi=(position-labels[i-1])/(labels[i]-labels[i-1]);
      return (1.-xi)*ages[i-1]+xi*ages[i];
    }

    // Same dy for both integrals and for the derivative in the Newton border.
    // The final load is the independent inventory equation divided by h.
    void add(const unsigned int k, const double area, const double free_rate,
             const double fraction, const double G, const double h,
             const double parent_stress, const double parent_shear, const double shear_increment)
    {
      const double dy=area/ds[k];
      load[k]+=dy*free_rate;
      capacity[k]+=dy*fraction/(G*h);
      end_load[k]+=dy/h*std::fma(fraction,parent_stress/G+2.*shear_increment,
                                 -(1.-fraction)*parent_shear);
    }

    template <class Solution>
    void balance(const System &s, const MaterialFaultTrace<2> &curve,
                 const NodalCohesiveTransfer &transfer, Solution &solution, const bool recover)
    {
      AssertThrow(s.B==1. && !s.distributed,ExcMessage("Only the elastic direct experiment is defined."));
      for (auto *v:
           {
             &load,&capacity,&end_load
           })
        Utilities::MPI::sum(*v,s.comm,*v);
      const auto &law=dynamic_cast<const Law &>(s.material.friction());
      const unsigned int n=transfer.mass.m();
      dealii::Vector<double> rate_moment(n), force_moment(n), inventory(n);
      for (unsigned int k=0; k<x.size(); ++k)
        {
          const auto foot=curve.project(Point<2>(x[k],.25));
          if (mesh.cuts)
            {
              stage[k]=solve(law,s.material.curve_compression(),s.h,age[k],load[k],capacity[k]);
              foot.add_to_vertex_moments(rate_moment,stage[k].rate,ds[k]);
              foot.add_to_vertex_moments(force_moment,stage[k].force,ds[k]);
              end_force[k]=(end_load[k]-2.*stage[k].rate)/capacity[k];
              work+=2.*s.h*ds[k]*stage[k].force*stage[k].rate;
            }
          else
            {
              stage[k]= {foot.interpolate(solution.rates),foot.interpolate(solution.tractions),0.};
              foot.add_to_vertex_moments(inventory,end_load[k],ds[k]);
            }
        }
      if (mesh.cuts)
        {
          // Only the recovered-moment check and the vertex observer use these.
          FullMatrix<double> inverse(transfer.mass);
          inverse.gauss_jordan();
          solution.rates.reinit(n);
          solution.tractions.reinit(n);
          inverse.vmult(solution.rates,rate_moment);
          inverse.vmult(solution.tractions,force_moment);
        }
      else if (recover)
        {
          transfer.mass.vmult(rate_moment,solution.rates);
          inventory.add(-2.,rate_moment);
          FullMatrix<double> inverse(transfer.mobility);
          inverse.gauss_jordan();
          nodal_end_force.reinit(n);
          inverse.vmult(nodal_end_force,inventory);
          for (unsigned int k=0; k<x.size(); ++k)
            end_force[k]=curve.project(Point<2>(x[k],.25)).interpolate(nodal_end_force);
        }
    }

    // A label samples its containing FE column. This is exact for the
    // first quadratic free load. Later steps interpolate native history.
    double at_label(const std::vector<double> &values, const double position) const
    {
      const double coordinate=(position-.125)*mesh.columns;
      const unsigned int cell=std::floor(coordinate);
      double total=0.;
      for (unsigned int j=0; j<mesh.order; ++j)
        {
          double basis=1.;
          for (unsigned int l=0; l<mesh.order; ++l)
            if (l!=j)
              basis*=(coordinate-cell-line.point(l)[0])/(line.point(j)[0]-line.point(l)[0]);
          total+=basis*values[cell*mesh.order+j];
        }
      return total;
    }

    template <class Solution>
    void sample_material(const System &s, const Solution &solution, const std::string &suffix) const
    {
      const auto &law=dynamic_cast<const Law &>(s.material.friction());
      const bool root=Utilities::MPI::this_mpi_process(s.comm)==0;
      std::ofstream out;
      if (root)
        out.open("stations-"+suffix);
      std::vector<double> end_age(labels.size());
      if (mesh.cuts)
        trial_rates().resize(labels.size());
      for (unsigned int i=0; i<labels.size(); ++i)
        {
          const auto &label=law.curve_stations()[i];
          const double b=at_label(load,labels[i]), C=at_label(capacity,labels[i]);
          const double parent=law.ages_in_seconds()[i];
          const double rate=mesh.cuts ? solve(law,s.material.curve_compression(),s.h,parent,b,C).rate
                            : label.interpolate(solution.rates);
          if (mesh.cuts)
            trial_rates()[i]=rate;
          end_age[i]=law.predict_age(rate,parent,2.*s.h);
          const double reaction=law.at_signed_rate(i,rate,s.h,s.material.curve_compression()).traction;
          if (root)
            out << std::setprecision(17) << labels[i] << ' ' << .75*label.weight/mesh.edges << ' '
                << parent << ' ' << b << ' ' << C << ' ' << rate << ' ' << reaction << '\n';
        }
      if (mesh.cuts && root)
        {
          // Instantaneous response at the equilibrated endpoint. The
          // material labels alone carry age. No further age or slip step.
          std::ofstream instant("instant-"+suffix);
          for (unsigned int k=0; k<x.size(); ++k)
            {
              const double theta=interpolate_age(end_age,x[k]);
              const auto traction=[&](const double speed)
              {
                return law.response(speed,theta,0.,s.material.curve_compression()).traction;
              };
              double lo=-128., hi=128.;
              for (unsigned int j=0; j<168; ++j)
                {
                  const double speed=.5*(lo+hi);
                  (traction(speed)<end_force[k] ? lo : hi)=speed;
                }
              const double rate=.5*(lo+hi);
              instant << std::setprecision(17) << theta << ' ' << rate << ' ' << traction(rate) << '\n';
            }
        }
    }
  };

  Columns &columns()
  {
    static Columns result;
    return result;
  }
}
