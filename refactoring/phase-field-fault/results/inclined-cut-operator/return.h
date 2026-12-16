// Private fixed-band constitutive return. Keep section arithmetic and
// material history in binary128 until scattering to the double FE vector.
#pragma once
#include "../normal-cut-signed-work/arithmetic.h"
#include <memory>

namespace inclined
{
  using namespace aspect::GrowingFault::precision;
#include "aging.h"

  using Wide=std::vector<Real>;
  constexpr Real F=Real(fraction);
  constexpr Real compliance=F/G;
  constexpr Real shear0=compliance *initial_stress/(1-F);

  void collect(Wide &values)
  {
    const unsigned int n=values.size();
    const unsigned int ranks=Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
    if (ranks==1)
      return;
    Wide parts(n*ranks);
    AssertThrowMPI(MPI_Allgather(values.data(),n*sizeof(Real),MPI_BYTE,
                                 parts.data(),n*sizeof(Real),MPI_BYTE,MPI_COMM_WORLD));
    std::fill(values.begin(),values.end(),0);
    for (unsigned int i=0; i<parts.size(); ++i)
      values[i%n]+=parts[i];
  }

  // Physical native history by stable ray, segment, Gauss point.
  struct History
  {
    Real stress=initial_stress, shear=shear0, travel=0;
  };

  struct Label
  {
    Real age, inventory=0, slip=0, travel=0;
  };

  // Integrals use the physical normal measure only.
  struct Moments
  {
    Wide c, increment, variation;

    Moments(const Mesh &mesh, const Rays &rays, const std::vector<Sample> &points)
      : c(rays.s.size()), increment(c.size()), variation(c.size())
    {
      for (const auto &p : points)
        {
          c[p.ray]+=p.dr*compliance;
          increment[p.ray]+=p.dr*F*mesh.strain(p,mesh.field.shape);
          variation[p.ray]+=p.dr*F*mesh.strain(p,mesh.field.direction);
        }
      collect(c);
      collect(increment);
      collect(variation);
    }
  };

  struct Response
  {
    Real v, f, age, dv, df, frozen, age_action;
  };

  // For the station solve only, the local age argument is incoming.
  inline Response station(const Real free, const Real c, const Real h,
                          const Real age, const Real variation)
  {
    const auto stage=balance(free/h,c/h,age,h);
    const auto mid=advance(age,stage.speed,h);
    const auto r=partials(stage.speed,mid.age);
    const Real slope=r.speed+r.age*mid.speed_derivative;
    AssertThrow(mid.age>0 && h+c*slope>0,ExcInternalError());
    const Real dv=variation/(h+c*slope);
    return {stage.speed,stage.force,mid.age,dv,slope*dv,0,mid.speed_derivative*dv};
  }

  inline Response mechanical(const Real free, const Real c, const Real h,
                             const Real T, const Real dT, const Real variation)
  {
    // The age has already advanced by h. Use instantaneous signed A.
    const auto stage=balance(free/h,c/h,T,0);
    const auto r=partials(stage.speed,T);
    const Real denom=h+c*r.speed;
    const Real dv=(variation-c*r.age*dT)/denom;
    return {stage.speed,stage.force,T,dv,r.speed *dv+r.age*dT,r.speed *variation/denom,dT};
  }

  struct Trial
  {
    Values correction,tangent,omitted;
    std::vector<Response> labels,cuts;

    Trial(unsigned int size,unsigned int n,unsigned int m)
      : correction(size),tangent(size),omitted(size),labels(n),cuts(m)
    {}
  };

  struct BandOperator
  {
    const Mesh &mesh;
    const Rays &cuts;
    const std::vector<Sample> &points;
    const Moments native;
    std::unique_ptr<Rays> separate;
    std::unique_ptr<Moments> off_grid;
    std::vector<History> history;
    std::vector<Label> labels;
    const Real h;
    unsigned int extra_points=0;
    Wide parent;
    Real collocated=0, collocated_slope=0, inventory_error=0;

    BandOperator(const Case &test, const Mesh &mesh, const Rays &cuts,
                 const std::vector<Sample> &points, const Real half_step)
      : mesh(mesh), cuts(cuts), points(points), native(mesh,cuts,points),
        history(points.size()),h(half_step),parent(cuts.s.size())
    {
      if (test.stations)
        {
          // Eight material edges with equal numbers of Q8 panels.
          AssertThrow(test.stations%64==0,ExcInternalError());
          separate=std::make_unique<Rays>(mesh.frame,test.stations/8,8);
          extra_points=separate->size;
          off_grid=std::make_unique<Moments>(mesh,*separate,mesh.samples(*separate));
        }
      for (const double s : coordinates())
        labels.push_back({1+.4*std::sin(10*numbers::PI*(s+half_length)/(2*half_length))});
    }

    const Values &coordinates() const
    {
      return separate ? separate->s : cuts.s;
    }

    const Moments &stations() const
    {
      return off_grid ? *off_grid : native;
    }

    void gather_parent()
    {
      std::fill(parent.begin(),parent.end(),0);
      for (unsigned int j=0; j<points.size(); ++j)
        {
          const auto &p=points[j];
          const auto &a=history[j];
          parent[p.ray]+=p.dr*(F*(a.stress/G+a.shear)-a.shear);
        }
      collect(parent);
    }

    Real interpolate(const std::vector<Response> &stages, const unsigned int k,
                     Real Response::*value) const
    {
      if (!separate)
        return stages[k].*value;
      const auto &x=separate->s;
      const double s=cuts.s[k];
      const unsigned int j=std::lower_bound(x.begin(),x.end(),s)-x.begin();
      if (!j || j==x.size())
        return (j ? stages.back() : stages.front()).*value;
      const Real weight=(Real(s)-x[j-1])/(x[j]-x[j-1]);
      return (1-weight)*(stages[j-1].*value)+weight*(stages[j].*value);
    }

    // All evaluations in one step read exactly the same accepted parent.
    Trial evaluate(const Real stage, const Real perturbation=0) const
    {
      Trial trial(mesh.dofs.n_dofs(),labels.size(),parent.size());
      const auto &m=stations();
      for (unsigned int i=0; i<labels.size(); ++i)
        {
          const Real start=separate ? labels[i].inventory : parent[i];
          const Real free=start+stage*m.increment[i]+perturbation*m.variation[i];
          trial.labels[i]=station(free,m.c[i],h,labels[i].age,m.variation[i]);
        }
      for (unsigned int k=0; k<parent.size(); ++k)
        {
          const Real T=interpolate(trial.labels,k,&Response::age);
          const Real dT=interpolate(trial.labels,k,&Response::age_action);
          const Real free=parent[k]+stage*native.increment[k]+perturbation*native.variation[k];
          trial.cuts[k]=mechanical(free,native.c[k],h,T,dT,native.variation[k]);
        }
      for (unsigned int j=0; j<points.size(); ++j)
        {
          const auto &p=points[j];
          const auto &a=history[j];
          const auto &cut=trial.cuts[p.ray];
          const Real variation=mesh.strain(p,mesh.field.direction);
          const Real gamma=stage*mesh.strain(p,mesh.field.shape)+perturbation*variation;
          const Real slip=F*((a.stress-cut.f)/G+a.shear+gamma)-a.shear;
          const Real weight=-Real(cuts.ds[p.ray])*p.dr;
          // Exactly one correction to intact elasticity. Include accepted
          // slip in parent stress, with no variation during differentiation.
          mesh.add(trial.correction,p,weight*(a.shear-shear0+slip));
          mesh.add(trial.tangent,p,weight*F*(variation-cut.df/G));
          mesh.add(trial.omitted,p,weight*F*(variation-cut.frozen/G));
        }
      for (auto *row :
           {
             &trial.correction,&trial.tangent,&trial.omitted
           })
        {
          sum(*row);
          for (const auto &line : mesh.constraints.get_lines())
            (*row)[line.index]=0.;
        }
      return trial;
    }

    void publish(const Trial &trial, Real stage, unsigned int step,
                 std::ostream &report, std::ostream &cut_log, std::ostream &label_log, bool save);
  };
}

namespace inclined
{
  void BandOperator::publish(const Trial &trial, Real stage, unsigned int step,
                             std::ostream &report, std::ostream &cut_log, std::ostream &label_log, bool save)
  {
    const bool writing=Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)==0;
    const auto &m=stations();
    Real work=0, transpose=0, cut_rate=0, label_rate=0, inventory=0, balance_error=0;
    unsigned int diagnostic=0;
    Real largest=0;
    for (unsigned int k=0; k<parent.size(); ++k)
      {
        const auto &r=trial.cuts[k];
        const Real power=cuts.ds[k]*r.f*r.v;
        if (fabsq(power)>largest)
          {
            largest=fabsq(power);
            diagnostic=k;
          }
        work+=2*h*power;
        transpose+=cuts.ds[k]*r.f*native.variation[k];
        cut_rate=fmaxq(cut_rate,fabsq(r.v));
      }
    // Native section inventory and work, kept separate from line sums.
    Wide area(6), speed(parent.size()), end(parent.size()), travel(parent.size());
    Real local_error=0;
    auto pending=history;
    const auto &segments=cuts.cells;
    unsigned int first=cuts.size;
    for (const auto &cell : segments)
      for (const auto &p : cell)
        if (p.ray==diagnostic)
          first=std::min(first,p.id);
    for (unsigned int j=0; j<points.size(); ++j)
      {
        const auto &p=points[j];
        const auto &a=history[j];
        auto &b=pending[j];
        const unsigned int k=p.ray;
        const Real gamma=stage*mesh.strain(p,mesh.field.shape);
        const Real f=trial.cuts[k].f;
        const Real q=(F*(a.stress/G+a.shear+gamma-f/G)-a.shear)/h;
        const Real weight=Real(cuts.ds[k])*p.dr;
        b.stress=a.stress+2*G*(gamma-h*q);
        b.shear=a.shear+2*h*q;
        b.travel=a.travel+2*h*fabsq(q);
        const Real stress_mid=(a.stress+b.stress)/2;
        const Real inverse_H=(1-F)/F;
        const Real point=(stress_mid/G-f/G-inverse_H*a.shear)/(h*inverse_H);
        AssertThrow(finiteq(point) && finiteq(q),ExcInternalError());
        local_error=fmaxq(local_error,fabsq(point-q));
        speed[k]+=p.dr*q;
        end[k]+=p.dr*(F*(b.stress/G+b.shear)-b.shear);
        travel[k]+=p.dr*b.travel;
        const Real term=weight*2*h*q*f;
        area[0]+=term;
        area[1]+=weight*(b.stress*b.stress/G+G*inverse_H*b.shear*b.shear)/2;
        area[2]+=weight*(a.stress*a.stress/G+G*inverse_H*a.shear*a.shear)/2;
        area[3]+=weight*2*gamma*stress_mid;
        area[4]+=weight*f*F*mesh.strain(p,mesh.field.direction);
        if (p.id<first || p.id>=first+4)
          area[5]+=term;
      }
    collect(area);
    collect(speed);
    collect(end);
    collect(travel);
    const double gate=1.e-11*std::max(1.e-12,std::abs(double(work)));
    const double worst=Utilities::MPI::max(double(local_error),MPI_COMM_WORLD);
    AssertThrow(worst<1.e-14,ExcMessage("Local elastic rate mismatch"));
    AssertThrow(finiteq(work) && finiteq(area[0]) && std::abs(double(area[0])-double(work))<=gate,
                ExcMessage("Signed work mismatch"));

    for (unsigned int k=0; k<parent.size(); ++k)
      {
        const auto &r=trial.cuts[k];
        balance_error=fmaxq(balance_error,fabsq(speed[k]-r.v));
        inventory=fmaxq(inventory,fabsq(end[k]+parent[k]-2*native.c[k]*r.f));
        if (!separate)
          {
            const auto &a=trial.labels[k];
            collocated=fmaxq(collocated,fabsq(r.v-a.v));
            collocated_slope=fmaxq(collocated_slope,fabsq(r.df-a.df));
            inventory_error=fmaxq(inventory_error,fabsq(end[k]-parent[k]-2*(stage*m.increment[k]-h*a.v)));
          }
        if (writing && save)
          cut_log << step << ' ' << cuts.s[k] << ' ' << cuts.ds[k] << ' ' << double(r.v)
                  << ' ' << double(r.f) << ' ' << double(r.age) << ' ' << double(r.df)
                  << ' ' << double(r.dv) << ' ' << double(end[k]) << ' ' << double(travel[k]) << '\n';
      }
    for (unsigned int i=0; i<labels.size(); ++i)
      {
        const auto &r=trial.labels[i];
        label_rate=fmaxq(label_rate,fabsq(r.v));
        const Real start=separate ? labels[i].inventory : parent[i];
        const Real d=start+2*(stage*m.increment[i]-h*r.v);
        inventory=fmaxq(inventory,fabsq(d+start-2*m.c[i]*r.f));
        auto &state=labels[i];
        state.age=advance(state.age,r.v,2*h).age;
        AssertThrow(finiteq(state.age) && state.age>0,ExcInternalError());
        if (separate)
          state.inventory=d;
        state.slip+=2*h*r.v;
        state.travel+=2*h*fabsq(r.v);
        if (writing && save)
          label_log << step << ' ' << coordinates()[i] << ' ' << double(r.v) << ' ' << double(r.f)
                    << ' ' << double(state.age) << ' ' << double(d) << ' ' << double(state.slip)
                    << ' ' << double(state.travel) << ' ' << double(r.df) << '\n';
      }
    history.swap(pending);
    if (writing)
      report << step << ' ' << double(2*h) << ' ' << double(cut_rate) << ' ' << double(label_rate)
             << ' ' << double(work) << ' ' << double(area[0]) << ' ' << gate
             << ' ' << double(area[0]-work) << ' ' << double(area[5]-work)
             << ' ' << double(area[1]) << ' ' << double(area[1]-area[2]-area[3]+work)
             << ' ' << double(area[4]-transpose) << ' ' << double(transpose)
             << ' ' << double(balance_error) << ' ' << worst << ' ' << double(inventory)
             << ' ' << double(collocated) << ' ' << double(collocated_slope)
             << ' ' << double(inventory_error) << '\n';
  }

  // Output and controls live in the private driver.
  unsigned int physical(const Case &,const Mesh &,const Rays &,const std::vector<Sample> &);
}
