/* Private, fixed horizontal geometry. Shared by the two passes through
 * actual owned cells. Only the assembled FE coefficients round to double. */
#pragma once
#include "arithmetic.h"
#include "tails.h"
#include <fstream>
#include <iomanip>

namespace aspect::GrowingFault::precision
{
  struct Native
  {
    Real stress,shear,signed_sum,absolute_sum;
    Point predictor;
  };

  struct Moments
  {
    Real b=0,C=0,endpoint=0;
  };

  struct Work
  {
    Real bulk=0,absolute=0,rounded=0;
    double previous=0;
    unsigned int points=0;
  };

  // Preserve all 113 significand bits on this homogeneous local MPI job.
  // Add a rank's partial integrals only once, in rank order.
  template <typename T>
  std::vector<T> gather(const std::vector<T> &local, const MPI_Comm comm)
  {
    static_assert(std::is_trivially_copyable_v<T>);
    std::vector<T> result(Utilities::MPI::n_mpi_processes(comm)*local.size());
    const int bytes=sizeof(T)*local.size();
    AssertThrowMPI(MPI_Allgather(local.data(),bytes,MPI_BYTE,result.data(),bytes,MPI_BYTE,comm));
    return result;
  }

  struct Sections
  {
    std::vector<Moments> moments;
    std::vector<Solution> stage;
    std::vector<Real> endpoint;
    std::vector<double> previous_force;
    std::vector<Work> work;
    std::map<CellId,std::vector<Native>> native;
    std::ofstream output;
    Real line=0, local_error=0;
    double previous_line=0;
    unsigned int returns=0;
    int fault=0;

    Sections()
    {
      std::ifstream test("corrupt");
      if (test)
        test >> fault;
    }

    void reset(const unsigned int size)
    {
      moments.assign(size,{});
      stage.resize(size);
      endpoint.resize(size);
      previous_force.resize(size);
      work.assign(size,{});
      native.clear();
      local_error=0;
      line=0;
      previous_line=0;
    }

    template <class Sample>
    void add(const unsigned int k, const CellId &id, const unsigned int q, const unsigned int count,
             const double ds, const Sample &sample, const IncomingPoint &parent,
             const double gamma, const double d, const CohesiveMaxwell &law, const double h)
    {
      const auto key=id.to_string();
      const auto old=accepted.find(key);
      const Tail low=old==accepted.end() ? Tail{} : old->second.at(q);
      auto &cell=native[id];
      cell.resize(count);
      auto &p=cell[q];
      p.stress=Real(parent.stress[0][1])+low[0];
      p.shear=2*(Real(parent.cohesive_strain[0][1])+low[1]);
      p.signed_sum=Real(parent.signed_shear)+low[2];
      p.absolute_sum=Real(parent.absolute_shear)+low[3];
      p.predictor=predict(p.stress,p.shear,gamma,physical_phase(d),law.m,law.G,h);
      const Real dy=Real(sample.area)/ds;
      moments[k].b+=dy*p.predictor.free_rate;
      moments[k].C+=dy*p.predictor.mobility;
      moments[k].endpoint+=dy*p.predictor.twice_predictor;
    }

    void reduce(const CohesiveFaultSystem &s, const bool recover)
    {
      const auto parts=gather(moments,s.comm);
      std::copy_n(parts.begin(),moments.size(),moments.begin());
      for (unsigned int j=moments.size(); j<parts.size(); ++j)
        {
          auto &value=moments[j%moments.size()];
          value.b+=parts[j].b;
          value.C+=parts[j].C;
          value.endpoint+=parts[j].endpoint;
        }
      if (recover)
        {
          pending.clear();
          const auto rank=Utilities::MPI::this_mpi_process(s.comm);
          output.open("native-"+std::to_string(s.material.history().step+1)+"-"+std::to_string(rank)+".txt");
          output << std::setprecision(17);
        }
    }

    void solve(const unsigned int k, const double age, const double h, const double ds,
               const double legacy_speed, const double legacy_force)
    {
      const auto &m=moments[k];
      AssertThrow(m.C>0,ExcMessage("The supplied band must be formed on every mechanical cut."));
      const auto value=stage[k]=balance(m.b,m.C,age,h);
      endpoint[k]=(m.endpoint-2*value.speed)/m.C;
      line+=2*Real(h)*ds*value.force*value.speed;
      previous_line+=2*h*ds*legacy_force*legacy_speed;
      previous_force[k]=legacy_force;
      ++returns;
    }

    Real reaction(const unsigned int k, const bool recover) const
    {
      return stage[k].force+(recover && fault==2 && k==26 ? 5000 : 0);
    }

    Real respond(const CellId &id, const unsigned int q, const Real f, const double gamma,
                 const Real G, const Real h, PointResponse &response, const bool recover) const
    {
      const auto &p=native.at(id)[q];
      const auto &law=p.predictor;
      // At a virgin site retain the finite Maxwell response and zero rate.
      if (law.fraction==0)
        return response.rate;
      Real rate=law.rate(f);
      if (recover && fault==3)
        {
          if (q%4==0)
            rate+=Real(1)/10000;
          if (q%4==3)
            rate-=Real(1)/10000;
        }
      const Real force=p.stress+G*(gamma+p.shear)-f;
      response.force=force;
      response.rate=rate;
      response.slip_strain=h*rate;
      response.stress[0][1]=p.stress+G*(gamma-h*rate);
      response.cohesive_strain[0][1]=(p.shear+h*rate)/2;
      response.driving=law.driving_factor*force*force/(2*G);
      return rate;
    }

    template <class Sample>
    void store(const unsigned int k, const CellId &id, const unsigned int q, const Sample &sample,
               const double gamma, const Real f, const Real rate, const Real G, const Real h,
               const double previous_rate, PointHistory &next)
    {
      const auto &cell=native.at(id);
      const auto &p=cell.at(q);
      auto &tails=pending[id.to_string()];
      tails.resize(cell.size());
      // M fixes the final spring from the endpoint inventory. The two travel
      // integrals advance with the local signed rate, including redistribution.
      const Real shear=p.predictor.fraction*(p.shear+2*gamma+(p.stress-endpoint[k])/G);
      const Real stress=p.stress+G*(2*gamma-shear+p.shear);
      const Real signed_sum=p.signed_sum+2*h*rate;
      const Real absolute_sum=p.absolute_sum+2*h*fabsq(rate);
      next.stress[0][1]=stress;
      next.cohesive_strain[0][1]=shear/2;
      next.signed_shear=signed_sum;
      next.absolute_shear=absolute_sum;
      auto &low=tails[q];
      low={{double(stress-next.stress[0][1]), double(shear/2-next.cohesive_strain[0][1]),
           double(signed_sum-next.signed_shear), double(absolute_sum-next.absolute_shear)}};

      const Real F=p.predictor.fraction;
      const Real check=(F*((p.stress-f)/G+gamma)-(1-F)*p.shear)/h;
      local_error=fmaxq(local_error,fabsq(check-rate));
      auto &sum=work[k];
      const Real weight=fault==1 && k==26 && p.predictor.fraction>0 && q%4==0 ? 0 : sample.area;
      const Real term=2*h*weight*f*rate;
      sum.bulk+=term;
      sum.absolute+=fabsq(term);
      sum.rounded+=2*h*weight*f*double(rate);
      sum.previous+=sample.area*2*double(h)*previous_force[k]*previous_rate;
      ++sum.points;
      output << k << ' ' << sample.position[0] << ' ' << sample.position[1] << ' ' << sample.area << ' '
             << decimal(rate) << ' ' << decimal(f) << ' ' << decimal(p.predictor.free_rate) << ' '
             << decimal(p.predictor.mobility) << ' ' << previous_rate;
      for (const double value:low)
        output << ' ' << value;
      output << '\n';
    }

    template <class Columns>
    double integrate(const CohesiveFaultSystem &s, const Columns &columns)
    {
      output.close();
      const auto parts=gather(work,s.comm);
      const bool root=Utilities::MPI::this_mpi_process(s.comm)==0;
      std::ofstream log;
      if (root)
        log.open("pairs.txt",std::ios::app);
      Real bulk=0,absolute=0,rounded=0;
      double previous=0;
      for (unsigned int k=0; k<work.size(); ++k)
        {
          Work sum;
          unsigned int owners=0;
          for (unsigned int i=k; i<parts.size(); i+=work.size())
            {
              sum.bulk+=parts[i].bulk;
              sum.absolute+=parts[i].absolute;
              sum.rounded+=parts[i].rounded;
              sum.previous+=parts[i].previous;
              owners+=parts[i].points>0;
            }
          bulk+=sum.bulk;
          absolute+=sum.absolute;
          rounded+=sum.rounded;
          previous+=sum.previous;
          if (root)
            log << std::setprecision(17) << s.sim.get_time() << ' ' << k << ' ' << owners << ' '
                << decimal(sum.bulk) << ' ' << decimal(2*Real(s.h)*columns.ds[k]*stage[k].force*stage[k].speed)
                << ' ' << decimal(sum.absolute) << ' ' << decimal(sum.rounded) << ' ' << sum.previous << '\n';
        }
      if (root)
        std::ofstream("precision.txt",std::ios::app) << std::setprecision(17)
          << s.sim.get_time() << ' ' << 2*s.h << ' ' << returns << ' ' << decimal(bulk) << ' '
          << decimal(line) << ' ' << decimal(absolute) << ' ' << decimal(rounded)
          << ' ' << previous << ' ' << previous_line << ' ' << decimal(bulk-line) << '\n';
      returns=0;
      return double(bulk);
    }
  };

  inline Sections &sections()
  {
    static Sections instance;
    return instance;
  }
}
