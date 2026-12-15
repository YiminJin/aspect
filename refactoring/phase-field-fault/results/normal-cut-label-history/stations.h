/* Fixed Cartesian band. No transfer of the evolved mechanical reaction.
 * Integrate the actual engineering shear increment at the material x. */
#pragma once
#include "station_state.h"

namespace aspect::GrowingFault::station
{
  using precision::Real;

  struct Section
  {
    Real c=0, delta_I=0, native_difference=0;
  };

  // Local Q2 nodes 0, 1/2 and 1. Reference-coordinate derivatives.
  struct Basis
  {
    Real value[3],gradient[3];
    explicit Basis(const Real x)
      : value{(1-x)*(1-2*x),4*x*(1-x),x*(2*x-1)},
        gradient{4*x-3,4-8*x,4*x-1}
    {}
  };

  struct Recovery
  {
    const bool own=bool(std::ifstream("own"));
    std::vector<Section> integral;
    std::ofstream log;

    // s.cells has only owned cells. Q4 in y, no tangential integration
    // weights on this plane. Add collocated probes after the real labels.
    template <class System, class Fields, class Columns, class Rows>
    void prepare(const System &s, const Fields &fields, const Columns &data,
                 const Rows &rows, const std::string &suffix)
    {
      const unsigned int n=data.mesh.columns, count=data.labels.size();
      const QGauss<1> normal(4);
      const auto &wide=precision::sections();
      std::vector<double> x=data.labels;
      x.insert(x.end(),data.x.begin(),data.x.end());
      integral.assign(x.size(),{});
      for (const auto &[id,points]:wide.native)
        {
          const auto &cell=s.cells.at(id);
          const unsigned int column=std::floor(n*cell.points.front().position[0]);
          for (unsigned int l=0; l<x.size(); ++l)
            {
              if (std::floor(n*x[l])!=column)
                continue;
              // Only use native past shear at a collocated probe or during
              // initialization, when the parent is constant across the cell.
              const bool probe=l>=count;
              const unsigned int qx=probe ? (l-count)%data.mesh.order : 0;
              const Basis X(Real(n)*x[l]-column);
              for (unsigned int q=0; q<4; ++q)
                {
                  const auto &p=points[4*qx+q];
                  const Real F=p.predictor.fraction;
                  if (F==0)
                    continue;
                  // Compare integrals on the same mapped measure at cuts.
                  // At a true off-grid station the band cells are 1/n tall.
                  const Real dy=probe ? Real(cell.points[4*qx+q].area)/data.ds[l-count]
                                       : Real(normal.weight(q))/n;
                  const Basis Y(normal.point(q)[0]);
                  Real gamma=0;
                  for (unsigned int j=0; j<3; ++j)
                    for (unsigned int i=0; i<3; ++i)
                      {
                        const unsigned int k=3*j+i;
                        gamma+=fields[cell.indices[rows[k]]]*X.value[i]*Y.gradient[j]
                              +fields[cell.indices[rows[9+k]]]*X.gradient[i]*Y.value[j];
                      }
                  auto &section=integral[l];
                  section.c+=dy*F/s.G;
                  section.delta_I+=dy*F*n*gamma;
                  if (probe || s.material.history().step==0)
                    section.native_difference+=dy*(F*(p.stress/s.G+p.shear)-p.shear);
                }
            }
        }

      const auto parts=precision::gather(integral,s.comm);
      integral.assign(x.size(),{});
      for (unsigned int j=0; j<parts.size(); ++j)
        {
          auto &section=integral[j%x.size()];
          section.c+=parts[j].c;
          section.delta_I+=parts[j].delta_I;
          section.native_difference+=parts[j].native_difference;
        }
      for (const auto &section:integral)
        AssertThrow(finiteq(section.c) && section.c>0 && finiteq(section.delta_I) &&
                    finiteq(section.native_difference),ExcMessage("Invalid station integral."));
      AssertThrow(accepted.size()==(own && s.material.history().step>0 ? count : 0),
                  ExcMessage("Wrong station history layout."));
      pending.resize(own ? count : 0);
      const bool root=Utilities::MPI::this_mpi_process(s.comm)==0;
      if (root)
        log.open("sections-"+suffix);

      // Same test at every cut. Compare with the two independently
      // accumulated mechanical predictors, before and after the return.
      Real load_error=0,capacity_error=0,endpoint_error=0;
      for (unsigned int k=0; k<data.x.size(); ++k)
        {
          const auto &section=integral[count+k];
          const Real difference=section.native_difference;
          const Real load=difference+section.delta_I;
          const auto &m=wide.moments[k];
          const Real returned=difference+2*(section.delta_I-s.h*wide.stage[k].speed);
          const Real residual=returned-section.c*wide.endpoint[k];
          AssertThrow(finiteq(residual) && finiteq(m.b) && finiteq(m.C),ExcInternalError());
          load_error=fmaxq(load_error,fabsq(load-s.h*m.b));
          capacity_error=fmaxq(capacity_error,fabsq(section.c-s.h*m.C));
          endpoint_error=fmaxq(endpoint_error,fabsq(residual));
        }
      if (root)
        std::ofstream("collocated.txt",std::ios::app) << std::setprecision(17) << s.sim.get_time() << ' '
          << data.x.size() << ' ' << double(load_error) << ' ' << double(capacity_error)
          << ' ' << double(endpoint_error) << '\n';
      AssertThrow(load_error<1.e-16 && capacity_error<1.e-28 && endpoint_error<2.e-16,
                  ExcMessage("Direct section disagrees with native integration."));
    }

    // One returned speed advances one existing station age. No force from
    // this query is added to the mechanical equilibrium or work ledger.
    double rate(const unsigned int i, const double x, const double age, const double h,
                double &b, double &C)
    {
      const auto &section=integral[i];
      Real parent=section.native_difference;
      if (own && !accepted.empty())
        {
          AssertThrow(accepted[i][0]==x,ExcMessage("Station position changed on restart."));
          parent=Real(accepted[i][1])+accepted[i][2];
        }
      const Real free=own ? (parent+section.delta_I)/h : Real(b);
      const Real capacity=own ? section.c/h : Real(C);
      AssertThrow(finiteq(free) && finiteq(capacity) && capacity>0,ExcInternalError());
      const auto stage=precision::balance(free,capacity,age,h);
      const Real start=own ? parent : free*h-section.delta_I;
      const Real endpoint=start+2*(section.delta_I-h*stage.speed);
      AssertThrow(finiteq(stage.speed) && finiteq(stage.force) && finiteq(endpoint),ExcInternalError());
      if (own)
        {
          const double leading=endpoint;
          pending[i]={{x,leading,double(endpoint-leading)}};
          b=free;
          C=capacity;
        }
      if (log.is_open())
        {
          log << std::setprecision(17) << x;
          for (const Real value:{section.c,section.delta_I,start,stage.speed,stage.force,endpoint})
            log << ' ' << precision::decimal(value);
          log << '\n';
        }
      return double(stage.speed);
    }
  };

  inline Recovery &recovery()
  {
    static Recovery data;
    return data;
  }
}
