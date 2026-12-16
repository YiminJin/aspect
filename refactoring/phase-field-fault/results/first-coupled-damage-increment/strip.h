/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#ifndef aspect_test_stationary_damage_strip_h
#define aspect_test_stationary_damage_strip_h

#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/stationary_section.h>
#include <aspect/phase_field/degradation.h>
#include <aspect/postprocess/interface.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator_signals.h>

#include <chrono>
#include <fstream>
#include <iomanip>

namespace aspect::Postprocess
{
  namespace
  {
    using namespace GrowingFault;
    using namespace MaterialModel::Rheology;
    using System = CohesiveFaultSystem;
    using Index = System::Index;
    using Values = System::Values;
    using Real = SectionNumber;
    using Clock = std::chrono::steady_clock;

    // Private experiment only. Both the stage fields and the signed and
    // absolute counters are increments from the incoming wide section.
    struct State
    {
      Values fields; // Total displacement in m, p/G, Bernstein increment.
      std::vector<StationaryState::Station> stations;
      std::vector<Real> stress, shear, variation;
    };

    struct Trial
    {
      System::Evaluation equations;
      std::vector<CutResponse> response;
      std::vector<Real> stress, shear;
      double bound=0, compatibility=0;
    };

    struct Element
    {
      const System::Cell &mechanics;
      const std::vector<StationaryLayout::Sample> &points;
      std::array<Index,9> phase;
      std::vector<std::array<double,9>> shape;
    };

    /** Single-rank view of ASPECT's Q2/Q1 rows, Bernstein SIPG operator,
     * native material points, load moments and signed material law. */
    struct Strip
    {
      const System &system;
      const StationaryLayout &layout;
      const StationarySection &section;
      const RateAndStateFriction &law;
      const unsigned int nx,ny;
      const double tolerance;
      State parent;
      std::vector<Element> elements;
      std::vector<Real> initial_phase, initial_surface;
      std::vector<bool> outer;
      std::vector<Index> mechanics_order, phase_order;

      explicit Strip(const System &s)
        : system(s), layout(*s.material.stationary_layout()), section(*layout.band.section),
          law(dynamic_cast<const CurveRateState &>(s.material.friction()).cut_law()),
          nx(s.friction_dofs/8), ny(section.cells.size()), tolerance(1.e-10/(3*nx)),
          initial_phase(s.n), initial_surface(s.n), outer(s.n),
          mechanics_order(s.phase_begin-s.fixed.size(),s.n), phase_order(s.n-s.phase_begin,s.n)
      {
        AssertThrow(!s.distributed && Utilities::MPI::n_mpi_processes(s.comm)==1 &&
                    s.material.history().step==0 && s.h==1./32768 && ny==4*nx,ExcInternalError());
        parent.fields.resize(s.n);
        parent.stations.resize(s.friction_dofs);
        for (auto &station : parent.stations)
          station.age=section.age;
        parent.stress.resize(layout.rule.n_samples);
        parent.shear.resize(layout.rule.n_samples);
        parent.variation.resize(layout.rule.n_samples);

        const auto &fe=s.sim.get_fe();
        const auto &intro=s.sim.introspection();
        const auto phase=intro.component_indices.compositional_fields[s.field];
        const auto &velocity=fe.base_element(intro.base_elements.velocities);
        const auto &pressure=fe.base_element(intro.base_elements.pressure);
        const unsigned int interior=(2*ny-1)*(2*nx-1);
        std::vector<Index> ids(fe.n_dofs_per_cell());
        // The inherited profile is invariant along strike. Apply the 2D
        // stiffness to changes only so the original DG jumps stay wide.
        const auto surface=section.phase_rows(std::vector<Real>(4*ny));
        for (const auto &cell : s.sim.get_dof_handler().active_cell_iterators())
          {
            const unsigned int x=std::lround(cell->vertex(0)[0]*nx);
            const unsigned int y=std::lround(cell->vertex(0)[1]*2*ny);
            cell->get_dof_indices(ids);
            Element element {s.cells.at(cell->id()),layout.samples.at(cell->id()),{},{}};
            element.shape.resize(element.points.size());
            for (unsigned int j=0; j<ids.size(); ++j)
              {
                const auto [c,k]=fe.system_to_component_index(j);
                if (c==phase)
                  {
                    const auto row=s.phase_begin+ids[j]-s.solution_phase_begin;
                    element.phase[k]=phase_order.at((y*nx+x)*9+k)=row;
                    initial_phase[row]=section.cells[y].phase[k/3];
                    initial_surface[row]=surface[3*y+k/3]/(3*nx);
                    outer[row]=(y==0 && k<3) || (y+1==ny && k>=6);
                    for (unsigned int q=0; q<element.points.size(); ++q)
                      element.shape[q][k]=fe.shape_value_component(j,element.points[q].unit,c);
                  }
                else if (c<2 && !s.fixed.count(ids[j]))
                  {
                    const auto &p=velocity.unit_support_point(k);
                    const auto i=2*x+std::lround(2*p[0]), l=2*y+std::lround(2*p[1]);
                    mechanics_order.at(c*interior+(l-1)*(2*nx-1)+i-1)=ids[j];
                  }
                else if (c==intro.component_indices.pressure && !s.fixed.count(ids[j]))
                  {
                    const auto &p=pressure.unit_support_point(k);
                    const auto i=x+std::lround(p[0]), l=y+std::lround(p[1]);
                    mechanics_order.at(2*interior+l*(nx+1)+i-1)=ids[j];
                  }
              }
            for (const auto &point : element.points)
              {
                parent.stress[point.index]=point.reference.stress;
                parent.shear[point.index]=point.reference.shear;
              }
            elements.push_back(std::move(element));
          }
        AssertThrow(*std::max_element(mechanics_order.begin(),mechanics_order.end())<s.n &&
                    *std::max_element(phase_order.begin(),phase_order.end())<s.n,ExcInternalError());
      }

      /** Eliminate one reaction per normal cut, then assemble both
       * physical rows and the borders for their exact coupled derivative. */
      Trial assemble(const State                    &old,
                     const Values                   &x,
                     double                          load,
                     double                          half_step,
                     const std::vector<CutResponse> &midpoint,
                     bool                            linearize) const;
    };

    Trial Strip::assemble(const State                    &old,
                          const Values                   &x,
                          const double                    load,
                          const double                    half_step,
                          const std::vector<CutResponse> &midpoint,
                          const bool                      linearize) const
    {
      const auto &s=system;
      const auto G=section.modulus;
      const auto sigma=s.material.curve_compression();
      const bool sliding=half_step>0 && midpoint.empty();
      for (const auto row : phase_order)
        {
          if (initial_phase[row]+x[row]>=1)
            throw std::domain_error("Singular fully damaged coefficient.");
          AssertThrow(x[row]>=old.fields[row],ExcMessage("Inadmissible trial from a later parent."));
        }

      struct PointState
      {
        Real phase, fraction, total;
      };
      std::vector<PointState> points(layout.rule.n_samples);
      std::vector<StationaryMoments> moments(s.friction_dofs);
      std::vector<Real> upper(s.friction_dofs);
      for (const auto &element : elements)
        for (unsigned int q=0; q<element.points.size(); ++q)
          {
            const auto &cell=element.mechanics;
            const auto &cut=cell.cut_points[q];
            const auto &sample=element.points[q];
            const auto i=sample.index;
            auto &point=points[i];
            point.phase=sample.reference.phase;
            for (unsigned int j=0; j<9; ++j)
              point.phase+=Real(element.shape[q][j])*x[element.phase[j]];
            const auto d=point.phase;
            const auto H=section.magnitude*d*(1+d)/((1-d)*(1-d));
            point.fraction=H/(1+H);
            Real strain=0;
            for (const auto j : cell.velocity_shapes)
              {
                const auto row=cell.indices[j];
                strain+=Real(cut.gamma[j])*(Real(x[row])-old.fields[row]);
              }
            point.total=old.stress[i]/G+old.shear[i]+strain;
            moments[cut.cut].add({old.stress[i],old.shear[i]},point.fraction,G,cut.dr,strain);
            upper[cut.cut]+=H*cut.dr/G;
          }

      Trial trial;
      std::vector<Real> increment(s.friction_dofs);
      for (unsigned int k=0; k<s.friction_dofs; ++k)
        {
          const auto &cut=moments[k];
          const auto c=cut.compliance, g=cut.inventory+cut.strain;
          trial.bound=std::max(trial.bound,double(upper[k]*sigma*law.evolution_effect/law.slip_distance));
          AssertThrow(c>0 && (law.direct_effect>law.evolution_effect || trial.bound<1),
                      ExcMessage("Unqualified trial compliance."));
          if (sliding)
            {
              trial.response.push_back(solve_signed_cut(law,sigma,old.stations[k].age,half_step,c,g));
              increment[k]=half_step*trial.response.back().rate;
            }
          else
            {
              if (!midpoint.empty())
                increment[k]=2*half_step*midpoint[k].rate;
              trial.response.push_back({0,(g-increment[k])/c,0,1/c});
            }
        }

      auto &equations=trial.equations;
      auto &jacobian=equations.jacobian;
      equations.residual=s.midpoint_vector();
      auto &residual=equations.residual;
      auto phase_rows=initial_surface;
      for (const auto &[pair,value] : s.fracture.stiffness)
        {
          const Index i=pair.first+s.phase_begin, j=pair.second+s.phase_begin;
          phase_rows[i]+=Real(s.Kf)*value*x[j];
          if (linearize)
            jacobian[ {i,j}]+=s.Kf/s.G*value;
        }

      trial.shear.resize(points.size());
      trial.stress.resize(points.size());
      for (const auto &element : elements)
        {
          const auto &cell=element.mechanics;
          auto rows=cell.indices;
          const unsigned int first=rows.size();
          rows.insert(rows.end(),element.phase.begin(),element.phase.end());
          FullMatrix<double> local(rows.size());
          for (const auto i : cell.velocity_shapes)
            {
              residual[rows[i]]+=cell.initial_load[i]-load*cell.endpoint_load[i];
              for (const auto j : cell.velocity_shapes)
                local(i,j)=cell.elasticity(i,j);
            }
          for (unsigned int p=0; p<cell.pressure_shapes.size(); ++p)
            for (unsigned int u=0; u<cell.velocity_shapes.size(); ++u)
              {
                const auto i=cell.pressure_shapes[p],j=cell.velocity_shapes[u];
                local(i,j)=local(j,i)=cell.pressure_divergence(p,u);
              }
          for (unsigned int i=0; i<first; ++i)
            for (unsigned int j=0; j<first; ++j)
              residual[rows[i]]+=local(i,j)*x[rows[j]];

          for (unsigned int q=0; q<element.points.size(); ++q)
            {
              const auto &sample=element.points[q];
              const auto i=sample.index, k=sample.cut;
              const auto &response=trial.response[k];
              const auto &point=points[i];
              const auto &cut=cell.cut_points[q];
              const auto &N=element.shape[q];
              const double area=layout.rule.cuts[k].ds*cut.dr;
              const auto y=point.total-response.traction/G;
              const auto A=point.fraction*y;
              trial.stress[i]=G*(point.total-A);
              trial.shear[i]=A;
              increment[k]-=cut.dr*(A-old.shear[i]);
              const PhaseField::CohesiveDegradation degradation(double(point.phase),double(section.magnitude));
              const auto drive=G*degradation.driving_factor()*y*y/2;
              for (const auto u : cell.velocity_shapes)
                residual[rows[u]]-=double(area*(A-sample.reference.shear)*cut.gamma[u]);
              for (unsigned int l=0; l<9; ++l)
                phase_rows[element.phase[l]]-=area*N[l]*drive;

              if (!linearize)
                continue;
              // At fixed f the Schur complement still needs the two cross
              // blocks. The additional border differentiates both g and c.
              const double cross=degradation.driving_factor()*double(y);
              const double curvature=degradation.driving_factor_derivative()*double(y*y)/2;
              const auto border=[&](const Index row,const double derivative)
              {
                jacobian[ {row,s.n+k}]+=area*derivative/s.G;
                jacobian[ {s.n+k,row}]-=cut.dr*derivative*double(response.traction_derivative);
              };
              for (const auto u : cell.velocity_shapes)
                {
                  const double weight=double(point.fraction)*cut.gamma[u];
                  border(rows[u],weight);
                  for (const auto v : cell.velocity_shapes)
                    local(u,v)-=area*weight*cut.gamma[v];
                  for (unsigned int l=0; l<9; ++l)
                    {
                      local(u,first+l)-=area*cross*cut.gamma[u]*N[l];
                      local(first+l,u)=local(u,first+l);
                    }
                }
              for (unsigned int l=0; l<9; ++l)
                {
                  border(element.phase[l],cross*N[l]);
                  for (unsigned int j=0; j<9; ++j)
                    local(first+l,first+j)-=area*curvature*N[l]*N[j];
                }
            }
          if (linearize)
            for (unsigned int i=0; i<rows.size(); ++i)
              for (unsigned int j=0; j<rows.size(); ++j)
                if (local(i,j)!=0.)
                  jacobian[ {rows[i],rows[j]}]+=local(i,j);
        }
      for (const auto row : phase_order)
        residual[row]=double(phase_rows[row]/G);
      for (const auto error : increment)
        trial.compatibility=std::max(trial.compatibility,std::abs(double(error)));
      return trial;
    }

    /** With the active set held fixed, compare the derivative after
     * eliminating the border against two independent perturbations. */
    void check_tangent(const Strip                    &strip,
                       const State                    &old,
                       const Values                   &lower,
                       const Values                   &x,
                       const double                    load,
                       const double                    half_step,
                       const std::vector<CutResponse> &midpoint,
                       const Trial                    &trial,
                       const std::string              &label)
    {
      const auto &s=strip.system;
      std::ofstream log("derivatives.csv",std::ios::app);
      log << std::setprecision(16);
      const auto &matrix=trial.equations.jacobian;
      constexpr bool perturb_phase[]= {false,true};
      constexpr double steps[]= {1.e-2,1.e-3,1.e-4};
      for (const bool damage : perturb_phase)
        {
          Values direction(s.n), action(s.n+s.friction_dofs);
          if (damage)
            for (const auto i : strip.phase_order)
              direction[i]=(x[i]-lower[i])*std::cos(double(i));
          else
            for (const auto i : strip.mechanics_order)
              direction[i]=(i<s.nv ? 1.e-6 : 1.e-4)*std::sin(double(i));
          for (const auto &[pair,value] : matrix)
            if (pair.second<s.n)
              action[pair.first]+=value*direction[pair.second];
          for (auto i=s.n; i<action.size(); ++i)
            action[i]*=-1;
          for (const auto &[pair,value] : matrix)
            if (pair.second>=s.n)
              action[pair.first]+=value*action[pair.second];

          for (const double epsilon : steps)
            {
              const auto perturb=[&](const double step)
              {
                auto shifted=x;
                for (Index i=0; i<s.n; ++i)
                  shifted[i]+=step*direction[i];
                return strip.assemble(old,shifted,load,half_step,midpoint,false);
              };
              const auto plus=perturb(epsilon),minus=perturb(-epsilon);
              // For a phase perturbation, the loads, pressure and intact
              // elastic terms are identical. Difference the native shears
              // before quadrature to avoid subtracting two rounded rows.
              Values shear_difference(s.phase_begin);
              if (damage)
                for (const auto &element : strip.elements)
                  for (unsigned int q=0; q<element.points.size(); ++q)
                    {
                      const auto &cell=element.mechanics;
                      const auto &cut=cell.cut_points[q];
                      const auto &point=element.points[q];
                      const double area=strip.layout.rule.cuts[point.cut].ds*cut.dr;
                      const auto delta=plus.shear[point.index]-minus.shear[point.index];
                      for (const auto u : cell.velocity_shapes)
                        shear_difference[cell.indices[u]]-=double(area*cut.gamma[u]*delta);
                    }
              double raw_error=0;
              std::array<double,3> error {},scale {};
              for (Index i=0; i<action.size(); ++i)
                {
                  const unsigned int part=i<s.phase_begin ? 0 : (i<s.n ? 1 : 2);
                  const double diff=i<s.n ? plus.equations.residual[i]-minus.equations.residual[i] :
                                    double(plus.response[i-s.n].traction-minus.response[i-s.n].traction);
                  if (part==0)
                    raw_error=std::max(raw_error,std::abs(action[i]-diff/(2*epsilon)));
                  const double change=damage && part==0 ? shear_difference[i] : diff;
                  error[part]=std::max(error[part],std::abs(action[i]-change/(2*epsilon)));
                  scale[part]=std::max(scale[part],std::abs(action[i]));
                }
              if (damage)
                {
                  std::ofstream("subtraction.csv",std::ios::app) << std::setprecision(16) << label << ','
                                                                 << epsilon << ',' << raw_error/scale[0] << ','
                                                                 << error[0]/scale[0] << std::endl;
                  if (epsilon==1.e-3)
                    AssertThrow(raw_error<2.e-7*scale[0],ExcMessage("Wrong full momentum derivative."));
                }
              log << label << ',' << (damage ? "phase" : "mechanics") << ',' << epsilon;
              for (unsigned int k=0; k<3; ++k)
                {
                  log << ',' << error[k]/scale[k];
                  if (epsilon==1.e-4)
                    AssertThrow(scale[k]>0 && error[k]<2.e-7*scale[k],ExcMessage("Wrong condensed derivative."));
                }
              log << std::endl;
            }
        }
    }

    /** Invert the fixed-age signed law in asinh coordinates. Both the
     * friction and the damping term separately give an upper bound. */
    double diagnostic_rate(const Strip &strip, const double force, const double age)
    {
      if (force==0.)
        return 0.;
      const auto &law=strip.law;
      const double compression=strip.system.material.curve_compression();
      const long double alpha=compression*law.direct_effect;
      const long double state=std::log(static_cast<long double>(age)*law.reference_speed/law.slip_distance);
      const long double scale=2*law.reference_speed*
                              std::exp(-(law.reference_coefficient+law.evolution_effect*state)/law.direct_effect);
      const long double target=std::abs(force);
      long double low=0, high=target/alpha;
      if (law.damping>0.)
        high=std::min(high,std::asinh(target/(law.damping*scale)));
      long double x=high;
      for (unsigned int iteration=0; iteration<80; ++iteration)
        {
          const auto magnitude=scale*std::sinh(x);
          const auto residual=alpha*x+law.damping*magnitude-target;
          if (std::abs(residual)<=1.e-16L*target)
            {
              const double rate=std::copysign(double(magnitude),force);
              const auto forward=law.signed_response(rate,age,0.,compression);
              AssertThrow(std::abs(forward.traction-force)<=2.e-13*target,
                          ExcMessage("Endpoint diagnostic forward check failed."));
              return rate;
            }
          if (residual>0)
            high=x;
          else
            low=x;
          const auto candidate=x-residual/(alpha+law.damping*scale*std::cosh(x));
          x=low<candidate && candidate<high ? candidate : (low+high)/2;
        }
      throw std::runtime_error("Endpoint friction inversion failed.");
    }

    struct Stage
    {
      State state;
      Values rows;
      std::vector<CutResponse> response;
    };

    // For a midpoint supply h alone. For the frictional endpoint also
    // supply the private midpoint. Use h=0 for a static constraint.
    Stage solve(const Strip       &strip,
                const State       &old,
                const double       load,
                const double       h,
                const Stage       *mid,
                const std::string &label,
                const bool         frozen,
                const bool         differentiate,
                const Values      &guess= {})
    {
      const auto begin=Clock::now();
      const auto &s=strip.system;
      const auto &previous=mid ? mid->state : old;
      const auto &lower=previous.fields;
      const std::vector<CutResponse> none;
      const auto &response=mid ? mid->response : none;
      Values x=guess.empty() ? lower : guess;
      unsigned int solves=0;
      double largest_bound=0;
      for (unsigned int iteration=0; iteration<30; ++iteration)
        {
          auto trial=strip.assemble(old,x,load,h,response,true);
          largest_bound=std::max(largest_bound,trial.bound);
          const auto &residual=trial.equations.residual;
          auto prescribed=s.fixed;
          double balance=0, violation=0, projected=0;
          for (const auto i : strip.mechanics_order)
            balance=std::max(balance,std::abs(residual[i]));
          Values rows(s.n);
          for (const auto i : strip.phase_order)
            {
              rows[i]=s.G*residual[i];
              if (strip.outer[i] || frozen)
                prescribed[i]=0;
              else
                {
                  const double mass=s.Kf*s.fracture.mass.at(i-s.phase_begin);
                  const double gap=x[i]-lower[i];
                  AssertThrow(gap>=0,ExcInternalError());
                  if (gap==0 && rows[i]>=-strip.tolerance)
                    prescribed[i]=0;
                  violation=std::max(violation,gap==0 ? -rows[i] : std::abs(rows[i]));
                  projected=std::max(projected,std::abs(std::min(gap,rows[i]/mass)));
                }
            }
          if (balance<2.e-17 && violation<strip.tolerance && projected<5.e-10)
            {
              AssertThrow(trial.compatibility<1.e-15,ExcMessage("Inconsistent integrated slip."));
              std::ofstream("iterations.csv",std::ios::app) << std::setprecision(16) << label << ','
                                                            << iteration << ',' << solves << ',' << balance << ',' << violation << ',' << projected << ','
                                                            << trial.compatibility << ',' << largest_bound << ','
                                                            << std::chrono::duration<double>(Clock::now()-begin).count() << std::endl;
              if (differentiate)
                check_tangent(strip,old,lower,x,load,h,response,trial,label);
              State next {x,old.stations,std::move(trial.stress),std::move(trial.shear),previous.variation};
              for (unsigned int i=0; i<next.shear.size(); ++i)
                {
                  const auto change=next.shear[i]-previous.shear[i];
                  next.variation[i]+=change<0 ? -change : change;
                }
              for (unsigned int k=0; k<s.friction_dofs; ++k)
                {
                  auto &station=next.stations[k];
                  if (h>0)
                    station=old.stations[k].endpoint(strip.law,mid ? response[k] : trial.response[k],mid ? 2*h : h);
                  station.traction=trial.response[k].traction;
                  if (mid && h>0)
                    station.rate=diagnostic_rate(strip,double(station.traction),double(station.age));
                }
              return {std::move(next),std::move(rows),std::move(trial.response)};
            }

          // Bind every crossing by another equality solve. Evaluate only
          // feasible proposals. All lower rows can reopen at the next test.
          // Equilibrate phase tests by sqrt(G/Kf) in the direct solve.
          // Classification and acceptance above always use unscaled R.
          auto &equations=trial.equations;
          const double scale=std::sqrt(s.G/s.Kf);
          for (const auto i : strip.phase_order)
            equations.residual[i]*=scale;
          auto &matrix=equations.jacobian;
          for (auto entry=matrix.begin(); entry!=matrix.end();)
            {
              const auto [i,j]=entry->first;
              // Fixed tests and homogeneous columns do not enter the solve.
              if (prescribed.count(i) || (prescribed.count(j) && prescribed.at(j)==0))
                entry=matrix.erase(entry);
              else
                {
                  if (i>=s.phase_begin && i<s.n)
                    entry->second*=scale;
                  ++entry;
                }
            }
          while (true)
            {
              const auto update=s.solve_prescribed_rows(equations,prescribed);
              ++solves;
              auto proposal=x;
              for (const auto i : strip.mechanics_order)
                proposal[i]+=update[i];
              bool changed=false;
              for (const auto i : strip.phase_order)
                {
                  proposal[i]=prescribed.count(i) ? lower[i] : x[i]+update[i];
                  if (proposal[i]<lower[i])
                    {
                      prescribed[i]=lower[i]-x[i];
                      changed=true;
                    }
                }
              if (!changed)
                {
                  x=std::move(proposal);
                  break;
                }
            }
        }
      throw std::runtime_error("Active set failed at "+label);
    }

    // Native quadrature records go out in physical y,x order. Conversion
    // to binary64 is for comparison only and never feeds the next step.
    void record(const Strip &strip, const Stage &stage, std::ostream &out)
    {
      const auto &state=stage.state;
      Values frame;
      for (const auto i : strip.mechanics_order)
        frame.push_back(state.fields[i]);
      const Values *phase_data[]= {&state.fields,&stage.rows};
      for (const auto *field : phase_data)
        for (const auto i : strip.phase_order)
          frame.push_back((*field)[i]);
      using Station=StationaryState::Station;
      const auto station_data= {&Station::traction,&Station::rate,&Station::age,&Station::slip,&Station::travel};
      for (const auto quantity : station_data)
        for (const auto &station : state.stations)
          frame.push_back(double(station.*quantity));
      const std::vector<Real> *point_data[]= {&state.stress,&state.shear,&state.variation};
      for (const auto *field : point_data)
        for (unsigned int j=0; j<4*strip.ny; ++j)
          for (unsigned int k=0; k<strip.system.friction_dofs; ++k)
            frame.push_back(double(field->at(k*4*strip.ny+j)));
      out.write(reinterpret_cast<const char *>(frame.data()),frame.size()*sizeof(double));
      AssertThrow(out.good(),ExcMessage("Could not write comparison frame."));
    }

  }
}
#endif
