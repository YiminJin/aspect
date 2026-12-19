/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault/stationary_growth.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator/solver/fault_newton.h>
#include <aspect/simulator.h>
#include <numeric>

namespace aspect::GrowingFault
{
  namespace Growth
  {
    using System = CohesiveFaultSystem;
    using Row = System::Index;
    using Field = SectionEquilibrium::Values;
    using Station = SectionEquilibrium::Station;
    using namespace MaterialModel::Rheology;

    void sum(Field &values, const MPI_Comm comm)
    {
      AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,values.data(),values.size(),MPI_LONG_DOUBLE,MPI_SUM,comm));
    }

    struct NativePoint
    {
      const System::CutSample *shape;
      unsigned int normal;
      std::array<double,9> phase;
      long double Z, H, F, derivative, second, A; //!< Engineering shear, H, F, H', H'' and local slip density.
      long double cross, drive; //!< Partial derivatives of A and H' (tau/G)^2 / 2 with respect to d at fixed f, Z.
    };

    struct Element
    {
      unsigned int number;
      const System::Cell *cell;
      std::vector<NativePoint> points;
    };

    // The finite grid uses replicated, partition-independent coefficient
    // vectors. FE quadrature, elemental matrices and sums remain distributed.
    struct Problem
    {
      const System &system;
      const StationaryLayout &layout;
      const StationaryGrowth &old;
      const RateAndStateFriction &law;
      const PhaseField::CartesianAT1 surface;
      const unsigned int nx, ny, nodes;
      const double compression, rate;
      std::vector<unsigned int> physical, slot, column;
      std::vector<Row> solver;
      std::vector<Element> elements;
      std::vector<Station> parent;
      std::vector<int> inherited;
      std::vector<bool> permitted;
      unsigned int corrections=0, solves=0, pairs=0;
      double worst_bulk=0, worst_phase=0;

      explicit Problem(const System &s)
        : system(s), layout(*s.material.stationary_layout()), old(*s.material.history().stationary->growth),
          law(dynamic_cast<const CurveRateState &>(s.material.friction()).cut_law()),
          surface(layout.lines,s.sim.get_parameters().surface_energy_model,s.sim.get_parameters().phase_discontinuous_penalty),
          nx(surface.nx), ny(surface.ny), nodes((2*nx+1)*(2*ny+1)), compression(s.material.curve_compression()),
          rate(layout.band.seed->interval_rate(old.endpoint.time,s.sim.get_time())),
          physical(s.n), slot(s.friction_dofs,numbers::invalid_unsigned_int),
          column(s.friction_dofs), solver(s.n), permitted(nx)
      {
        bind_elements();
        std::map<unsigned int,int> previous;
        for (unsigned int j=0; j<old.endpoint.stations.size(); ++j)
          previous.emplace(old.endpoint.stations[j].cut,j);
        for (const auto x : old.pending)
          permitted.at(x)=true;
        for (unsigned int k=0; k<slot.size(); ++k)
          {
            const auto &position=layout.rule.cuts[k].position;
            column[k]=std::upper_bound(layout.lines[0].begin(),layout.lines[0].end(),position[0])-layout.lines[0].begin()-1;
            if (previous.count(k))
              permitted[column[k]]=true;
          }
        for (unsigned int k=0; k<slot.size(); ++k)
          if (permitted[column[k]])
            {
              slot[k]=parent.size();
              const int j=previous.count(k) ? previous.at(k) : -1;
              inherited.push_back(j);
              if (j>=0)
                parent.push_back(old.endpoint.stations[j]);
              else
                parent.push_back({k,old.endpoint.time,layout.band.initial_age(layout.rule.cuts[k].position),0,0,0,0,0});
            }
      }

      // Physical displacement and pressure indices include the prescribed
      // walls and lower-left pressure pin. The correction has zero trace.
      double lift(unsigned int i) const
      {
        if (i>=nodes)
          return 0;
        const unsigned int j=i/(2*nx+1);
        const auto &y=layout.lines[1];
        return .5*(y[j/2]+y[(j+1)/2])*rate/system.G;
      }

      bool constrained(unsigned int i) const
      {
        if (i>=2*nodes)
          return i==2*nodes;
        const auto x=i%(2*nx+1), y=(i%nodes)/(2*nx+1);
        return x==0 || x==2*nx || y==0 || y==2*ny;
      }

      void bind_elements()
      {
        const auto &s=system;
        const auto &fe=s.sim.get_fe();
        const auto &intro=s.sim.introspection();
        const auto damage=intro.component_indices.compositional_fields[s.field];
        AssertThrow(s.nv==2*nodes && s.phase_begin==old.endpoint.mixed.size() && s.n==s.phase_begin+9*nx*ny,
                    ExcMessage("Finite seed growth requires a fixed Q2/Q1 and Bernstein DG2 grid."));
        std::vector<Row> ids(fe.n_dofs_per_cell());
        for (const auto &cell : s.sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto number=layout.cell_number(cell->vertex(0));
              cell->get_dof_indices(ids);
              for (unsigned int j=0; j<ids.size(); ++j)
                {
                  const auto [component,index]=fe.system_to_component_index(j);
                  if (ids[j]<s.phase_begin)
                    {
                      const bool velocity=ids[j]<s.nv;
                      const auto &base=fe.base_element(velocity ? intro.base_elements.velocities : intro.base_elements.pressure);
                      const auto p=base.unit_support_point(index);
                      const unsigned int degree=velocity ? 2 : 1;
                      const unsigned int x=degree*(number%nx)+std::lround(degree*p[0]);
                      const unsigned int y=degree*(number/nx)+std::lround(degree*p[1]);
                      physical[ids[j]]=(velocity ? component *nodes : 2*nodes)+y*(degree*nx+1)+x;
                    }
                  else if (component==damage)
                    physical[s.phase_begin+(ids[j]-s.solution_phase_begin)]=s.phase_begin+9*number+index;
                }

              const auto &data=s.cells.at(cell->id());
              Element element {number,&data,{}};
              const auto &samples=layout.samples.at(cell->id());
              for (unsigned int q=0; q<samples.size(); ++q)
                {
                  const auto &point=samples[q];
                  NativePoint native {};
                  native.shape=&data.cut_points[q];
                  native.normal=point.index%(4*ny);
                  native.phase=section_basis(point.unit);
                  element.points.push_back(native);
                }
              elements.push_back(std::move(element));
            }
        AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,physical.data(),physical.size(),MPI_UNSIGNED,MPI_MAX,s.comm));
        for (Row i=0; i<s.n; ++i)
          solver.at(physical[i])=i;
        for (Row i=0; i<s.n; ++i)
          AssertThrow(solver[physical[i]]==i,ExcMessage("Incomplete physical stage permutation."));
        unsigned int invalid=0;
        for (const Row i : s.owned)
          if (i<s.phase_begin)
            {
              const auto j=physical[i];
              invalid |= constrained(j)!=bool(s.fixed.count(i));
              if (s.fixed.count(i))
                invalid |= std::abs(s.fixed.at(i)-s.h*lift(j))>1.e-12*s.h*layout.band.seed->loading_rate/s.G;
            }
        AssertThrow(!Utilities::MPI::max(invalid,s.comm),
                    ExcMessage("Finite seed walls must prescribe the affine velocity (loading rate times y/G, 0) with zero pressure datum."));
      }
    };

    // Return the instantaneous diagnostic speed for the separately solved
    // endpoint force. At fixed age the signed resistance is monotone.
    double instantaneous_rate(const RateAndStateFriction &law, double age, double compression, double force)
    {
      double speed=0;
      for (unsigned int i=0; i<100; ++i)
        {
          const auto response=law.signed_response(speed,age,0,compression);
          const double error=response.traction-force;
          if (std::abs(error)<=1.e-14*std::abs(force))
            return speed;
          speed-=error/response.speed_derivative;
        }
      AssertThrow(false,ExcMessage("Endpoint resistance inversion failed."));
      return 0;
    }

    struct Equilibrium
    {
      Problem &problem;
      const System &s;
      const SectionEquilibrium &previous;
      const bool midpoint;
      const double h;
      SectionEquilibrium state;
      Field residual, denominator;
      std::vector<bool> free;

      Equilibrium(Problem &p, double end_time, const SectionEquilibrium *middle)
        : problem(p), s(p.system), previous(middle ? *middle : p.old.endpoint),
          midpoint(middle==nullptr), h((end_time-p.old.endpoint.time)/2),
          residual(s.phase_begin), denominator(p.parent.size()), free(previous.phase.size())
      {
        state.time=midpoint ? p.old.endpoint.time+h : end_time;
        state.shear=p.layout.band.seed->shear(state.time);
        state.phase=previous.phase;
        state.mixed=previous.mixed;
        state.stations=p.parent;
        state.local.resize(p.parent.size()*4*p.ny);
        state.lower.resize(free.size());
        // Predictor only. Both stages must solve the full residual.
        if (!midpoint)
          {
            for (unsigned int i=0; i<state.phase.size(); ++i)
              state.phase[i]+=previous.phase[i]-p.old.endpoint.phase[i];
            for (unsigned int i=0; i<state.mixed.size(); ++i)
              state.mixed[i]+=previous.mixed[i]-p.old.endpoint.mixed[i];
          }
      }

      void section_returns()
      {
        auto &p=problem;
        std::vector<StationaryMoments> moments(p.parent.size());
        for (auto &element : p.elements)
          for (auto &q : element.points)
            {
              const auto &shape=*q.shape;
              long double d=0;
              for (unsigned int i=0; i<9; ++i)
                d+=q.phase[i]*state.phase[9*element.number+i];
              const CohesiveCompliance law(d,s.material.maxwell().m);
              q.H=law.H;
              q.F=law.F;
              q.derivative=law.first;
              q.second=law.second;
              q.Z=static_cast<long double>(state.shear)/s.G;
              for (const auto j : element.cell->velocity_shapes)
                q.Z+=shape.gamma[j]*state.mixed[p.physical[element.cell->indices[j]]];
              if (q.F>0)
                {
                  auto &cut=moments.at(p.slot[shape.cut]);
                  const SectionNumber weight=SectionNumber(shape.dr)*q.F;
                  cut.compliance+=weight/s.G;
                  cut.strain+=weight*q.Z;
                  cut.inventory+=SectionNumber(shape.dr)*q.H;
                }
            }
        StationaryMoments::sum(moments,s.comm);

        for (unsigned int j=0; j<moments.size(); ++j)
          {
            const auto &old=p.parent[j];
            const auto &law=p.law;
            const auto &moment=moments[j];
            const auto C=moment.compliance;
            auto &station=state.stations[j];
            station.compliance=C;
            AssertThrow(moment.inventory*p.compression*law.evolution_effect<s.G*law.slip_distance,
                        ExcMessage("Section weakening condition violated."));
            if (midpoint)
              {
                if (C>0)
                  {
                    const auto result=solve_signed_cut(law,p.compression,old.age,h,C,moment.strain-old.slip);
                    station.rate=result.rate;
                    station.resistance=result.traction;
                    denominator[j]=s.G/result.traction_derivative;
                  }
                else
                  {
                    // A permitted intact column has no inherited inventory.
                    // Only the one-sided derivative enters its first pivot.
                    AssertThrow(p.inherited[j]<0,ExcMessage("A formed section lost capacity."));
                    station.rate=station.resistance=0;
                    denominator[j]=s.G*h/law.signed_response(0,old.age,h,p.compression).speed_derivative;
                  }
              }
            else
              {
                const auto target=SectionNumber(old.slip)+2*SectionNumber(h)*previous.stations[j].rate;
                AssertThrow(C>0,ExcMessage("A prescribed endpoint requires positive midpoint capacity."));
                station.resistance=(moment.strain-target)/C;
                denominator[j]=s.G*C;
              }
            AssertThrow(denominator[j]>0,ExcMessage("Nonpositive section derivative."));
          }
      }

      void evaluate()
      {
        auto &p=problem;
        section_returns();
        Field driving(state.phase.size());
        std::fill(residual.begin(),residual.end(),0);
        std::fill(state.local.begin(),state.local.end(),0);
        for (auto &element : p.elements)
          {
            const auto &cell=*element.cell;
            const auto row=[&](unsigned int j)
            {
              return p.physical[cell.indices[j]];
            };
            // Constant affine shear is divergence-free and has zero
            // interior mixed rows. Its wall reactions are recovered below.
            for (unsigned int u=0; u<cell.velocity_shapes.size(); ++u)
              {
                const auto i=cell.velocity_shapes[u];
                for (const auto j : cell.velocity_shapes)
                  residual[row(i)]+=cell.elasticity(i,j)*state.mixed[row(j)];
                for (unsigned int a=0; a<cell.pressure_shapes.size(); ++a)
                  {
                    const auto j=cell.pressure_shapes[a];
                    const auto entry=cell.pressure_divergence(a,u);
                    residual[row(i)]+=entry*state.mixed[row(j)];
                    residual[row(j)]+=entry*state.mixed[row(i)];
                  }
              }
            for (auto &q : element.points)
              {
                const auto &shape=*q.shape;
                const unsigned int j=p.slot[shape.cut];
                const long double f=j==numbers::invalid_unsigned_int ? 0 : state.stations[j].resistance;
                const auto strain=(q.Z-f/s.G)/(1+q.H);
                const auto area=shape.dr*p.layout.rule.cuts[shape.cut].ds;
                q.A=q.H*strain;
                q.cross=q.derivative*(1-q.F)*strain;
                q.drive=(q.second-2*q.derivative*q.derivative*(1-q.F))*strain*strain/2;
                for (unsigned int i=0; i<9; ++i)
                  driving[9*element.number+i]+=area*q.phase[i]*q.derivative*strain*strain*s.G/2;
                if (j!=numbers::invalid_unsigned_int)
                  state.local[j*4*p.ny+q.normal]=q.A;
                if (q.A!=0)
                  for (const auto i : cell.velocity_shapes)
                    residual[row(i)]-=area*shape.gamma[i]*q.A;
              }
          }
        sum(residual,s.comm);
        sum(driving,s.comm);
        sum(state.local,s.comm);
        state.reaction=p.surface.variation(state.phase);
        for (unsigned int i=0; i<free.size(); ++i)
          state.reaction[i]-=driving[i];
      }

      FaultNewton::ConvergenceTest classify()
      {
        evaluate();
        const auto &p=problem;
        long double bulk=0, phase=0;
        for (unsigned int i=0; i<residual.size(); ++i)
          if (i>=s.nv || !p.constrained(i))
            bulk=std::max(bulk,std::abs(residual[i]));
        for (unsigned int i=0; i<free.size(); ++i)
          {
            state.lower[i]=state.phase[i]==previous.phase[i];
            free[i]=p.surface.interior[i] && p.permitted[i/9%p.nx] &&
                    (!state.lower[i] || state.reaction[i]<-p.surface.tolerance/2);
            if (free[i])
              phase=std::max(phase,std::abs(state.reaction[i])/p.surface.tolerance);
          }
        return {{double(bulk),2.e-18},{double(phase),.96}};
      }

      // Near zero capacity the normal integral strongly couples all
      // phase rows of a column. Release one additional obstacle at a
      // time, checking every waiting reaction again after the pivot.
      void pivot()
      {
        const auto &p=problem;
        std::vector<bool> stiff(p.nx,true), balanced(p.nx,true);
        std::vector<unsigned int> worst(p.nx,numbers::invalid_unsigned_int);
        const auto threshold=std::sqrt(std::numeric_limits<double>::epsilon())*
                             s.sim.get_parameters().surface_energy_model.length_scale;
        for (unsigned int j=0; j<denominator.size(); ++j)
          if (denominator[j]>=threshold)
            stiff[p.column[p.parent[j].cut]]=false;
        for (unsigned int i=0; i<free.size(); ++i)
          if (free[i])
            {
              const auto x=i/9%p.nx;
              if (state.lower[i])
                {
                  if (worst[x]==numbers::invalid_unsigned_int || state.reaction[i]<state.reaction[worst[x]])
                    worst[x]=i;
                }
              else if (std::abs(state.reaction[i])>=.96*p.surface.tolerance)
                balanced[x]=false;
            }
        for (unsigned int i=0; i<free.size(); ++i)
          if (free[i] && state.lower[i] && stiff[i/9%p.nx] && (!balanced[i/9%p.nx] || i!=worst[i/9%p.nx]))
            free[i]=false;
      }

      // Differentiate with f fixed, then add the station Schur complement
      // through [Q^T; -Q] and an identity border. Q differentiates F(Z-f/G)
      // at fixed force, including the variation of compliance. Scale phase rows and
      // columns together so even the first small capacity is resolvable.
      System::Evaluation linearization(Field &scale, std::map<Row,double> &fixed) const
      {
        const auto &p=problem;
        System::Evaluation evaluation;
        auto &matrix=evaluation.jacobian;
        scale.assign(s.n,1);
        Field border_max(free.size());
        for (const auto &element : p.elements)
          {
            const auto &cell=*element.cell;
            const auto &ids=cell.indices;
            const auto first=9*element.number;
            std::vector<unsigned int> moving;
            for (unsigned int i=0; i<9; ++i)
              if (free[first+i])
                moving.push_back(i);
            const auto phase=[&](unsigned int i)
            {
              return p.solver[s.phase_begin+first+i];
            };
            const auto n=ids.size();
            FullMatrix<double> local(n+9,n+9);
            for (unsigned int a=0; a<cell.velocity_shapes.size(); ++a)
              {
                const auto i=cell.velocity_shapes[a];
                for (const auto j : cell.velocity_shapes)
                  local(i,j)=cell.elasticity(i,j);
                for (unsigned int b=0; b<cell.pressure_shapes.size(); ++b)
                  {
                    const auto j=cell.pressure_shapes[b];
                    local(i,j)=local(j,i)=cell.pressure_divergence(b,a);
                  }
              }
            for (const auto &q : element.points)
              {
                const auto &shape=*q.shape;
                if (q.F==0 && moving.empty())
                  continue;
                const auto k=shape.cut;
                const double ds=p.layout.rule.cuts[k].ds;
                const double area=shape.dr*ds;
                const double weight=area/std::sqrt(ds*denominator[p.slot[k]]);
                for (const auto i : cell.velocity_shapes)
                  {
                    const auto test=shape.gamma[i];
                    const double flux=q.F*test;
                    const double moment=weight*flux;
                    matrix[ {ids[i],s.n+k}]+=moment;
                    matrix[ {s.n+k,ids[i]}]-=moment;
                    for (const auto j : cell.velocity_shapes)
                      local(i,j)-=area*flux*shape.gamma[j];
                    for (const auto j : moving)
                      {
                        const double cross=area*test*q.cross*q.phase[j];
                        local(i,n+j)-=cross;
                        local(n+j,i)-=cross;
                      }
                  }
                for (const auto i : moving)
                  {
                    const double moment=weight*q.cross*q.phase[i];
                    matrix[ {phase(i),s.n+k}]+=moment;
                    matrix[ {s.n+k,phase(i)}]-=moment;
                    for (const auto j : moving)
                      local(n+i,n+j)-=area*q.drive*q.phase[i]*q.phase[j];
                  }
              }
            const auto index=[&](unsigned int i)
            {
              return i<n ? ids[i] : phase(i-n);
            };
            for (unsigned int i=0; i<n+9; ++i)
              for (unsigned int j=0; j<n+9; ++j)
                if (local(i,j)!=0)
                  matrix[ {index(i),index(j)}]+=local(i,j);
          }
        // Reuse the distributed FE face tangent. Its Cartesian counterpart
        // evaluates the same first variation without rounding the two traces.
        for (const auto &[ij,value] : s.fracture.stiffness)
          {
            const auto i=s.phase_begin+ij.first, j=s.phase_begin+ij.second;
            if (free[p.physical[i]-s.phase_begin] && free[p.physical[j]-s.phase_begin])
              matrix[ {i,j}]+=value*s.Kf/s.G;
          }
        for (const auto &[ij,value] : matrix)
          if (ij.first>=s.phase_begin && ij.first<s.n && ij.second>=s.n)
            {
              auto &bound=border_max[ij.first-s.phase_begin];
              bound=std::max(bound,std::abs(static_cast<long double>(value)));
            }
        AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,border_max.data(),border_max.size(),MPI_LONG_DOUBLE,MPI_MAX,s.comm));
        for (Row i=s.phase_begin; i<s.n; ++i)
          scale[i]=1/std::max(std::sqrt(static_cast<long double>(s.Kf)/s.G),border_max[i-s.phase_begin]);
        for (auto &[ij,value] : matrix)
          {
            if (ij.first<s.n)
              value*=scale[ij.first];
            if (ij.second<s.n)
              value*=scale[ij.second];
          }
        evaluation.residual=s.midpoint_vector();
        for (const Row i : s.owned)
          {
            const auto j=p.physical[i];
            if (i<s.phase_begin ? p.constrained(j) : !free[j-s.phase_begin])
              fixed[i]=0;
            else
              evaluation.residual[i]=i<s.phase_begin ? residual[j] : state.reaction[j-s.phase_begin]*scale[i]/s.G;
          }
        evaluation.residual.update_ghost_values();
        return evaluation;
      }

      Field correction()
      {
        Field scale;
        std::map<Row,double> fixed;
        auto evaluation=linearization(scale,fixed);
        const auto solve=[&]()
        {
          ++problem.solves;
          const auto change=s.solve_prescribed_rows(evaluation,fixed);
          Field delta(s.n);
          for (const Row i : s.owned)
            delta[problem.physical[i]]=scale[i]*change[i];
          sum(delta,s.comm);
          return delta;
        };

        try
          {
            return solve();
          }
        catch (const ExcNonlinearSolverNoConvergence &)
          {
            // Near first slip the normal integral can give several DG
            // functions with the same strike factor almost identical
            // scaled columns in the border. Form their differences before
            // multiplying by a correction. This is a right change of basis
            // only. All rows, residuals, budgets and bounds are unchanged.
            const auto &p=problem;
            std::vector<Row> first(3*p.nx,s.n);
            std::map<Row,std::vector<Row>> differences;
            for (unsigned int i=0; i<free.size(); ++i)
              if (free[i])
                {
                  const Row j=p.solver[s.phase_begin+i];
                  if (scale[j]<std::sqrt(s.G/s.Kf))
                    {
                      auto &pivot=first[3*(i/9%p.nx)+i%3];
                      if (pivot==s.n)
                        pivot=j;
                      else
                        differences[pivot].push_back(j);
                    }
                }
            // A smooth phase increment can lose its residual polish to
            // rounding in either basis. Retain the direct correction in
            // the precision of the stationary state if this happens.
            const auto refined_solve=[&]()
            {
              s.sim.get_pcout() << "   Retrying stationary correction with extended precision increments at "
                                << state.time << " s." << std::endl;
              ++problem.solves;
              const auto change=s.solve_refined_direct_correction(evaluation,fixed);
              Field delta(s.n);
              for (Row j=0; j<s.n; ++j)
                delta[p.physical[j]]=scale[j]*change[j];
              return delta;
            };
            if (differences.empty())
              {
                if (s.distributed)
                  throw;
                return refined_solve();
              }

            s.sim.get_pcout() << "   Retrying stationary correction in phase difference coordinates at "
                              << state.time << " s." << std::endl;
            auto &matrix=evaluation.jacobian;
            for (const auto &[ij,value] : matrix)
              if (const auto group=differences.find(ij.second); group!=differences.end())
                for (const Row j : group->second)
                  matrix[ {ij.first,j}]-=value;

            Field delta;
            try
              {
                delta=solve();
              }
            catch (const ExcNonlinearSolverNoConvergence &)
              {
                if (s.distributed)
                  throw;
                delta=refined_solve();
              }
            for (const auto &[pivot,others] : differences)
              for (const Row j : others)
                delta[p.physical[pivot]]-=scale[pivot]*delta[p.physical[j]]/scale[j];
            return delta;
          }
      }

      void advance()
      {
        pivot();
        for (;;)
          {
            const auto delta=correction();
            bool crossing=false;
            for (unsigned int i=0; i<free.size(); ++i)
              if (free[i] && state.phase[i]+delta[s.phase_begin+i]<previous.phase[i])
                {
                  free[i]=false;
                  state.phase[i]=previous.phase[i];
                  crossing=true;
                }
            if (crossing)
              {
                evaluate();
                continue;
              }
            for (unsigned int i=0; i<state.mixed.size(); ++i)
              state.mixed[i]+=delta[i];
            for (unsigned int i=0; i<free.size(); ++i)
              {
                state.phase[i]+=delta[s.phase_begin+i];
                AssertThrow(state.phase[i]<1,ExcMessage("Stationary phase singularity."));
              }
            return;
          }
      }

      SectionEquilibrium solve()
      {
        FaultNewton::Callbacks callbacks;
        callbacks.evaluate_initial=[&](bool)
        {
          return classify();
        };
        callbacks.compute_direction=[&](unsigned int)
        {
          try
            {
              advance();
            }
          catch (const ExcNonlinearSolverNoConvergence &)
            {
              s.sim.get_pcout() << "   Stationary correction failed at " << state.time
                                << " midpoint " << midpoint << " minimum effective length "
                                << *std::min_element(denominator.begin(),denominator.end()) << std::endl;
              throw;
            }
          return true;
        };
        callbacks.evaluate_trial=[&](double)
        {
          return classify();
        };
        callbacks.install_next_iterate=[]() {};
        callbacks.report_iteration=[&](unsigned int n,const FaultNewton::ConvergenceTest &test)
        {
          if (test.converged())
            {
              problem.worst_bulk=std::max(problem.worst_bulk,test.mechanics.error);
              problem.worst_phase=std::max(problem.worst_phase,test.secondary.error);
            }
          if (n>=10)
            s.sim.get_pcout() << "   Stationary pivot " << n << " at " << state.time
                              << " mixed " << test.mechanics.error << " phase ratio " << test.secondary.error << std::endl;
        };
        unsigned int backtracks=0;
        try
          {
            problem.corrections+=FaultNewton::iterate(s.sim.get_parameters().max_nonlinear_iterations, {0,1,false,true},
                                                      callbacks,backtracks);
          }
        catch (const ExcNonlinearSolverNoConvergence &)
          {
            unsigned int row=numbers::invalid_unsigned_int;
            long double worst=0;
            for (unsigned int i=0; i<free.size(); ++i)
              if (free[i] && std::abs(state.reaction[i])>worst)
                {
                  row=i;
                  worst=std::abs(state.reaction[i]);
                }
            s.sim.get_pcout() << "   Failed stationary equilibrium at " << state.time
                              << " s, free phase row " << row << ", absolute reaction " << worst
                              << " J/m, prescribed solves " << problem.solves << std::endl;
            throw;
          }
        const auto &p=problem;
        // Reintegrate A independently of the condensed return. In particular
        // the first positive capacity can be far below double precision
        // relative to the compliance of an older station.
        Field inventory(state.stations.size());
        for (const auto &element : p.elements)
          for (const auto &q : element.points)
            if (const auto j=p.slot[q.shape->cut]; j!=numbers::invalid_unsigned_int)
              inventory[j]+=q.shape->dr*q.A;
        sum(inventory,s.comm);
        state.variation.resize(state.local.size());
        for (unsigned int j=0; j<state.stations.size(); ++j)
          {
            auto &station=state.stations[j];
            AssertThrow(station.compliance>0,ExcMessage("Outgoing section has no positive capacity."));
            const auto &old=p.parent[j];
            const auto speed=midpoint ? station.rate : previous.stations[j].rate;
            const auto duration=midpoint ? h : 2*h;
            AssertThrow(h*std::abs(speed)<=.43*p.law.slip_distance,ExcMessage("Section travel exceeds the age increment limit."));
            station.age=cut_age(p.law,old.age,speed,duration);
            station.slip=old.slip+duration*speed;
            AssertThrow(std::abs(station.slip-inventory[j])<1.e-15L,
                        ExcMessage("Section slip differs from the integrated local shear by at least 1e-15 m."));
            station.travel=old.travel+duration*std::abs(speed);
            if (!midpoint)
              station.rate=instantaneous_rate(p.law,station.age,p.compression,station.resistance);
            const int prior=midpoint ? p.inherited[j] : int(j);
            for (unsigned int q=0; q<4*p.ny; ++q)
              {
                const auto index=j*4*p.ny+q;
                const auto before=prior*4*p.ny+q;
                state.variation[index]=(prior<0 ? 0 : previous.variation[before])+
                                       std::abs(state.local[index]-(prior<0 ? 0 : previous.local[before]));
              }
          }
        return std::move(state);
      }
    };

    // Integrate a constant shear virtual displacement on the walls.
    // Its work uses endpoint trapezoids. Friction uses the midpoint return.
    // A converged trial remains disposable until the Simulator accepts it.
    void balance_pair(const Problem &p, StationaryGrowth &pair, Balance &balance)
    {
      const auto &s=p.system;
      const auto &end=pair.endpoint;
      const auto &start=p.old.endpoint;
      const auto area=(p.layout.lines[0].back()-p.layout.lines[0].front())*
                      (p.layout.lines[1].back()-p.layout.lines[1].front());
      long double resultant=(start.shear+end.shear)*area, friction=0, radiation=0;
      for (unsigned int j=0; j<p.parent.size(); ++j)
        {
          const auto &old=p.parent[j], &mid=pair.midpoint.stations[j], &station=end.stations[j];
          const auto ds=p.layout.rule.cuts[mid.cut].ds;
          const auto slip=station.slip-old.slip;
          const auto damping=mid.rate*p.law.damping;
          resultant-=s.G*ds*(old.slip+station.slip);
          radiation+=ds*damping*slip;
          friction+=ds*(mid.resistance-damping)*slip;
        }
      const long double work=(end.shear-start.shear)*resultant/(2*s.G);
      AssertThrow(friction>=0 && radiation>=0,ExcMessage("Negative stationary section dissipation."));
      pair.wall_work=p.old.wall_work+work;
      pair.friction=p.old.friction+friction;
      pair.radiation=p.old.radiation+radiation;
      balance.prescribed_velocity_work=work;
      balance.friction_work=friction+radiation;

      Field storage(2);
      for (const auto &element : p.elements)
        {
          const auto &cell=*element.cell;
          for (const auto i : cell.velocity_shapes)
            for (const auto j : cell.velocity_shapes)
              storage[0]+=s.G/2*end.mixed[p.physical[cell.indices[i]]]*cell.elasticity(i,j)*end.mixed[p.physical[cell.indices[j]]];
          for (const auto &q : element.points)
            {
              const auto &shape=*q.shape;
              const auto j=p.slot[shape.cut];
              if (j==numbers::invalid_unsigned_int)
                continue;
              const long double A=end.local[j*4*p.ny+q.normal];
              const auto weight=s.G/2*shape.dr*p.layout.rule.cuts[shape.cut].ds;
              long double Z=static_cast<long double>(end.shear)/s.G, d=0;
              for (const auto i : cell.velocity_shapes)
                Z+=shape.gamma[i]*end.mixed[p.physical[cell.indices[i]]];
              for (unsigned int i=0; i<9; ++i)
                d+=q.phase[i]*end.phase[9*element.number+i];
              storage[0]+=weight*A*(A-2*Z);
              if (d>0)
                storage[1]+=weight*A*A/CohesiveCompliance(d,s.material.maxwell().m).H;
            }
        }
      sum(storage,s.comm);
      balance.bulk=storage[0]+area*end.shear*end.shear/(2*s.G);
      balance.cohesive=storage[1];
      const auto surface=p.surface.variation(end.phase);
      long double fracture=0;
      for (unsigned int i=0; i<surface.size(); ++i)
        fracture+=end.phase[i]*(surface[i]+p.surface.mass)/2;
      balance.fracture=fracture;
    }

    // Direct search on all virgin rows, including DG neighbors. Surface
    // rows and the assembled mechanical drive are already global here.
    long double minimum(const Problem &p, const SectionEquilibrium &stage)
    {
      long double value=std::numeric_limits<long double>::infinity();
      for (unsigned int i=0; i<stage.phase.size(); ++i)
        {
          if (!p.surface.interior[i])
            AssertThrow(stage.reaction[i]>0,ExcMessage("Exterior obstacle lost stability."));
          else if (!p.permitted[i/9%p.nx])
            value=std::min(value,stage.reaction[i]/p.surface.mass);
        }
      return value;
    }

    std::shared_ptr<StationaryGrowth> probe(Problem &p, const double time)
    {
      auto pair=std::make_shared<StationaryGrowth>();
      pair->target=p.old.target;
      pair->midpoint=Equilibrium(p,time,nullptr).solve();
      pair->endpoint=Equilibrium(p,time,&pair->midpoint).solve();
      ++p.pairs;
      std::ostringstream report;
      report << std::setprecision(17) << "   Stationary pair " << time << " virgin minima "
             << minimum(p,pair->midpoint) << ' ' << minimum(p,pair->endpoint);
      p.system.sim.get_pcout() << report.str() << std::endl;
      return pair;
    }

    void grant(const Problem &p, StationaryGrowth &low, const std::shared_ptr<StationaryGrowth> &high)
    {
      const auto a=minimum(p,low.endpoint), b=minimum(p,high->endpoint);
      const double interval=p.layout.band.seed->targets[p.old.target]-p.old.endpoint.time;
      AssertThrow(a>=0 && a<2.e-9 && b<0 && high->endpoint.time>low.endpoint.time &&
                  high->endpoint.time-low.endpoint.time<2.e-6*interval && p.old.pending.empty(),
                  ExcMessage("Ambiguous or overlapping section entry."));
      std::set<unsigned int> columns;
      for (unsigned int i=0; i<low.endpoint.phase.size(); ++i)
        {
          const auto x=i/9%p.nx;
          if (p.surface.interior[i] && !p.permitted[x] &&
              low.endpoint.reaction[i]/p.surface.mass<=a+1.e-12 &&
              high->endpoint.reaction[i]/p.surface.mass<=b+1.e-12)
            {
              low.ties.push_back(i);
              columns.insert(x);
            }
        }
      AssertThrow(!columns.empty(),ExcMessage("No common tied virgin row across the bracket."));
      low.pending.assign(columns.begin(),columns.end());
      low.high=high;
    }

    // The release repeat-on-failure plugin bounds the number of halvings.
    // This decision uses global rows and hence agrees on every rank.
    void require_isolated_entry(const Problem &p, const SectionEquilibrium &stage, const bool isolated)
    {
      if (isolated)
        return;
      unsigned int row=numbers::invalid_unsigned_int;
      const auto value=minimum(p,stage);
      for (unsigned int i=0; i<stage.phase.size(); ++i)
        if (p.surface.interior[i] && !p.permitted[i/9%p.nx] && stage.reaction[i]/p.surface.mass==value)
          {
            row=i;
            break;
          }
      p.system.sim.get_pcout() << "   Nonisolated entry at " << stage.time << " s, phase row " << row
                               << ", normalized reaction " << value << std::endl;
      throw ExcNonlinearSolverNoConvergence();
    }

    std::shared_ptr<StationaryGrowth> attempt(Problem &p, const double time)
    {
      const auto start=p.old.endpoint.time;
      AssertThrow(p.old.target<p.layout.band.seed->targets.size(),
                  ExcMessage("The simulation extends beyond the prescribed stationary load history."));
      const double target=p.layout.band.seed->targets.at(p.old.target);
      const double interval=target-start;
      const auto tolerance=p.surface.tolerance/p.surface.mass;
      AssertThrow(time>start && time<=target,ExcMessage("The time manager skipped a loading target."));
      auto trial=probe(p,time);
      const auto value=minimum(p,trial->endpoint);
      if (value>=-tolerance)
        {
          require_isolated_entry(p,trial->midpoint,minimum(p,trial->midpoint)>=-tolerance);
          if (time==target)
            ++trial->target;
          else if (value>=0 && value<2.e-9)
            {
              // This is a fresh Simulator attempt at the shortened time.
              // Recheck the sign and ties without retaining a rejected trial.
              const auto high=probe(p,std::min(target,time+1.e-6*interval));
              grant(p,*trial,high);
            }
          return trial;
        }

      require_isolated_entry(p,trial->endpoint,p.old.pending.empty());
      double left=start, right=time;
      auto a=minimum(p,p.old.endpoint), b=value;
      auto high=trial;
      std::shared_ptr<StationaryGrowth> low;
      for (unsigned int count=0; count<60; ++count)
        {
          // Aim for a common work clock. A steep reaction can jump over
          // that numerical target between adjacent representable times.
          // In either case grant() still checks the physical low and high,
          // the bracket width and the intersection of the two tie sets.
          const bool adjacent=std::nextafter(left,right)==right;
          if (low && a>=0 && (a<8.e-15 || adjacent) && right-left<2.e-6*(time-start))
            {
              require_isolated_entry(p,low->midpoint,minimum(p,low->midpoint)>=-tolerance);
              grant(p,*low,high);
              trial->retry_duration=left-start;
              if (trial!=high)
                trial->high=high;
              return trial;
            }
          AssertThrow(!adjacent,ExcMessage("No representable time for an isolated stationary entry."));
          const auto fraction=(a-2.e-15L)/(a-b);
          double next=left+(right-left)*fraction;
          if (fraction<1.e-6 && (a<8.e-15 || right-left>2.e-6*interval))
            next=left+std::min((right-left)/2,1.e-6*(time-start));
          if (fraction>1-1.e-6 && right-left>2.e-6*interval)
            next=right-std::min((right-left)/2,1.e-6*(time-start));
          if (next<=left || next>=right || (count>=15 && (left==start || right==time || count%3==0)))
            next=(left+right)/2;
          auto candidate=probe(p,next);
          const auto minimum_row=minimum(p,candidate->endpoint);
          if (minimum_row>=0)
            {
              left=next;
              a=minimum_row;
              low=candidate;
            }
          else
            {
              right=next;
              b=minimum_row;
              high=candidate;
            }
        }
      AssertThrow(false,ExcMessage("Stationary entry bracket did not converge."));
      return {};
    }
  }

  void CohesiveFaultSystem::solve_stationary_growth(LinearAlgebra::BlockVector &solution,
                                                    History                    &trial,
                                                    Balance                    &balance) const
  {
    Growth::Problem problem(*this);
    trial.step=material.history().step+1;
    trial.time=sim.get_time();
    auto &state=trial.stationary.emplace();
    state.growth=Growth::attempt(problem,trial.time);
    Growth::balance_pair(problem,*state.growth,balance);
    const auto &pair=*state.growth;
    state.work=pair.friction+pair.radiation;
    const auto &old=problem.old.endpoint;
    auto fields=midpoint_vector();
    for (const auto i : owned)
      {
        const auto j=problem.physical[i];
        if (i<nv)
          fields[i]=pair.midpoint.mixed[j]-old.mixed[j]+h*problem.lift(j);
        else if (i<phase_begin)
          fields[i]=pair.midpoint.mixed[j];
        else
          fields[i]=pair.endpoint.phase[j-phase_begin];
      }
    fields.update_ghost_values();
    write_trial_solution(fields,solution);
    for (const auto &[id,cell] : cells)
      {
        auto &out=state.cells[id];
        for (const auto i : cell.indices)
          out.fields.push_back(pair.endpoint.mixed[problem.physical[i]]);
        double area=0;
        for (const auto &point : cell.points)
          {
            area+=point.area;
            for (const auto j : cell.velocity_shapes)
              out.mean_stress+=2*G*out.fields[j]*point.area*point.shapes[j].strain;
          }
        out.mean_stress/=area;
        out.mean_stress+=2*pair.endpoint.shear*problem.layout.plane;
        const auto &samples=problem.layout.samples.at(id);
        for (const auto &q : samples)
          {
            const auto j=problem.slot[q.cut];
            if (j!=numbers::invalid_unsigned_int)
              {
                const auto A=pair.endpoint.local[j*4*problem.ny+q.index%(4*problem.ny)];
                out.mean_stress-=double(2*G*A*q.dr*problem.layout.rule.cuts[q.cut].ds/area)*problem.layout.plane;
              }
          }
      }
    balance.iterations=problem.corrections;
    balance.mechanical=problem.worst_bulk;
    balance.kkt=problem.worst_phase;
    sim.get_pcout() << "   Stationary attempt " << trial.step << " pairs " << problem.pairs
                    << " corrections " << problem.corrections << " solves " << problem.solves
                    << " stations " << pair.endpoint.stations.size() << " grants " << pair.pending.size()
                    << " retry " << pair.retry_duration << " phase ratio " << balance.kkt << std::endl;
  }
}
