/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator/assemblers/stokes.h>
#include <aspect/simulator.h>

namespace aspect::GrowingFault
{
  namespace
  {
    using Scalar = MaterialModel::Rheology::SectionNumber;
    using SectionValues = std::vector<Scalar>;

    // MPI has no portable binary128 sum. Exchange only per-cut moments,
    // in bytes, then add in rank order without rounding to the FE type.
    void sum_sections(SectionValues &values, const MPI_Comm comm)
    {
      const auto ranks=Utilities::MPI::n_mpi_processes(comm);
      if (ranks==1)
        return;
      SectionValues parts(values.size()*ranks);
      const auto bytes=values.size()*sizeof(Scalar);
      AssertThrowMPI(MPI_Allgather(values.data(),bytes,MPI_BYTE,parts.data(),bytes,MPI_BYTE,comm));
      std::fill(values.begin(),values.end(),0);
      for (unsigned int i=0; i<parts.size(); ++i)
        values[i%values.size()]+=parts[i];
    }
  }

  void StationaryMoments::sum(std::vector<StationaryMoments> &moments, const MPI_Comm comm)
  {
    if (Utilities::MPI::n_mpi_processes(comm)==1)
      return;
    SectionValues values;
    values.reserve(3*moments.size());
    for (const auto &cut : moments)
      values.insert(values.end(),{cut.compliance,cut.inventory,cut.strain});
    sum_sections(values,comm);
    for (unsigned int i=0; i<moments.size(); ++i)
      moments[i]={values[3*i],values[3*i+1],values[3*i+2]};
  }

  namespace
  {
    using Responses=std::vector<MaterialModel::Rheology::CutResponse>;

    Responses solve_sections(const CohesiveFaultSystem &system,
                             const std::vector<StationaryMoments> &moments)
    {
      const auto &material=system.material;
      const auto &law=dynamic_cast<const MaterialModel::Rheology::CurveRateState &>(material.friction()).cut_law();
      const auto &stations=material.history().stationary->stations;
      const auto rank=Utilities::MPI::this_mpi_process(system.comm);
      const auto ranks=Utilities::MPI::n_mpi_processes(system.comm);
      const unsigned int n=moments.size();
      // Partition the scalar returns in material order, independently of
      // which ranks supplied each normal integral. Solve each exactly once.
      Responses result(n);
      std::vector<int> offsets(ranks+1), bytes(ranks);
      for (unsigned int r=0; r<=ranks; ++r)
        offsets[r]=(n*r/ranks)*sizeof(result.front());
      for (unsigned int r=0; r<ranks; ++r)
        bytes[r]=offsets[r+1]-offsets[r];
      unsigned int failed=n;
      for (unsigned int k=n*rank/ranks; k<n*(rank+1)/ranks; ++k)
        {
          const auto &cut=moments[k];
          try
            {
              result[k]=solve_signed_cut(law,material.curve_compression(),stations[k].age,system.h,
                                         cut.compliance,cut.inventory+cut.strain);
            }
          catch (const std::exception &)
            {
              failed=k;
              break;
            }
        }
      failed=Utilities::MPI::min(failed,system.comm);
      if (failed!=n)
        {
          system.sim.get_pcout() << "   Signed return failed on stationary cut " << failed << std::endl;
          throw ExcNonlinearSolverNoConvergence();
        }
      if (ranks>1)
        AssertThrowMPI(MPI_Allgatherv(MPI_IN_PLACE,0,MPI_BYTE,result.data(),bytes.data(),offsets.data(),MPI_BYTE,system.comm));
      return result;
    }

    Scalar magnitude(const Scalar value)
    {
      return value<0 ? -value : value;
    }
  }

  void CohesiveFaultSystem::cache_cut_shapes()
  {
    const auto &layout=*material.stationary_layout();
    const auto &fe=sim.get_fe();
    const auto velocity=sim.introspection().extractors.velocities;
    const auto tangent=material.curve_at(material.history().time).segment(0).tangent;
    const Tensor<1,2> normal({-tangent[1],tangent[0]});
    unsigned int invalid=0;
    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          auto &data=cells.at(cell->id());
          const auto &indices=data.indices;
          const unsigned int count=indices.size();
          std::vector<unsigned int> local;
          for (unsigned int j=0; j<fe.n_dofs_per_cell(); ++j)
            if (fe.system_to_component_index(j).first<=sim.introspection().component_indices.pressure)
              local.push_back(j);
          AssertDimension(local.size(),count);
          const auto &points=layout.samples.at(cell->id());
          if (points.empty())
            continue;
          std::vector<Point<2>> units;
          Values weights;
          for (const auto &point : points)
            {
              units.push_back(point.unit);
              weights.push_back(point.dr*layout.rule.cuts[point.cut].ds/cell->measure());
            }
          FEValues<2> native(sim.get_mapping(),fe,Quadrature<2>(units,weights),update_gradients|update_JxW_values);
          native.reinit(cell);
          for (const auto q : native.quadrature_point_indices())
            {
              const auto &point=points[q];
              const double ds=layout.rule.cuts[point.cut].ds;
              const double dr=native.JxW(q)/ds;
              invalid |= !(dr>0 && std::abs(dr/point.dr-1)<2.e-13);
              CutSample sample {point.cut,(layout.band.section || layout.band.seed) ? point.dr : dr,Values(count)};
              for (const auto j : data.velocity_shapes)
                {
                  sample.gamma[j]=2.*(tangent*(native[velocity].symmetric_gradient(local[j],q)*normal));
                  if (layout.band.section)
                    data.initial_load[j]+=double(point.reference.stress/G*ds*point.dr*sample.gamma[j]);
                }
              data.cut_points.push_back(std::move(sample));
            }
        }
    AssertThrow(!Utilities::MPI::max(invalid,comm),ExcMessage("Stationary sample measure differs from ds dr."));
    if (layout.band.section && material.history().step==0)
      {
        // For the horizontal section the x and y velocity rows test
        // d_r v_s and d_s v_r separately. Include cell interfaces and
        // exclude only the prescribed walls from the equilibrium check.
        auto load=midpoint_vector();
        for (const auto &entry : cells)
          {
            const auto &cell=entry.second;
            for (const auto j : cell.velocity_shapes)
              load[cell.indices[j]]+=cell.initial_load[j];
          }
        finish_assembly(load);
        double squared=0.;
        for (const auto row : owned)
          if (row<nv && !fixed.count(row))
            squared+=load[row]*load[row];
        const double residual=std::sqrt(Utilities::MPI::sum(squared,comm));
        sim.get_pcout() << "   Solved section initial free residual " << residual << " m" << std::endl;
        AssertThrow(residual<2.e-12,ExcMessage("The native reference violates initial equilibrium."));
      }
  }

  namespace
  {
    using System = CohesiveFaultSystem;
    using Stage = System::MidpointVector;

    Scalar shear_increment(const System::Cell &cell, const System::CutSample &point, const Stage &fields)
    {
      Scalar strain=0;
      for (const auto j : cell.velocity_shapes)
        strain+=Scalar(point.gamma[j])*fields[cell.indices[j]];
      return strain;
    }

    std::vector<StationaryMoments> gather_sections(const System &system, const Stage &fields)
    {
      const auto &layout=*system.material.stationary_layout();
      const auto &parent=*system.material.history().stationary;
      std::vector<StationaryMoments> moments(layout.rule.cuts.size());
      system.evaluate_owned_cells([&](const CellId &id,const System::Cell &cell)
      {
        for (const auto row : cell.indices)
          AssertThrow(std::isfinite(fields[row]),ExcNonlinearSolverNoConvergence());
        const auto &old=parent.cells.at(id).samples;
        const auto &samples=layout.samples.at(id);
        for (unsigned int q=0; q<cell.cut_points.size(); ++q)
          {
            const auto &point=cell.cut_points[q];
            moments[point.cut].add(old[q],samples[q].reference.fraction,system.G,point.dr,
                                   shear_increment(cell,point,fields));
          }
      });
      StationaryMoments::sum(moments,system.comm);
      return moments;
    }

    // Independent endpoint check: use the line column and the endpoint
    // reaction, not the midpoint slip correction or the Newton tangent.
    struct EndpointCheck
    {
      Stage residual;
      SectionValues integrals;
      double local_error=0, body_work=0, intact_energy=0;

      explicit EndpointCheck(const System &system)
        : residual(system.midpoint_vector()), integrals(3+2*system.friction_dofs)
      {}

      void recover_bulk(const System &system, const System::Cell &cell, const Stage &fields,
                        const StationaryState::Cell &old, StationaryState::Cell &next)
      {
        const auto &rows=cell.indices;
        next.fields.resize(rows.size());
        for (const auto i : cell.velocity_shapes)
          next.fields[i]=old.fields[i]+2.*fields[rows[i]];
        for (const auto i : cell.pressure_shapes)
          next.fields[i]=2.*fields[rows[i]]-old.fields[i];

        for (const auto i : cell.velocity_shapes)
          {
            double elastic=0;
            for (const auto j : cell.velocity_shapes)
              elastic+=cell.elasticity(i,j)*next.fields[j];
            residual[rows[i]]+=elastic+cell.initial_load[i]-cell.endpoint_load[i];
            intact_energy+=.5*system.G*next.fields[i]*elastic;
            if (system.material.stationary_layout()->band.section)
              intact_energy+=system.G*next.fields[i]*cell.initial_load[i];
            body_work+=2.*system.G*fields[rows[i]]*cell.midpoint_load[i];
          }
        for (unsigned int i=0; i<cell.pressure_shapes.size(); ++i)
          for (unsigned int j=0; j<cell.velocity_shapes.size(); ++j)
            {
              const auto p=cell.pressure_shapes[i], u=cell.velocity_shapes[j];
              const double entry=cell.pressure_divergence(i,j);
              residual[rows[p]]+=entry*next.fields[u];
              residual[rows[u]]+=entry*next.fields[p];
            }
        double area=0.;
        for (const auto &point : cell.points)
          {
            area+=point.area;
            for (const auto j : cell.velocity_shapes)
              next.mean_stress+=2.*system.G*point.area*next.fields[j]*point.shapes[j].strain;
          }
        const auto &layout=*system.material.stationary_layout();
        if (!layout.band.section)
          next.mean_stress+=2.*layout.band.initial_shear*area*layout.plane;
      }

      void recover_sample(const System                  &system,
                          const System::Cell            &cell,
                          const System::CutSample       &point,
                          const StationaryReference     &reference,
                          const StationaryState::Native &old,
                          const Scalar                   strain,
                          const Scalar                   hq,
                          const Scalar                   force,
                          const Scalar                   reaction,
                          StationaryState::Cell         &next)
      {
        const auto &layout=*system.material.stationary_layout();
        const Scalar G=system.G, F=reference.fraction;
        const Scalar area=Scalar(layout.rule.cuts[point.cut].ds)*point.dr;
        const auto state=old.endpoint(system.G,strain,hq);
        next.samples.push_back(state);
        const auto check=reference.spring_increment(G,(old.stress+state.stress)/2-force,old.shear);
        AssertThrow(std::isfinite(double(check)) && std::isfinite(double(state.stress)) &&
                    std::isfinite(double(state.shear)) && std::isfinite(double(state.signed_shear)) &&
                    std::isfinite(double(state.absolute_shear)),ExcNonlinearSolverNoConvergence());
        local_error=std::max(local_error,double(magnitude(check-hq)/system.h));
        integrals[0]+=area*2*hq*force;
        integrals[3+2*point.cut]+=point.dr*hq;
        integrals[4+2*point.cut]+=point.dr*state.inventory(F,system.G);

        Scalar total_strain=0;
        for (const auto j : cell.velocity_shapes)
          total_strain+=Scalar(point.gamma[j])*next.fields[j];
        for (const auto j : cell.velocity_shapes)
          residual[cell.indices[j]]+=double(area*F*(reaction/G-total_strain)*point.gamma[j]);

        // Replace the intact shear square, keeping recoverable storage.
        const auto intact=reference.stress+G*total_strain;
        integrals[1]+=area*(state.stress-intact)*(state.stress+intact)/(2*G);
        integrals[2]+=area*reference.storage_change(G,state.shear);
        if (layout.band.section)
          next.mean_stress+=double(2*area*reference.stress)*layout.plane;
        next.mean_stress-=double(2*area*G*(state.shear-reference.shear))*layout.plane;
      }

      void finish(const System &system, const std::vector<StationaryMoments> &moments,
                  const Responses &returns, System::Evaluation &evaluation)
      {
        const auto &layout=*system.material.stationary_layout();
        const auto &law=dynamic_cast<const MaterialModel::Rheology::CurveRateState &>(system.material.friction()).cut_law();
        const auto &parent=system.material.history();
        auto &trial=evaluation.trial_history;
        trial.step=parent.step+1;
        trial.time=system.sim.get_time();
        auto &next=*trial.stationary;
        const Scalar dt=2*system.h;
        sum_sections(integrals,system.comm);
        next.local_error=Utilities::MPI::max(local_error,system.comm);
        Scalar work=0;
        for (unsigned int k=0; k<moments.size(); ++k)
          {
            const auto &cut=moments[k];
            const auto &old=parent.stationary->stations[k];
            const auto &r=returns[k];
            const auto slip=dt*r.rate;
            next.stations.push_back(old.endpoint(law,r,dt));
            const auto age=next.stations.back().age;
            AssertThrow(age>0 && std::isfinite(double(age)) && std::isfinite(double(old.travel+magnitude(slip))),
                        ExcNonlinearSolverNoConvergence());
            work+=dt*layout.rule.cuts[k].ds*r.rate*r.traction;
            const Scalar inventory=integrals[4+2*k];
            const auto updated=cut.inventory+2*cut.strain-slip;
            const auto reaction=2*r.traction-cut.inventory/cut.compliance;
            next.inventory_error=std::max({next.inventory_error,double(magnitude(inventory-updated)),
                                           double(magnitude(inventory-cut.compliance*reaction))
                                          });
            next.rate_error=std::max(next.rate_error,double(magnitude(integrals[3+2*k]/system.h-r.rate)));
          }
        next.work=parent.stationary->work+work;
        AssertThrow(next.local_error<1.e-14 && next.rate_error<1.e-14 && next.inventory_error<1.e-18,
                    ExcMessage("Stationary normal moment or local shear balance failed."));
        auto &balance=evaluation.step_diagnostics;
        balance.friction_work=double(work);
        balance.adjoint_defect=double(integrals[0]-work);
        AssertThrow(std::isfinite(balance.friction_work) && work>=0 &&
                    std::abs(balance.adjoint_defect)<=1.e-11*std::max(1.e-12,std::abs(balance.friction_work)),
                    ExcMessage("Stationary area and signed line work differ."));
        balance.bulk=Utilities::MPI::sum(intact_energy,system.comm)+double(integrals[1]);
        balance.cohesive=double(integrals[2]);
        next.energy=balance.bulk+balance.cohesive;
        balance.storage_change=next.energy-parent.stationary->energy;
        next.body_work=Utilities::MPI::sum(body_work,system.comm);
        next.energy_error=next.body_work-balance.storage_change-balance.friction_work;
        AssertThrow(std::abs(next.energy_error)<1.e-5,ExcMessage("Stationary elastic energy imbalance."));

        system.finish_assembly(residual);
        double squared=0.;
        for (const auto row : system.owned)
          if (row<system.phase_begin && !system.fixed.count(row))
            squared+=residual[row]*residual[row];
        next.endpoint_residual=std::sqrt(Utilities::MPI::sum(squared,system.comm));
        AssertThrow(next.endpoint_residual<2.e-12,ExcMessage("Stationary endpoint equilibrium failed."));
      }
    };
  }

  void CohesiveFaultSystem::assemble_stationary(const MidpointVector &fields,
                                                const EvaluationMode mode,
                                                Evaluation &evaluation) const
  {
    const auto &layout=*material.stationary_layout();
    const auto &accepted=*material.history().stationary;
    const auto moments=gather_sections(*this,fields);
    const auto returns=solve_sections(*this,moments);
    const bool tangent=mode==EvaluationMode::linearization;
    std::optional<EndpointCheck> endpoint;
    if (mode==EvaluationMode::endpoint_recovery)
      {
        endpoint.emplace(*this);
        evaluation.trial_history.stationary.emplace();
      }

    evaluate_owned_cells([&](const CellId &id,const Cell &cell)
    {
      const auto &old=accepted.cells.at(id);
      const auto &samples=layout.samples.at(id);
      const auto &rows=cell.indices;
      assemble_pressure(cell,fields,tangent,evaluation);
      for (const auto i : cell.velocity_shapes)
        {
          double value=cell.initial_load[i]-cell.midpoint_load[i];
          for (const auto j : cell.velocity_shapes)
            {
              value+=cell.elasticity(i,j)*(old.fields[j]+fields[rows[j]]);
              if (tangent)
                evaluation.jacobian[ {rows[i],rows[j]}]+=cell.elasticity(i,j);
            }
          evaluation.residual[rows[i]]+=value;
        }

      StationaryState::Cell *next=nullptr;
      if (endpoint)
        {
          next=&evaluation.trial_history.stationary->cells[id];
          endpoint->recover_bulk(*this,cell,fields,old,*next);
        }

      for (unsigned int q=0; q<cell.cut_points.size(); ++q)
        {
          const auto &point=cell.cut_points[q];
          const auto k=point.cut;
          const auto &response=returns[k];
          const auto strain=shear_increment(cell,point,fields);
          const auto &native=old.samples[q];
          const auto &reference=samples[q].reference;
          const auto hq=native.slip(reference.fraction,G,strain,response.traction);
          const Scalar area=Scalar(layout.rule.cuts[k].ds)*point.dr;
          const auto change=native.shear-reference.shear+hq;
          for (const auto i : cell.velocity_shapes)
            {
              evaluation.residual[rows[i]]-=double(area*change*point.gamma[i]);
              if (tangent)
                {
                  // Border unknown = traction increment in Pa. Eliminating
                  // its identity row gives A - P Q with Q = -k B.
                  const Scalar moment=reference.fraction*point.dr*point.gamma[i];
                  evaluation.jacobian[ {rows[i],n+k}]+=double(moment*layout.rule.cuts[k].ds/G);
                  evaluation.jacobian[ {n+k,rows[i]}]-=double(moment*response.traction_derivative);
                  for (const auto j : cell.velocity_shapes)
                    evaluation.jacobian[ {rows[i],rows[j]}]-=double(area*reference.fraction*point.gamma[i]*point.gamma[j]);
                }
            }
          if (endpoint)
            endpoint->recover_sample(*this,cell,point,reference,native,strain,hq,response.traction,
                                     2*response.traction-moments[k].inventory/moments[k].compliance,*next);
        }
      if (endpoint)
        {
          double area=0.;
          for (const auto &point : cell.points)
            area+=point.area;
          next->mean_stress/=area;
        }
    });
    if (endpoint)
      endpoint->finish(*this,moments,returns,evaluation);
  }
}
