/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */

#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator/solver/fault_stage_krylov.h>
#include <aspect/time_stepping/interface.h>
#include <fstream>

// An optional observer of complete attempts, including the discarded hold.
// All mechanics, acceptance and checkpoint operations stay in ASPECT.
namespace aspect::GrowingFault
{
  namespace
  {
    using System=CohesiveFaultSystem;
    using Mode=System::EvaluationMode;
    using Stage=System::MidpointVector;
    using Values=std::vector<double>;
    using Wide=SectionNumber;

    void write(const std::string &filename,const char *data,std::size_t size)
    {
      std::ofstream file(filename,std::ios::binary);
      file.write(data,size);
      AssertThrow(file.good(),ExcMessage("Could not write "+filename));
    }

    void collect(const std::string &filename,const Values &local,const MPI_Comm comm)
    {
      Values values(local.size());
      Utilities::MPI::sum(local,comm,values);
      if (!Utilities::MPI::this_mpi_process(comm))
        write(filename,reinterpret_cast<const char *>(values.data()),values.size()*sizeof(double));
    }

    // Reuse the frozen Stage 12B sample data, never its implementation.
    void cancellation(const MaterialModel::Rheology::RateAndStateFriction &law)
    {
      struct Moment
      {
        Wide driving=0, compliance=0;
        MaterialModel::Rheology::CutResponse result {};
      };
      std::array<Moment,48> moments {};
      std::ifstream input("frozen.txt");
      std::vector<std::array<double,46>> points(1536);
      const auto fraction=[](const auto &row)
      {
        const Wide d=row[8], damage=row[7]*d*(1+d);
        return damage/(damage+(1-d)*(1-d));
      };
      const auto native=[](const auto &p)
      {
        return StationaryState::Native {p[11],2*p[17]};
      };
      for (auto &row : points)
        {
          for (auto &value : row)
            input >> value;
          AssertThrow(input,ExcMessage("Expected the Stage 12B frozen table."));
          auto &cut=moments.at(row[0]);
          const Wide dr=Wide(row[3])/row[4];
          cut.driving+=dr*native(row).slip(fraction(row),row[6],2*row[23],0);
          cut.compliance+=dr*fraction(row)/row[6];
        }
      Wide line=0, area=0, rounded=0;
      for (const auto &row : points)
        {
          auto &cut=moments.at(row[0]);
          const Wide h=row[5];
          if (cut.result.midpoint_age==0)
            {
              cut.result=solve_signed_cut(law,70.e6,row[9],h,cut.compliance,cut.driving);
              line+=2*h*row[4]*cut.result.rate*cut.result.traction;
            }
          const auto force=cut.result.traction;
          const auto hq=native(row).slip(fraction(row),row[6],2*row[23],force);
          area+=2*Wide(row[3])*force*hq;
          rounded+=2*h*row[3]*force*double(hq/h);
        }
      std::ofstream("cancellation.txt") << std::setprecision(17) << double(line) << ' '
                                        << double(area-line) << ' ' << double(rounded-line) << '\n';
    }

    // Both stage and endpoint have the same x-fast Q2 pair / Q1 ordering.
    unsigned int physical_index(const System &system,const unsigned int local,const Point<2> &corner)
    {
      const auto &fe=system.sim.get_fe();
      const auto [component,index]=fe.system_to_component_index(local);
      const bool velocity=component<2;
      const auto &base=system.sim.introspection().base_elements;
      const auto &element=fe.base_element(velocity ? base.velocities : base.pressure);
      const auto x=corner+element.unit_support_point(index)/16.;
      const unsigned int n=velocity ? 32 : 16;
      const auto node=std::lround(n*x[0])+(n+1)*std::lround(n*x[1]);
      return velocity ? 2*node+component : system.nv+node;
    }

    void export_fields(const System &system,const History &candidate,const Stage &z,
                       const System::Evaluation &evaluation,const std::string &prefix)
    {
      const auto &layout=*system.material.stationary_layout();
      const auto &state=*candidate.stationary;
      const auto &old=*system.material.history().stationary;
      const auto n=system.phase_begin;
      Values rows(6*n), samples(10*layout.rule.n_samples);
      std::vector<System::Index> ids(system.sim.get_fe().n_dofs_per_cell());
      for (const auto &cell : system.sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const auto id=cell->id();
            const auto &data=system.cells.at(id);
            const auto &native=state.cells.at(id);
            cell->get_dof_indices(ids);
            unsigned int j=0;
            for (unsigned int i=0; i<ids.size(); ++i)
              if (ids[i]<n)
                {
                  const auto pos=physical_index(system,i,cell->vertex(0));
                  const auto row=ids[i];
                  AssertThrow(row==data.indices[j],ExcInternalError());
                  if (system.owned.is_element(row))
                    {
                      rows[pos]=native.fields.at(j);
                      rows[n+pos]=z[row];
                      rows[2*n+pos]=evaluation.residual[row];
                    }
                  if (row<system.nv)
                    {
                      rows[3*n+pos]+=data.midpoint_load[j];
                      rows[4*n+pos]+=data.initial_load[j];
                    }
                  ++j;
                }

            for (unsigned int q=0; q<native.samples.size(); ++q)
              {
                const auto &point=layout.samples.at(id)[q];
                const auto &value=native.samples[q];
                const auto &cut=layout.rule.cuts[point.cut];
                const auto x=cell->vertex(0)+point.unit/16.;
                const double entries[]= {double(point.cut),double(point.segment),x[0],x[1],point.dr,cut.ds,
                                         double(value.stress),double(value.shear),double(value.signed_shear),
                                         double(value.absolute_shear)
                                        };
                std::copy(std::begin(entries),std::end(entries),samples.begin()+10*point.index);
                for (const auto i : data.velocity_shapes)
                  {
                    const auto local=std::find(ids.begin(),ids.end(),data.indices[i])-ids.begin();
                    const auto pos=physical_index(system,local,cell->vertex(0));
                    const auto change=(value.signed_shear+old.cells.at(id).samples[q].signed_shear)/2;
                    rows[5*n+pos]-=double(change*cut.ds*point.dr*data.cut_points[q].gamma[i]);
                  }
              }
          }
      collect(prefix+"-rows",rows,system.comm);
      collect(prefix+"-samples",samples,system.comm);
      if (!Utilities::MPI::this_mpi_process(system.comm))
        {
          std::ofstream file(prefix+"-cuts");
          file << std::setprecision(17);
          for (const auto &station : state.stations)
            file << double(station.age) << ' ' << double(station.slip) << ' ' << double(station.travel)
                 << ' ' << double(station.rate) << ' ' << double(station.traction) << ' '
                 << double(station.midpoint_age) << '\n';
        }
    }

    void check_tangent(const System &system,const Stage &z,const StationaryState &candidate)
    {
      const auto comm=system.comm;
      const auto rank=Utilities::MPI::this_mpi_process(comm);
      const auto &material=system.material;
      const auto &law=dynamic_cast<const MaterialModel::Rheology::CurveRateState &>(material.friction()).cut_law();
      const auto &layout=*material.stationary_layout();
      const double pressure=material.curve_compression();
      const double c=2*layout.band.half_width*double(layout.fraction)/system.G;
      auto linearization=system.assemble(z,Mode::linearization);
      const FaultStageKrylov exact(system,linearization);

      // Corrupt only the lower border. Replace the total slope by the
      // partial derivative with respect to speed at fixed midpoint age.
      Values ratio(candidate.stations.size());
      for (unsigned int k=0; k<ratio.size(); ++k)
        {
          const auto &station=candidate.stations[k];
          const double v=double(station.rate);
          const auto age=material.history().stationary->stations[k].age;
          const auto fixed=law.resistance(std::abs(v),double(station.midpoint_age),pressure).speed_derivative;
          const auto total=law.signed_response(v,double(age),system.h,pressure).speed_derivative;
          ratio[k]=(system.h/total+c)/(system.h/fixed+c);
        }
      for (auto &[ij,value] : linearization.jacobian)
        if (ij.first>=system.n)
          value*=ratio.at(ij.first-system.n);
      const FaultStageKrylov partial(system,linearization);

      // A shared node belongs to neither disjoint set. There is no local
      // element coupling between the two sets, only the normal moments.
      Values present(system.phase_begin),support(present),cuts(system.friction_dofs),owners(cuts);
      for (const auto &[id,cell] : system.cells)
        {
          for (const auto row : cell.indices)
            present[row]=1.+rank;
          for (const auto &point : cell.cut_points)
            cuts[point.cut]=1.;
        }
      Utilities::MPI::sum(present,comm,support);
      Utilities::MPI::sum(cuts,comm,owners);
      std::ofstream out;
      if (!rank)
        {
          out.open("tangent.txt");
          out << std::setprecision(17);
        }
      for (bool disjoint :
           {
             false,true
           })
        {
          auto direction=system.midpoint_vector();
          for (const auto row : system.owned)
            if (row<system.phase_begin && !system.fixed.count(row) && (!disjoint || support[row]==2))
              direction[row]=(row<system.nv ? 1.e-5 : 1.e-4)*std::sin(.73*(row+1));
          direction.update_ghost_values();
          const auto full=exact.apply(direction);
          // Test the consumed action against independent elimination in
          // physical order as well as the centered residual differences.
          const auto n=system.phase_begin;
          Values physical(3*n);
          std::vector<System::Index> ids(system.sim.get_fe().n_dofs_per_cell());
          for (const auto &cell : system.sim.get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                cell->get_dof_indices(ids);
                for (unsigned int i=0; i<ids.size(); ++i)
                  {
                    const auto row=ids[i];
                    if (row<n && system.owned.is_element(row) && !system.fixed.count(row))
                      {
                        const auto index=physical_index(system,i,cell->vertex(0));
                        physical[index]=direction[row];
                        physical[n+index]=full[row];
                        physical[2*n+index]=!disjoint || support[row]==1;
                      }
                  }
              }
          collect(disjoint ? "cross.bin" : "full.bin",physical,comm);
          const auto frozen=partial.apply(direction);
          for (double epsilon :
               {
                 1.e-2,1.e-3,1.e-4,1.e-5,1.e-6,1.e-7
               })
            {
              const auto perturb=[&](double sign)
              {
                Stage trial=z;
                trial.zero_out_ghost_values();
                trial.add(sign*epsilon,direction);
                trial.update_ghost_values();
                return system.assemble(trial,Mode::residual);
              };
              const auto plus=perturb(1.), minus=perturb(-1.);
              double norm=0., error=0., wrong=0.;
              for (const auto row : system.owned)
                if (row<system.phase_begin && !system.fixed.count(row) && (!disjoint || support[row]==1))
                  {
                    const double fd=(plus.residual[row]-minus.residual[row])/(2*epsilon);
                    norm+=full[row]*full[row];
                    error+=(fd-full[row])*(fd-full[row]);
                    wrong+=(fd-frozen[row])*(fd-frozen[row]);
                  }
              norm=Utilities::MPI::sum(norm,comm);
              error=Utilities::MPI::sum(error,comm);
              wrong=Utilities::MPI::sum(wrong,comm);
              if (!rank)
                out << disjoint << ' ' << epsilon << ' ' << std::sqrt(norm) << ' '
                    << std::sqrt(error/norm) << ' ' << std::sqrt(wrong/norm) << ' '
                    << std::count(owners.begin(),owners.end(),2.) << ' ' << plus.step_diagnostics.mechanical << '\n';
            }
        }
    }

    void observe(const SimulatorAccess<2> &sim,unsigned int attempt)
    {
      const auto &material=dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(sim.get_material_model()).cohesive_history();
      const auto &old=material.history();
      const auto &child=*material.staged_endpoint();
      const auto &layout=*material.stationary_layout();
      const auto comm=sim.get_mpi_communicator();
      const bool root=Utilities::MPI::this_mpi_process(comm)==0;
      const auto bytes=[&](const History &history)
      {
        return layout.save(comm, {},history.step,history.time,*history.stationary,Balance {});
      };
      const auto parent=bytes(old);
      const auto candidate=bytes(child);
      const std::string prefix=std::to_string(attempt);
      const auto &state=*child.stationary;
      if (root)
        {
          if (old.step==0 && std::ifstream("frozen.txt"))
            cancellation(dynamic_cast<const MaterialModel::Rheology::CurveRateState &>(material.friction()).cut_law());
          write(prefix+"-parent",parent.data(),parent.size());
          write(prefix+"-candidate",candidate.data(),candidate.size());
        }
      const auto &solution=sim.get_solution();
      System system(sim,material,solution);
      auto z=system.initial_fields;
      z.zero_out_ghost_values();
      for (const auto row : system.owned)
        if (row<system.phase_begin)
          z[row]=row<system.nv ? system.h*solution[row] : solution[row]/system.G;
      z.update_ghost_values();
      const auto evaluation=system.assemble(z,Mode::endpoint_recovery);
      export_fields(system,child,z,evaluation,prefix);
      if (system.distributed && old.step==8 && 2*system.h==.5/512)
        {
          check_tangent(system,z,state);
          // The largest probe increases the residual well beyond the
          // acceptance threshold. Discard it and recover at the original z.
          const auto again=system.assemble(z,Mode::endpoint_recovery);
          const auto before=bytes(evaluation.trial_history), after=bytes(again.trial_history);
          AssertThrow(before==after,ExcMessage("Discarded perturbation changed endpoint recovery."));
        }
      const auto after=bytes(old);
      const auto staged=bytes(child);
      AssertThrow(parent==after && candidate==staged,ExcMessage("An evaluation changed material history."));
      if (root)
        {
          const auto &ledger=evaluation.step_diagnostics;
          std::ofstream out("attempts.txt",std::ios::app);
          out << std::setprecision(17) << attempt << ' ' << child.step << ' ' << old.time << ' '
              << child.time << ' ' << 2*system.h << ' ' << double(state.work) << ' ' << state.energy
              << ' ' << state.body_work << ' ' << state.energy_error << ' ' << state.endpoint_residual
              << ' ' << state.local_error << ' ' << state.inventory_error << ' ' << state.rate_error
              << ' ' << ledger.mechanical << ' ' << ledger.friction_work << ' ' << ledger.adjoint_defect
              << ' ' << double(state.work-old.stationary->work) << '\n';
        }
    }
  }
}

namespace aspect::TimeStepping
{
  template <int dim>
  class CutAudit : public Interface<dim>, public SimulatorAccess<dim>
  {
    public:
      double execute() override
      {
        if constexpr (dim==2)
          if (this->get_timestep_number()>0)
            GrowingFault::observe(*this,++attempt);
        return std::numeric_limits<double>::max();
      }
    private:
      unsigned int attempt=0;
  };
  ASPECT_REGISTER_TIME_STEPPING_MODEL(CutAudit,"cut audit","Export candidate fields before timestep acceptance.")
}
