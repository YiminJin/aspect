/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/postprocess/growing_fault_history.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/cohesive_curve_history.h>
#include <aspect/geometry_model/interface.h>
#include <deal.II/fe/fe_values.h>
#include <filesystem>
#include <fstream>
#include <regex>

namespace aspect::Postprocess
{
  namespace
  {
    // Existing readers glob the rank-local files for a given step. When a
    // frame is rewritten, retire only this exporter's obsolete files for it.
    void remove_obsolete_files(const std::string  &directory,
                               const std::string  &step,
                               const unsigned int n_ranks,
                               const bool         has_balance)
    {
      const std::regex shard("(points|fields|memory)-"+step+"-r([1-9][0-9]*)\\.(csv|txt)");
      for (const auto &entry : std::filesystem::directory_iterator(directory))
        {
          const std::string name = entry.path().filename().string();
          std::smatch match;
          unsigned int owner;
          const bool obsolete_shard = (std::regex_match(name, match, shard)
                                       && ((match[1]=="memory") == (match[3]=="txt"))
                                       && (std::istringstream(match[2].str()) >> owner)
                                       && owner >= n_ranks);
          if (obsolete_shard
              || (!has_balance && name=="balance-"+step+".csv"))
            {
              AssertThrow(!entry.is_directory(), ExcMessage("Cannot remove directory "+entry.path().string()));
              std::filesystem::remove(entry.path());
            }
        }
    }
  }

  template <int dim>
  void GrowingFaultHistory<dim>::initialize()
  {
    const auto *fault = dynamic_cast<const MaterialModel::PhaseFieldFault<dim> *>(&this->get_material_model());
    AssertThrow(dim == 2 && fault && fault->uses_coupled_phase_mechanics(),
                ExcMessage("The growing fault history exporter requires the two-dimensional phase field fault "
                           "material with the midpoint fault phase composition method."));
  }

  template <int dim>
  std::pair<std::string,std::string> GrowingFaultHistory<dim>::execute(TableHandler &)
  {
    if constexpr(dim==2)
      {
        const auto &material = dynamic_cast<const MaterialModel::PhaseFieldFault<2> &>(this->get_material_model()).cohesive_history();
        const auto &history=material.history();
        const auto curve=material.curve_at(history.time);
        const auto comm=this->get_mpi_communicator();
        const auto rank=Utilities::MPI::this_mpi_process(comm);
        const auto path=this->get_output_directory();
        const auto tag=Utilities::int_to_string(history.step,4);
        const auto &fe=this->get_fe();
        const auto &solution=this->get_solution();
        const auto c=this->introspection().component_indices.compositional_fields[material.phase_field()];
        const auto n_ranks = Utilities::MPI::n_mpi_processes(comm);
        const std::string suffix = tag+"-r"+std::to_string(rank);
        const std::string point_file = path+"points-"+suffix+".csv";
        const std::string field_file = path+"fields-"+suffix+".csv";
        std::string error;
        const auto finish_file = [&error](std::ofstream &out, const std::string &filename)
        {
          // Opening, a buffered write, and the final flush can each fail.
          out.close();
          if (!out && error.empty())
            error = "Could not write or close "+filename;
        };
        std::ofstream points(point_file);
        std::ofstream coefficients(field_file);
        const auto *layout=material.stationary_layout();
        points<<std::setprecision(17);
        if (layout)
          points<<"cell,sample,x,y,weight,cut,segment,phi,tau_tn,recoverable_shear,signed_shear,absolute_shear\n";
        else
          points<<"cell,q,x,y,weight,node_left,xi,phi,tauxx,tauyy,tauzz,tauxy,Axx,Ayy,Azz,Axy,signed_shear,absolute_shear\n";
        coefficients<<std::setprecision(17)<<"cell,component,local,value\n";
        for (const auto &cell:this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
              cell->get_dof_indices(ids);
              for (unsigned int i=0; i<ids.size(); ++i)
                {
                  const auto [component,j]=fe.system_to_component_index(i);
                  coefficients<<cell->id()<<','<<component<<','<<j<<','<<solution[ids[i]]<<'\n';
                }
              if (layout)
                {
                  const auto &samples=layout->samples.at(cell->id());
                  const auto &states=history.stationary->cells.at(cell->id()).samples;
                  for (unsigned int q=0; q<samples.size(); ++q)
                    {
                      const auto &sample=samples[q];
                      const auto &state=states[q];
                      const auto x=this->get_mapping().transform_unit_to_real_cell(cell,sample.unit);
                      const double area=layout->rule.cuts[sample.cut].ds*sample.dr;
                      points<<cell->id()<<','<<sample.index<<','<<x[0]<<','<<x[1]<<','<<area<<','
                            <<sample.cut<<','<<sample.segment<<','<<double(sample.reference.phase)<<','
                            <<double(state.stress)<<','<<double(state.shear)<<','
                            <<double(state.signed_shear)<<','<<double(state.absolute_shear)<<'\n';
                    }
                  continue;
                }
              const auto &rule=material.native_quadrature(cell->id());
              FEValues<2> values(this->get_mapping(),fe,rule,update_values|update_JxW_values|update_quadrature_points);
              values.reinit(cell);
              std::vector<double> phase(rule.size());
              values[FEValuesExtractors::Scalar(c)].get_function_values(solution,phase);
              for (unsigned int q=0; q<phase.size(); ++q)
                {
                  const auto &point_history=history.cells.at(cell->id())[q];
                  const auto &p=values.quadrature_point(q);
                  points<<cell->id()<<','<<q<<','<<p[0]<<','<<p[1]<<','<<values.JxW(q)<<',';
                      const auto foot=curve.project(p);
                      points<<(foot.active ? static_cast<int>(foot.first_vertex) : -1)<<','<<(foot.active ? foot.xi : 0.);
                  points<<','<<phase[q];
                  for (const auto *tensor:
                  {
                    &point_history.stress,&point_history.cohesive_strain
                  })
                  points<<','<<(*tensor)[0][0]<<','<<(*tensor)[1][1]<<','<<(*tensor)[2][2]<<','<<(*tensor)[0][1];
                  points<<','<<point_history.signed_shear<<','<<point_history.absolute_shear<<'\n';
                }
            }
        finish_file(points, point_file);
        finish_file(coefficients, field_file);
        dealii::Utilities::System::MemoryStats memory;
        dealii::Utilities::System::get_memory_stats(memory);
        const std::string memory_file = path+"memory-"+suffix+".txt";
        std::ofstream usage(memory_file);
        const auto sample_bytes=layout ? sizeof(GrowingFault::StationaryState::Native) : sizeof(GrowingFault::PointHistory);
        usage<<memory.VmHWM<<" KiB peak RSS, "<<sample_bytes<<" bytes/native point history\n";
        finish_file(usage, memory_file);
        if (rank==0)
          {
            if (layout)
              {
                const std::string name=path+"cuts-"+tag+".csv";
                std::ofstream cuts(name);
                cuts<<std::setprecision(17)<<"cut,x,y,ds,age,slip,travel,midpoint_rate,midpoint_traction,midpoint_age\n";
                for (unsigned int k=0; k<layout->rule.cuts.size(); ++k)
                  {
                    const auto &cut=layout->rule.cuts[k];
                    const auto &station=history.stationary->stations[k];
                    cuts<<k<<','<<cut.position[0]<<','<<cut.position[1]<<','<<cut.ds<<','
                        <<double(station.age)<<','<<double(station.slip)<<','<<double(station.travel)<<','
                        <<double(station.rate)<<','<<double(station.traction)<<','<<double(station.midpoint_age)<<'\n';
                  }
                finish_file(cuts,name);
              }
            if (material.has_accepted_balance())
              {
                const std::string balance_file = path+"balance-"+tag+".csv";
                std::ofstream book(balance_file);
                const auto &b=material.balance();
                const double external=layout ? history.stationary->body_work : b.prescribed_velocity_work;
                book<<std::setprecision(17)<<"step,time,bulk,cohesive,fracture,Wext,Db,Dc,Df,phase_remainder,phase_work,energy_change,mechanical_residual,phase_KKT,adjoint_error,iterations,transport_energy,projection_energy,outgoing_transport_energy\n"
                    <<history.step<<','<<history.time<<','<<b.bulk<<','<<b.cohesive<<','<<b.fracture<<','<<external<<','<<b.bulk_loss<<','<<b.cohesive_loss
                    <<','<<b.friction_work<<','<<b.compliance_remainder<<','<<b.phase_work<<','<<b.storage_change<<','<<b.mechanical<<','<<b.kkt<<','<<b.adjoint_defect<<','<<b.iterations<<','<<b.transport_energy<<','<<b.projection_energy<<','<<b.outgoing_transport_energy<<'\n';
                finish_file(book, balance_file);
              }
          }

        // Preserve any surviving shards of the old layout if a writer fails.
        const auto failed_rank = Utilities::MPI::min(error.empty() ? n_ranks : rank, comm);
        if (failed_rank < n_ranks)
          {
            error = Utilities::MPI::broadcast(comm, error, failed_rank);
            AssertThrow(false, ExcMessage("Growing fault history writer rank "+std::to_string(failed_rank)+": "+error));
          }

        // A prior frame may contain only a high-numbered rank. Inspect this
        // clock's actual files after all new writers have successfully closed.
        if (rank==0)
          try
            {
              remove_obsolete_files(path,
                                    tag,
                                    n_ranks,
                                    material.has_accepted_balance());
            }
          catch (const std::exception &exc)
            {
              error = exc.what();
            }
        error = Utilities::MPI::broadcast(comm, error, 0);
        AssertThrow(error.empty(), ExcMessage("Growing fault history cleanup on rank 0: "+error));
      }
    return {"Growing fault","native cohesive history"};
  }
  ASPECT_REGISTER_POSTPROCESSOR(GrowingFaultHistory,"phase field fault history",
                                "Write accepted native point history and the physical work ledger. "
                                "Stationary cuts write the endpoint oriented stress tau_tn in Pa at fitted points "
                                "and a separate line table with endpoint histories and the last midpoint return. "
                                "For transported history the native stress columns tauxx, tauyy, tauzz and tauxy are tension-positive "
                                "deviatoric components in Pa at the accepted endpoint.")

  namespace
  {
    aspect::internal::Plugins::RegisterHelper<Interface<2>,GrowingFaultHistory<2>>
    legacy_history_2(&Manager<2>::register_postprocessor,"growing fault history",
                     "Compatibility name for phase field fault history.");
    aspect::internal::Plugins::RegisterHelper<Interface<3>,GrowingFaultHistory<3>>
    legacy_history_3(&Manager<3>::register_postprocessor,"growing fault history",
                     "Compatibility name for phase field fault history.");
  }
}
