            if (std::getenv("TRACE_TEN_LEGS") != nullptr)
              {
                AssertThrow(Utilities::MPI::n_mpi_processes(simulator.get_mpi_communicator())==1,ExcInternalError());
                // The first ordinary arrival is both the anchor and the initial
                // state of the diagnostic continuation. Leave it intact for Newton.
                const auto first_remainder=native_remainder;
                const double first_min=minimum_conjugate, first_max=maximum_conjugate;
                History previous=source;
                auto native=incoming;
                auto coefficients=stress;
                LinearAlgebra::BlockVector current(receivers), next;
                next.reinit(current);
                for (unsigned int leg=1;leg<=10;++leg)
                  {
                    const double time=start+leg*duration;
                    std::ofstream out(simulator.get_output_directory()+"leg-"+std::to_string(leg)+".bin",std::ios::binary);
                    for (const auto &[id,points]:native)
                      {
                        auto &parent=previous.cells.at(id);
                        for (unsigned int q=0;q<points.size();++q)
                          {
                            const auto &p=points[q];
                            const std::array<double,5> row={{double(id.get_coarse_cell_id()),double(q),p.phase,
                                  .5*(p.stress[1][1]-p.stress[0][0]),p.cohesive_strain[1][1]-p.cohesive_strain[0][0]}};
                            out.write(reinterpret_cast<const char *>(row.data()),sizeof(row));
                            parent[q]=p;
                          }
                      }
                    out.close();
                    AssertThrow(out.good(),ExcMessage("Could not save continuous history"));
                    if (leg==10)
                      break;
                    previous.time=time;
                    MaterialModel::write_fault_stress_fields(simulator,stress_fields,current,
                      [&](const auto &cell)->const auto & { return coefficients.at(cell->id()); });
                    next=current;
                    Transport::advect_scalar_into(simulator,phase_field_index,phase_inflow,true,current,time,duration,next);
                    auto mobile=project_mobile_strain(stress_fields[0],previous,current,time);
                    coefficients=Transport::advect_stress(simulator,stress_fields,current,inflow,time,duration,&mobile,strain_inflow);
                    native=transported_native_history(coefficients,mobile,stress_fields[0],previous,current,next,time+duration,duration);
                    current=next;
                  }
                native_remainder=first_remainder;
                minimum_conjugate=first_min;
                maximum_conjugate=first_max;
              }
