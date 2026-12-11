    std::map<Index,std::pair<unsigned int,unsigned int>> identities;
    std::ofstream recovery_trace, shape_trace, displacement_trace;
    if (publish)
      {
        const auto suffix="-"+std::to_string(Utilities::MPI::this_mpi_process(comm))+".bin";
        recovery_trace.open(sim.get_output_directory()+"recovery"+suffix,std::ios::binary);
        shape_trace.open(sim.get_output_directory()+"shapes"+suffix,std::ios::binary);
        displacement_trace.open(sim.get_output_directory()+"displacement"+suffix,std::ios::binary);
        const auto &fe=sim.get_fe();
        std::vector<Index> ids(fe.n_dofs_per_cell());
        for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(ids);
              for (unsigned int j=0;j<ids.size();++j)
                if (ids[j]<nv)
                  {
                    const auto key=fe.system_to_component_index(j);
                    identities[ids[j]]=key;
                    // Preserve d directly, before any division by the half-duration.
                    const auto support=sim.get_mapping().transform_unit_to_real_cell(cell,fe.base_element(fe.system_to_base_index(j).first.first).unit_support_point(fe.system_to_base_index(j).second));
                    const std::array<double,7> row={{double(cell->id().get_coarse_cell_id()),double(key.first),
                          double(key.second),support[0],support[1],stage_fields[ids[j]],double(j)}};
                    displacement_trace.write(reinterpret_cast<const char *>(row.data()),sizeof(row));
                  }
            }
      }
