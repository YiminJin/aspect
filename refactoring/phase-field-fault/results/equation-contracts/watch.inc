    // Only the unrefined rectangular pilot. A cell and local shape identify
    // a physical row even when MPI ownership changes its global number.
    using Key = std::pair<unsigned int,unsigned int>;
    using Vector = CohesiveFaultSystem::MidpointVector;
    const auto record_rows = [&](const std::string &name, const Vector &residual, const Vector &direction)
    {
      std::ofstream out(name+"-"+std::to_string(Utilities::MPI::this_mpi_process(system.comm))+".txt");
      out << std::setprecision(17);
      for (const auto &[id,cell] : system.cells)
        for (unsigned int j=0; j<cell.indices.size(); ++j)
          {
            const auto i = cell.indices[j];
            const auto block = i < system.nv ? 0 : (i < system.phase_begin ? 1 : 2);
            out << id.get_coarse_cell_id() << ' ' << j << ' ' << block << ' '
                << fields[i] << ' ' << residual[i] << ' ' << direction[i] << '\n';
          }
    };
    const auto replay = [&](Vector &direction)
    {
      std::ifstream common("common.txt");
      if (!common)
        return;
      std::map<Key,double> serial;
      unsigned int cell_number, shape, block;
      double value, residual, step;
      while (common >> cell_number >> shape >> block >> value >> residual >> step)
        serial.emplace(Key {cell_number,shape},step);
      std::map<CohesiveFaultSystem::Index,double> assigned;
      for (const auto &[id,cell] : system.cells)
        for (unsigned int j=0; j<cell.indices.size(); ++j)
          {
            const auto i = cell.indices[j];
            if (system.owned.is_element(i))
              {
                const auto entry = serial.at({id.get_coarse_cell_id(),j});
                AssertThrow(assigned.emplace(i,entry).first->second == entry, ExcInternalError());
              }
          }
      for (const auto i : system.owned)
        direction[i] = assigned.at(i);
      direction.update_ghost_values();
    };
    // Apply the unmasked assembled blocks to the physical step in local
    // entry order, independently of the distributed Krylov multiply.
    const auto observe_action = [&](const CohesiveFaultSystem::Matrix &jacobian, const Vector &step)
    {
      std::vector<double> moments(system.friction_dofs,0.);
      for (const auto &[ij,entry] : jacobian)
        if (ij.first >= system.n)
          moments.at(ij.first-system.n) += entry*step[ij.second];
      Utilities::MPI::sum(moments,system.comm,moments);
      auto action = system.midpoint_vector();
      for (const auto &[ij,entry] : jacobian)
        if (ij.first < system.n)
          {
            const double value = ij.second < system.n ? step[ij.second] : -moments.at(ij.second-system.n);
            action[ij.first] += entry*value;
          }
      system.finish_assembly(action);
      record_rows("action",action,step);
    };
