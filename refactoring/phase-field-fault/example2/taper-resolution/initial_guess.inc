// Private recovery for the granite specimen. Its prescribed velocity function
// extends throughout the box as an affine, exactly solenoidal simple shear.
try
  {
    system.restore_continuity(x);
  }
catch (const ExcNonlinearSolverNoConvergence &)
  {
    const auto &fe=sim.get_fe();
    const auto &history=material.history();
    const double midpoint=(history.step ? history.time : sim.get_parameters().start_time)+system.h;
    std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
    double mismatch=0.;
    for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(indices);
          for (unsigned int j=0;j<indices.size();++j)
            if (indices[j]<system.nv && system.owned.is_element(indices[j]))
              {
                const auto component=fe.system_to_component_index(j).first;
                const auto base=fe.system_to_base_index(j);
                const auto &point=fe.base_element(base.first.first).unit_support_point(base.second);
                const auto position=sim.get_mapping().transform_unit_to_real_cell(cell,point);
                const auto velocity=sim.get_parameters().midpoint_wall_velocity(sim.get_geometry_model(),position,midpoint);
                const double value=system.h*velocity[component];
                const auto fixed=system.fixed.find(indices[j]);
                if (fixed!=system.fixed.end())
                  mismatch=std::max(mismatch,std::abs(value-fixed->second));
                else
                  x[indices[j]]=value;
              }
        }
    mismatch=Utilities::MPI::max(mismatch,system.comm);
    AssertThrow(mismatch<=64.*std::numeric_limits<double>::epsilon()*system.h*.001,
                ExcMessage("Granite affine initial velocity is incompatible with the imposed walls."));
    system.distribute_hanging_values(x);
    sim.get_pcout()<<"   Retrying initial continuity with the affine wall velocity. Wall mismatch "
                   <<mismatch<<" m."<<std::endl;
    system.restore_continuity(x);
  }
