// Measurement-only replay inside assemble_stage, after the final residual halo.
// Inspect both cells bracketing the seed centerline in the first intact strip.
if (publish)
  {
    const std::string suffix = std::to_string(parent.step+1)+"-r"+
                               std::to_string(Utilities::MPI::this_mpi_process(comm))+".csv";
    std::ofstream points(sim.get_output_directory()+"tip-points-"+suffix);
    std::ofstream rows(sim.get_output_directory()+"tip-rows-"+suffix);
    points << std::setprecision(17) << "cell,q,x,y,weight,strip,eligible,formed,beta,phi,mid_shear_Pa,friction_Pa,force_Pa,Y_Pa,G_Pa,m,Kf_Pa\n";
    rows << std::setprecision(17) << "cell,row,mass_m2,AT1_J_m,gradient_faces_J_m,drive_J_m,residual_J_m,parent_b,stage_b\n";
    for (const auto &[id,cell] : cells)
      {
        const auto &first=cell.points.front();
        if (first.strip!=36 || std::abs(first.position[1]-.375)>=.03125)
          continue;
        std::map<Index,double> load;
        for (unsigned int q=0; q<cell.points.size(); ++q)
          {
            const auto &p=cell.points[q];
            AssertThrow(p.strip==36 && std::abs(p.position[1]-.375)<.03125,ExcInternalError());
            const auto &trial=trials.at(id)[q];
            const auto response=maxwell.response(material.transported_parent(id)[q],trial.strain_increment,
                                                 trial.phase,h,planes[36],evaluation.roots[36].resistance,
                                                 traction_remainder[36]);
            points << id << ',' << q << ',' << p.position[0] << ',' << p.position[1] << ',' << p.area
                   << ",36," << eligible[36] << ',' << formed[36] << ',' << angles[36] << ',' << trial.phase
                   << ',' << response.stress*planes[36] << ',' << evaluation.roots[36].resistance
                   << ',' << response.force << ',' << response.driving << ',' << G << ',' << maxwell.m << ',' << Kf << '\n';
            for (unsigned int j=0; j<cell.indices.size(); ++j)
              if (cell.indices[j]>=phase_begin)
                load[cell.indices[j]]+=p.area*p.shapes[j].phase*response.driving;
          }
        for (const auto &[i,Y] : load)
          {
            const auto row=i-phase_begin;
            double gradient=0.;
            for (auto entry=fracture.stiffness.lower_bound({row,0});
                 entry!=fracture.stiffness.end() && entry->first.first==row; ++entry)
              gradient+=entry->second*stage_fields[phase_begin+entry->first.second];
            rows << id << ',' << row << ',' << mass[i] << ',' << Kf*mass[i] << ',' << Kf*gradient
                 << ',' << Y << ',' << Kf*evaluation.residual[i] << ',' << lower[i] << ',' << stage_fields[i] << '\n';
          }
      }
  }
