// Private measurement on the returned midpoint. Accepted publications are
// joined by step and duration to the ordinary compact postprocessor. A retry
// overwrites its attempt, and an unpublished trial contributes no history.
if (publish)
  {
    const std::string suffix = std::to_string(parent.step+1)+"-r"+
                               std::to_string(Utilities::MPI::this_mpi_process(comm))+".csv";
    std::ofstream rows(sim.get_output_directory()+"margin-"+suffix);
    rows << std::setprecision(17)
         << "dt,cell,j,x0,y0,hx,hy,patch,eligible,first,lower,stage,upper,AT1,volume,faces,drive,net,normalized\n";
    const auto &fe=sim.get_fe();
    const auto component=sim.introspection().component_indices.compositional_fields[field];
    const auto &element=fe.base_element(fe.component_to_base_index(component).first);
    FEValues<2> volume(sim.get_mapping(),element,QGauss<2>(5),update_gradients|update_JxW_values);
    const double ell=sim.get_parameters().surface_energy_model.length_scale;
    const auto first=std::find(formed.begin(),formed.end(),0u)-formed.begin();
    for (const auto &it:sim.get_dof_handler().active_cell_iterators())
      if (it->is_locally_owned())
        {
          const auto &cell=cells.at(it->id());
          const auto lo=it->vertex(0);
          const double hx=it->extent_in_direction(0), hy=it->extent_in_direction(1);
          const bool patch=lo[0]>=1.125 && lo[0]+hx<=1.15625 && lo[1]>=.34375 && lo[1]+hy<=.375;
          bool movable_strip=false, touches_first=false;
          for (const auto &p:cell.points)
            {
              movable_strip |= eligible[p.strip] && !formed[p.strip];
              touches_first |= static_cast<unsigned int>(first)==p.strip;
            }
          // A single interior taper cell exercises nonzero gradient and face loads
          // against independent quadrature in the initial diagnostic replay.
          const bool control=parent.step==0 && lo[0]==1.0625 && lo[1]==.34375;
          if (!patch && !movable_strip && !touches_first && !control) continue;
          std::array<Index,9> index;
          unsigned int n_local=0;
          for (auto i:cell.indices)
            if (i>=phase_begin) index.at(n_local++)=i;
          AssertThrow(n_local==9,ExcInternalError());
          std::array<double,9> grad{}, drive{};
          volume.reinit(it);
          for (unsigned int q=0;q<volume.n_quadrature_points;++q)
            {
              Tensor<1,2> db;
              for (unsigned int j=0;j<9;++j) db+=stage_fields[index[j]]*volume.shape_grad(j,q);
              for (unsigned int j=0;j<9;++j)
                grad[j]+=2.*Kf*ell*ell*volume.JxW(q)*(db*volume.shape_grad(j,q));
            }
          for (unsigned int q=0;q<cell.points.size();++q)
            {
              const auto &p=cell.points[q];
              const auto &trial=trials.at(it->id())[q];
              const auto k=p.strip;
              const auto r=maxwell.response(material.transported_parent(it->id())[q],trial.strain_increment,
                                            trial.phase,h,planes[k],evaluation.roots[k].resistance,traction_remainder[k]);
              unsigned int j=0;
              for (unsigned int l=0;l<cell.indices.size();++l)
                if (cell.indices[l]>=phase_begin) drive[j++]+=p.area*p.shapes[l].phase*r.driving;
            }
          for (unsigned int j=0;j<9;++j)
            {
              const auto i=index[j], row=i-phase_begin;
              double stiff=0.;
              for (auto e=fracture.stiffness.lower_bound({row,0});e!=fracture.stiffness.end() && e->first.first==row;++e)
                stiff+=Kf*e->second*stage_fields[phase_begin+e->first.second];
              const double base=Kf*mass[i], net=Kf*evaluation.residual[i];
              const bool eligible_row=movable_strip && !fixed.count(i) && stage_fields[i]<upper[i];
              rows<<2*h<<','<<it->id()<<','<<j<<','<<lo[0]<<','<<lo[1]<<','<<hx<<','<<hy<<','<<patch<<','
                  <<eligible_row<<','<<touches_first<<','<<lower[i]<<','<<stage_fields[i]<<','<<upper[i]<<','
                  <<base<<','<<grad[j]<<','<<stiff-grad[j]<<','<<drive[j]<<','<<net<<','<<net/base<<'\n';
            }
        }
    rows.close();
    AssertThrow(rows.good(),ExcMessage("Failed to write granite margin measurement."));
  }
