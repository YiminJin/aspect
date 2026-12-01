// Insert inside accept_step(), immediately after production sample_bulk(solution).
// This observer only reads the converged trial, before the stress writeback.
if constexpr (dim == 2)
  {
    const unsigned int step = this->get_timestep_number();
    if (step <= 2 || step == 32)
      {
        const auto tag = std::to_string(step) + "-r" +
                         std::to_string(Utilities::MPI::this_mpi_process(this->get_mpi_communicator()));
        const auto prefix = this->get_output_directory();
        const auto &section = material.active_section();
        const auto &ex = this->introspection().extractors;
        const auto &mesh_fe = this->get_fe();
        std::ofstream wall(prefix+"wall-"+tag+".csv"), cells(prefix+"cells-"+tag+".csv");
        wall << std::setprecision(17) << "x,y,ux,uy\n";
        cells << "index,cell,x0,y0,h\n" << std::setprecision(17);
        std::ofstream raw(prefix+"band-"+tag+".bin", std::ios::binary);
        const auto &front = section.trace.labels().front().position;
        const auto &base = section.trace.labels().back().position;
        const auto &t = section.trace.segment(0).tangent;
        const auto &n = section.trace.segment(0).normal;
        const auto flags = update_values | update_gradients | update_quadrature_points | update_JxW_values;
        FEFaceValues<dim> face(this->get_mapping(),mesh_fe,QGaussLobatto<dim-1>(3),update_values|update_quadrature_points);
        for (const unsigned int order : {8u})
          {
            FEValues<dim> fe(this->get_mapping(),mesh_fe,QGauss<dim>(order),flags);
            std::vector<SymmetricTensor<2,dim>> D(fe.n_quadrature_points);
            std::vector<double> p(fe.n_quadrature_points), phi(p.size());
            unsigned int active_index = 0;
            for (const auto &cell : this->get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned())
                {
                  fe.reinit(cell);
                  fe[ex.velocities].get_function_symmetric_gradients(solution,D);
                  fe[ex.pressure].get_function_values(solution,p);
                  fe[ex.compositional_fields[material.phase_field]].get_function_values(solution,phi);
                  if (order == 8)
                    {
                      cells << cell->active_cell_index() << ',' << cell->id().to_string() << ','
                            << cell->vertex(0)[0] << ',' << cell->vertex(0)[1] << ','
                            << cell->extent_in_direction(0) << '\n';
                      for (const auto f : cell->face_indices())
                        if (cell->face(f)->at_boundary() && cell->face(f)->center()[1] == base[1])
                          {
                            face.reinit(cell,f);
                            std::vector<Tensor<1,dim>> u(face.n_quadrature_points);
                            face[ex.velocities].get_function_values(solution,u);
                            for (unsigned int j=0;j<u.size();++j)
                              wall << face.quadrature_point(j)[0] << ',' << face.quadrature_point(j)[1]
                                   << ',' << u[j][0] << ',' << u[j][1] << '\n';
                          }
                    }
                  for (unsigned int q=0; q<p.size(); ++q)
                    {
                      const auto &x = fe.quadrature_point(q);
                      const auto a = section.profile.sample(x,phi[q]);
                      if (a.chi==0.) continue;
                      const double d = (x-front)*n, from_base = (x-base)*t;
                      const auto unit = this->get_mapping().transform_real_to_unit_cell(cell,x);
                      const auto parent = bulk_stress_offset(cell,x,unit);

                      const auto physical = material.endpoint_stress(cell,x,phi[q],D[q]);
                      const auto source = slip_stress(x,phi[q]);
                      const auto stored_offset = physical-material.viscous_stress(D[q],x)-parent;
                      const auto k = a.foot.first_vertex;
                      const double V=a.rate(trial_rates), I=a.foot.interpolate(section.profile.normal_integrals()[k],
                                                                              section.profile.normal_integrals()[k+1]);
                      double raw_section=0., filtered=0.;
                      if (order==8 && a.chi!=0.)
                        {
                          const auto &at_point=points.at(active_index++);
                          AssertThrow(at_point.volume==fe.JxW(q) && at_point.transfer.chi==a.chi,ExcInternalError());
                          raw_section=at_point.raw_compression;
                          filtered=at_point.compression;
                        }
                      const auto components = [&](const auto &v)
                      {
                        for (const double c : {v[0][0],v[1][1],v[0][1]})
                          raw.write(reinterpret_cast<const char *>(&c),sizeof(double));
                      };
                      // Full cells, including every inactive/wedge point, for a Q8/Q3 moment check.
                      for (const double c : {double(cell->active_cell_index()),double(order),double(q),
                                             x[0],x[1],fe.JxW(q),d,from_base,phi[q],a.chi,double(k),a.foot.xi,I,V,
                                             material.effective_maxwell_viscosity(x),p[q],raw_section,filtered})
                        raw.write(reinterpret_cast<const char *>(&c),sizeof(double));
                      components(D[q]); components(source); components(parent); components(stored_offset); components(physical);
                    }
                }
            if (order==8) AssertThrow(active_index==points.size(),ExcInternalError());
          }
        raw.close(); cells.close(); wall.close();
        AssertThrow(raw && cells && wall,ExcIO());
      }
  }
