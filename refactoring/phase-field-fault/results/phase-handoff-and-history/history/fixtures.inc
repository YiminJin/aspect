        // Two independent extra calls on private sources, after the real
        // incoming leg. Keep the ordinary parcel_parent for mechanics.
        for (const bool ramp : {false,true})
          {
            if (!ramp && quadrature_order != 6)
              continue;
            auto fixture = accepted;
            const auto rank = Utilities::MPI::this_mpi_process(simulator.get_mpi_communicator());
            observer.ramp = ramp;
            observer.output.open(simulator.get_output_directory() + (ramp ? "ramp-" : "cubic-") + std::to_string(rank) + ".txt");
            observer.output << std::setprecision(17);
            Stress plane;
            plane[0][0] = -.5;
            plane[1][1] = .5;
            for (const auto &cell : simulator.get_dof_handler().active_cell_iterators())
              if (cell->is_locally_owned())
                {
                  const auto &rule = native_quadrature(cell->id());
                  const double left = cell->vertex(0)[0];
                  const double fraction = point_law.degradation(ramp && left == 1. ? 0. : .2).fraction();
                  for (unsigned int q=0; q<rule.size(); ++q)
                    {
                      const double x = left + .25*rule.point(q)[0];
                      const double xi = 2.*rule.point(q)[0]-1.;
                      const double z = ramp ? x-1. : 2.+.5*xi*(5.*xi*xi-3.);
                      auto &point = fixture.cells.at(cell->id())[q];
                      point.cohesive_strain = (1.e-5*z*fraction)*plane;
                      point.signed_shear = 1.e-4*(x-1.);
                      point.absolute_shear = 1.e-4*(2.+x);
                    }
                }
            // RUN LEG
            observer.output.close();
          }
