        // Dry test at one receiving site, H=3. Supply the exact resolved
        // change and zero remainders. No value returns to the actual solve.
        if (end_time == duration && Utilities::MPI::this_mpi_process(comm) == 0)
          {
            std::ofstream stream("crossing.csv");
            stream << "donor_H,receiver_H,low,high,raw,limited\n" << std::setprecision(17);
            const auto phase_for = [&](const double H)
            {
              const double c = H / point_law.m;
              return 2.*c/(1.+2.*c+std::sqrt(1.+8.*c));
            };
            PointHistory site;
            site.cohesive_strain = .015*curve_plane;
            const double donors[] = {3., 1., 0.};
            for (const double H : donors)
              {
                IncomingPoint receiver;
                receiver.accepted_phase = receiver.phase = phase_for(3.);
                const Stress donor_strain = (.005*H)*curve_plane;
                ConjugateBounds range;
                range.include(point_law,phase_for(3.),site.cohesive_strain,curve_plane);
                range.include(point_law,phase_for(H),donor_strain,curve_plane);
                const double mobile = H > 0. ? .005*(1.+H) : 0.;
                const Stress change = (mobile-.020)*curve_plane;
                stream << H << ",3," << range.minimum << ',' << range.maximum;
                const ConjugateBounds tests[] = {ConjugateBounds(), range};
                for (const auto &test : tests)
                  {
                    reconstruct_native_strain_and_shear(point_law,site,change,NativeValues(),
                                                        NativeValues(),curve_plane,test,receiver);
                    stream << ',' << 2.*(receiver.cohesive_strain*curve_plane);
                  }
                stream << '\n';
              }
          }
