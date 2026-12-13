                  if (observer.output.is_open())
                    {
                      const auto &unit = rule.point(q);
                      const auto x = cell->vertex(0) + .25*unit;
                      const auto resolved = sample_tensor(dg,observer.projected.at(id),unit);
                      const auto change = sample_tensor(dg,strain_increment.at(id),unit);
                      const auto &point = incoming[q];
                      observer.output << x[0] << ' ' << x[1] << ' ' << phase[q] << ' ' << point.phase << ' '
                                      << 2.*(source.cells.at(id)[q].cohesive_strain*curve_plane) << ' '
                                      << 2.*(resolved*curve_plane) << ' ' << local[1]-local[0] << ' ' << donor[1]-donor[0] << ' '
                                      << 2.*(change*curve_plane) << ' ' << change[0][1] << ' '
                                      << minimum_conjugate << ' ' << maximum_conjugate << ' '
                                      << 2.*(point.cohesive_strain*curve_plane) << ' ' << point.cohesive_strain[0][1] << ' '
                                      << point_law.cohesive_energy(point.cohesive_strain,point.phase) << ' '
                                      << point.stress[0][1] << ' ' << point.signed_shear << ' ' << point.absolute_shear << '\n';
                    }
