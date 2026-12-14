                  const auto &parent = source.cells.at(id)[q];
                  const auto &arrival = incoming[q];
                  const auto projected = sample_tensor(dg,saved_projection.at(id),rule.point(q));
                  const auto supplied = recovered_stress.empty() ? parent.stress :
                                        sample_tensor(dg,recovered_stress.at(id),rule.point(q));
                  const auto write = [&](const double x)
                  {
                    record.write(reinterpret_cast<const char *>(&x),sizeof(x));
                  };
                  const auto tensor = [&](const auto &t)
                  {
                    write(t[0][0]);
                    write(t[1][1]);
                    write(t[0][1]);
                  };
                  write(id.get_coarse_cell_id());
                  write(q);
                  write(end_time);
                  write(duration);
                  write(phase[q]);
                  write(arriving_phase[q]);
                  tensor(parent.cohesive_strain);
                  tensor(projected);
                  for (unsigned int c=0; c<5; ++c)
                    write(local[c]);
                  for (unsigned int c=0; c<5; ++c)
                    write(donor[c]);
                  tensor(resolved_increment);
                  write(bounds.minimum);
                  write(bounds.maximum);
                  tensor(arrival.cohesive_strain);
                  tensor(parent.stress);
                  tensor(supplied);
                  tensor(arrival.stress);
                  write(parent.signed_shear);
                  write(parent.absolute_shear);
                  write(arrival.signed_shear);
                  write(arrival.absolute_shear);
