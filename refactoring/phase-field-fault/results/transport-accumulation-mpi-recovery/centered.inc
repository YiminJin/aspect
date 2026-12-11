              Stress centered;
              for (unsigned int j=0;j<cell.indices.size();++j)
                {
                  const auto i=cell.indices[j];
                  double value=stage_fields[i];
                  if (i<nv)
                    {
                      const auto [component,basis]=identities.at(i);
                      value-=(component==0 ? h*6. : 0.);
                      if (id.get_coarse_cell_id()==0 || id.get_coarse_cell_id()==4)
                        {
                          const auto &g=point.shapes[j].strain;
                          const std::array<double,9> row={{double(id.get_coarse_cell_id()),double(q),double(component),
                                double(basis),double(j),g[0][0],g[1][1],g[2][2],g[0][1]}};
                          shape_trace.write(reinterpret_cast<const char *>(row.data()),sizeof(row));
                        }
                    }
                  centered+=value*point.shapes[j].strain;
                }
              const auto corrected=maxwell.response(old,centered,trial.phase,h,slip_plane,f,CohesiveMaxwell::ResponseMode::physical);
              const auto sc=MaxwellStageCoefficients::endpoint(old.stress,corrected.stress);
              const auto ac=MaxwellStageCoefficients::endpoint(old.cohesive_strain,corrected.cohesive_strain);
              const auto emit=[&](double v){recovery_trace.write(reinterpret_cast<const char *>(&v),sizeof(v));};
              emit(id.get_coarse_cell_id());
              emit(q);
              for (const Stress *v:std::array<const Stress *,7>{{&old.stress,&trial.strain_increment,&centered,
                                                               &endpoint_state.stress,&sc,&ac,&slip_plane}})
                {
                  emit((*v)[0][0]); emit((*v)[1][1]); emit((*v)[2][2]); emit((*v)[0][1]);
                }
              emit(old.signed_shear+2.*h*corrected.rate);
              emit(old.absolute_shear+2.*h*std::abs(corrected.rate));
              emit(response.slip_strain); emit(corrected.slip_strain);
