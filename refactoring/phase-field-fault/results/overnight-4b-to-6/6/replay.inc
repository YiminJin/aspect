                    // Test only. Replay externally solved stage coefficients
                    // through the production AT1 rows, bounds and energy.
                    std::ofstream audit(this->get_output_directory()+"audit-"+std::to_string(rank)+".txt");
                    audit << std::setprecision(17);
                    const double scale = model.fracture_energy/(model.geometry.normalization()*model.length_scale);
                    std::ifstream cases("states.txt");
                    std::string name;
                    while (cases >> name)
                      {
                        Vector<double> parent(n), midpoint(n), load(n), result(n), accepted(n);
                        for (unsigned int j=0; j<n; ++j)
                          {
                            cases >> parent[j] >> midpoint[j] >> load[j];
                            accepted[j] = 2.*midpoint[j]-parent[j];
                          }
                        AssertThrow(cases,ExcMessage("Incomplete phase test state."));
                        rows.add_residual_and_tangent(midpoint,result);
                        double maximum = 0., energy = 0., change = 0.;
                        for (const auto &[j, mass] : rows.mass)
                          {
                            const double value = PhaseField::projected_gradient(midpoint[j],result[j]-load[j],
                                                                                mass,parent[j],.5*(1.+parent[j]));
                            maximum = std::max(maximum,std::abs(value));
                          }
                        rows.add_energy_and_change(accepted,parent,scale,energy,change);
                        audit << "case " << name << ' ' << maximum << ' ' << energy << ' ' << change << '\n';
                      }

                    // a is engineering shear, so A:A = a^2/2. Hold a fixed.
                    const double shear_modulus = 1.e6, magnitude = 12.;
                    const double phases[] = {.005,.05,.2,.6,.95,.995};
                    const double shears[] = {-.005,0.,.005};
                    const double ratios[] = {1.e-3,1.e-4,1.e-5};
                    for (const double phase : phases)
                      for (const double shear : shears)
                        {
                          const PhaseField::CohesiveDegradation law(phase,magnitude);
                          const double force = shear_modulus*shear/law.fraction();
                          const double driving = law.driving_factor()*force*force/(2.*shear_modulus);
                          const auto energy = [&](const double value)
                          {
                            return PhaseField::CohesiveDegradation(value,magnitude).cohesive_energy(.5*shear_modulus*shear*shear);
                          };
                          for (const double ratio : ratios)
                            {
                              const double delta = ratio*std::min(phase,1.-phase);
                              const double numerical = (energy(phase-delta)-energy(phase+delta))/(2.*delta);
                              audit << "derivative " << phase << ' ' << shear << ' ' << ratio << ' ' << energy(phase)
                                    << ' ' << driving << ' ' << numerical << '\n';
                            }
                        }
