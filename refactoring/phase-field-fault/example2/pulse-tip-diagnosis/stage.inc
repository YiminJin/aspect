// Private observation after finish_assembly on the returned nonlinear stage.
if (publish)
  {
    const auto suffix = std::to_string(parent.step+1)+"-r"+
                        std::to_string(Utilities::MPI::this_mpi_process(comm))+".csv";
    std::ofstream strips(sim.get_output_directory()+"strip-mechanics-"+suffix);
    std::ofstream tip(sim.get_output_directory()+"tip-full-"+suffix);
    strips << std::setprecision(17) << "k,W_m,Wtau_Pa_m,free_m_s,mobility,normal_Pa,resistance_Pa,rate\n";
    tip << std::setprecision(17) << "cell,local,row,x_m,y_m,eligible,kernel,formed,lower,upper,phase,AT1,gradient_faces,drive,net\n";
    double w[6]={}, wt[6]={};
    for (const auto &[id,cell] : cells)
      {
        const bool touches = std::any_of(cell.points.begin(),cell.points.end(),[](const auto &p){return p.strip==36;});
        std::vector<double> drive(cell.indices.size()), mx(drive), my(drive), area(drive);
        bool disk=false;
        for (unsigned int q=0;q<cell.points.size();++q)
          {
            const auto &p=cell.points[q];
            const auto k=p.strip;
            if (!touches && (k<30 || k>35)) continue;
            const auto &trial=trials.at(id)[q];
            const auto r=maxwell.response(material.transported_parent(id)[q],trial.strain_increment,trial.phase,h,
                                          planes[k],evaluation.roots[k].resistance,traction_remainder[k]);
            if (k>=30 && k<=35)
              {
                const double dq=p.area/lengths[k]*r.fraction;
                w[k-30]+=dq;
                wt[k-30]+=dq*(r.stress*planes[k]);
              }
            if (touches)
              {
                disk |= k==36 && p.kernel>0.;
                for (unsigned int j=0;j<cell.indices.size();++j)
                  if (cell.indices[j]>=phase_begin)
                    {
                      const double a=p.area*p.shapes[j].phase;
                      drive[j]+=a*r.driving; area[j]+=a;
                      mx[j]+=a*p.position[0]; my[j]+=a*p.position[1];
                    }
              }
          }
        if (touches)
          {
            unsigned int local=0;
            for (unsigned int j=0;j<cell.indices.size();++j)
              if (cell.indices[j]>=phase_begin)
                {
                  const auto i=cell.indices[j],row=i-phase_begin;
                  double grad=0.;
                  for(auto e=fracture.stiffness.lower_bound({row,0});e!=fracture.stiffness.end() && e->first.first==row;++e)
                    grad+=e->second*stage_fields[phase_begin+e->first.second];
                  tip<<id<<','<<local++<<','<<row<<','<<mx[j]/area[j]<<','<<my[j]/area[j]<<','<<eligible[36]
                     <<','<<disk<<','<<formed[36]<<','<<lower[i]<<','<<upper[i]<<','<<stage_fields[i]<<','<<Kf*mass[i]
                     <<','<<Kf*grad<<','<<drive[j]<<','<<Kf*evaluation.residual[i]<<'\n';
                }
          }
      }
    for(unsigned int k=30;k<=35;++k)
      strips<<k<<','<<w[k-30]<<','<<wt[k-30]<<','<<transfer.free_rate[k]<<','<<transfer.mobility[k]<<','
            <<friction_pressures.values[k]<<','<<evaluation.roots[k].resistance<<','<<evaluation.roots[k].rate<<'\n';
  }
