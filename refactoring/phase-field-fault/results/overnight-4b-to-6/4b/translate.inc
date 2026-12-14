      // Private test on one uniform Cartesian box. All donor coefficients
      // are replicated here to make owner checks independent of partition.
      template <typename Value, std::size_t N>
      Field<Value> translate_box(const SimulatorAccess<2> &sim,
                                 const SpatialOperator<2> &op,
                                 Field<Value> parent,
                                 const Exterior<2> &exterior,
                                 const double start,
                                 const double duration)
      {
        const auto comm = sim.get_mpi_communicator();
        const auto &dg = *op.element;
        const double speed = Utilities::MPI::max(op.upper,comm);
        const double defect = std::max(speed-Utilities::MPI::min(op.lower,comm),
                                       Utilities::MPI::max(op.transverse,comm));
        sim.get_pcout() << "   Overlap input " << N << " time " << start << " duration " << duration
                        << " speed " << speed << " velocity spread " << defect << std::endl;
        AssertThrow(defect<1.e-12 && speed>=-1.e-12 && dg.n_dofs_per_cell()==9,
                    ExcMessage("Outside the constant horizontal transport experiment."));
        if (speed<1.e-12 || duration==0.)
          return parent;
        const unsigned int ny = std::lround(std::sqrt(sim.get_triangulation().n_global_active_cells()/2.));
        const unsigned int nx = 2*ny;
        const double dx = 1./ny;
        const double motion = speed*duration/dx;
        const unsigned int whole = std::floor(motion);
        const double fraction = motion-whole;
        const unsigned int stride = 9*N;
        std::vector<double> data(nx*ny*stride), owners(nx*ny), inlet(N);
        std::map<CellId,unsigned int> index;
        unsigned int bad = 0, samples = 0;
        double inlet_error = 0.;
        Vector<double> value(N);
        for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const unsigned int x = std::floor(cell->center()[0]/dx);
              const unsigned int y = std::floor(cell->center()[1]/dx);
              const unsigned int k = y*nx+x;
              const auto id = cell->id();
              index[id] = k;
              ++owners.at(k);
              for (unsigned int i=0; i<4; ++i)
                bad |= cell->vertex(i).distance(Point<2>((x+i%2)*dx,(y+i/2)*dx))>1.e-13;
              for (unsigned int i=0; i<9; ++i)
                for (unsigned int c=0; c<N; ++c)
                  data[k*stride+i*N+c] = component_entry(parent.at(id)[i],c);
              for (const auto &face : op.cells.at(id).inflow)
                {
                  if (std::abs(face.position[0])>1.e-13)
                    continue;
                  for (const double time :
                  {
                    start,start+.5*duration,start+duration
                  })
                  {
                    bad |= !exterior.evaluate(face.boundary,face.position,time,value);
                    ++samples;
                    for (unsigned int c=0; c<N; ++c)
                      {
                        if (samples==1)
                          inlet[c] = value[c];
                        inlet_error = std::max(inlet_error,std::abs(value[c]-inlet[c]));
                      }
                  }
                }
            }
        Utilities::MPI::sum(data,comm,data);
        Utilities::MPI::sum(owners,comm,owners);
        const unsigned int count = Utilities::MPI::sum(samples,comm);
        for (unsigned int c=0; c<N; ++c)
          {
            const double v = Utilities::MPI::sum(inlet[c]*samples,comm)/count;
            if (samples)
              inlet_error = std::max(inlet_error,std::abs(inlet[c]-v));
            inlet[c] = v;
          }
        AssertThrow(Utilities::MPI::max(bad,comm)==0 && count>0 &&
                    std::count(owners.begin(),owners.end(),1.)==nx*ny &&
                    Utilities::MPI::max(inlet_error,comm)<1.e-10, ExcMessage("Invalid box, ownership or exterior."));
        sim.get_pcout() << "   Overlap owners " << owners.size() << " inlet samples " << count << " exterior";
        for (const auto v : inlet)
          sim.get_pcout() << ' ' << v;
        sim.get_pcout() << std::endl;

        // The two pieces share a mapped receiver mass. Integrate both
        // pullbacks with the same physical area dx^2 dxi deta.
        FullMatrix<double> mass(9), left(9), right(9);
        const QGauss<2> quadrature(3);
        for (const unsigned int side :
        {
          0,1
        })
        {
          const double width = side==0 ? fraction : 1.-fraction;
          for (unsigned int q=0; q<quadrature.size(); ++q)
            {
              Point<2> receiver = quadrature.point(q);
              receiver[0] = width*receiver[0]+(side==0 ? 0. : fraction);
              Point<2> donor = receiver;
              donor[0] += (1.-side)-fraction;
              for (unsigned int i=0; i<9; ++i)
                for (unsigned int j=0; j<9; ++j)
                  {
                    const double test = dx*dx*width*quadrature.weight(q)*dg.shape_value(i,receiver);
                    mass(i,j) += test*dg.shape_value(j,receiver);
                    (side==0 ? left : right)(i,j) += test*dg.shape_value(j,donor);
                  }
            }
        }
        mass.gauss_jordan();
        FullMatrix<double> upstream(9), local(9);
        mass.mmult(upstream,left);
        mass.mmult(local,right);
        for (auto &[id,field] : parent)
          {
            const unsigned int k = index.at(id);
            for (unsigned int c=0; c<N; ++c)
              {
                const auto source = [&](const unsigned int offset,const unsigned int j)
                {
                  return k%nx<offset ? inlet[c] : data[(k-offset)*stride+j*N+c];
                };
                for (unsigned int i=0; i<9; ++i)
                  {
                    double result = 0.;
                    for (unsigned int j=0; j<9; ++j)
                      result += upstream(i,j)*source(whole+1,j)+local(i,j)*source(whole,j);
                    component_entry(field[i],c) = result;
                  }
              }
            if constexpr (N<=2)
              bad |= !limit_cell_about_mean<2>(field,op.cells.at(id).mean_weights);
          }
        AssertThrow(Utilities::MPI::max(bad,comm)==0,ExcMessage("Invalid transported mean."));
        return parent;
      }
