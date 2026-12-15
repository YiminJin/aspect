// Signed section balances at fixed age. This parameter set is the 10D
// fixed-age kernel. Never integrate an age with these weakening coefficients.
const RateAndStateFriction fixed_age
{
  .75,.0137,.0156,1.e-6,1.e-6,4203173.4
};

void scalar(const MPI_Comm comm)
{
  Stress plane;
  plane[0][1]=.5;
  const QGauss<1> line(8);
  const unsigned int rank=Utilities::MPI::this_mpi_process(comm);
  const unsigned int ranks=Utilities::MPI::n_mpi_processes(comm);
  std::ofstream out,points;
  if (rank==0)
    {
      out.open("scalar.txt");
      points.open("points.txt");
      out<<std::setprecision(17);
      points<<std::setprecision(17);
    }
  unsigned int id=0;
  for (const double phase:
  {
    .25,.01,1.e-6,1.e-12,1.e-18,1.e-24,1.e-30,0.
  })
  for (const double sign:
  {
    1.,-1.
  })
  for (const double offset:
  {
    0.,1.e-7,1.e3
  })
  for (const bool viscous:
  {
    false,true
  })
  {
    auto model=material;
    if (viscous)
      model.eta=G;
    const double B=model.relaxation(1.);
    const auto law=model.degradation(phase);
    const double incoming=sign*95.e6;
    const double a=law.excess_numerator/law.intact_factor*(incoming/G);
    const MaxwellState old
    {
      2.*incoming *plane,a *plane
    };
    std::vector<double> moments(3),resisted(2);
    for (unsigned int k=0; k<8; ++k)
      {
        const double z=2.*line.point(k)[0]-1.;
        const double w=.4*line.weight(k);
        const double delta=sign*(3.e7*(z*z-1./3.)+offset);
        const auto stage=model.response(old,delta/G*plane,phase,1.,plane,0.);
        const double mu=stage.fraction/(G*B);
        if (rank==0)
          points<<id<<' '<<k<<' '<<z<<' '<<w<<' '<<incoming<<' '<<a<<' '
                <<delta/G<<' '<<stage.rate<<' '<<mu<<' '<<stage.force<<'\n';
        if (k%ranks==rank)
          {
            moments[0]+=w*stage.rate;
            moments[1]+=w*mu;
            moments[2]+=w*std::abs(stage.rate);
          }
      }
    Utilities::MPI::sum(moments,comm,moments);
    const auto s=balance(fixed_age,1.,0.,moments[0],moments[1]);
    for (unsigned int k=rank; k<8; k+=ranks)
      {
        const double z=2.*line.point(k)[0]-1.;
        const double delta=sign*(3.e7*(z*z-1./3.)+offset);
        const auto state=model.response(old,delta/G*plane,phase,1.,plane,s.force);
        resisted[0]+=.4*line.weight(k)*state.rate;
        resisted[1]+=.4*line.weight(k)*std::abs(state.rate);
      }
    Utilities::MPI::sum(resisted,comm,resisted);
    const auto virgin=model.response({2.*95.e6*plane,{}}, {},0.,1.,plane,s.force);
    if (rank==0)
      out<<id<<' '<<phase<<' '<<sign<<' '<<offset<<' '<<B<<' '
         <<moments[0]<<' '<<moments[1]<<' '<<moments[2]<<' '
         <<s.rate<<' '<<s.force<<' '<<s.derivative<<' '<<s.residual<<' '
         <<resisted[0]<<' '<<resisted[1]<<' '<<virgin.driving/threshold<<'\n';
    ++id;
  }
  if (rank==0)
    {
      std::ofstream data("prescribed.txt");
      for (const double speed:
      {
        1.2076836943274204e-22,1.e-38,0.,-1.e-38,-1.2076836943274204e-22
      })
      data<<std::setprecision(17)<<speed<<' '<<fixed_age.signed_response(speed,1.,0.,pressure).traction<<'\n';
    }
}

using Matrix=FullMatrix<double>;
using Values=Vector<double>;

struct CurveSolution
{
  Values v=Values(4), f=Values(4), tangent=Values(4);
  unsigned int evaluations=0;
  bool success=false;
};

// Test simple elimination and a further change of scale. On the first immobile
// segment the original row 2 V0 + V1 = 0 is exact. The other unknowns
// remain rates. No station or force is pinned. db[0]=0 in the test.
template<class Integrate>
CurveSolution eliminate_immobile_row(const NodalCohesiveTransfer &op,
                                     const Integrate             &integrate,
                                     const Values                &load_variation,
                                     const bool                   rescale)
{
  CurveSolution solution;
  auto &v=solution.v;
  const double scale=2.e-6*std::exp(-.75/.0137);
  const double fast_unit=rescale ? 1.e-6 : 1.;
  Matrix inverse(op.mass);
  inverse.gauss_jordan();
  Values rhs(4),moments(4);
  Matrix jacobian(4),slope(4),derivative(4);
  auto evaluate=[&](const Values &coordinates)
  {
    ++solution.evaluations;
    v[1]=rescale ? scale*std::sinh(coordinates[0]) : coordinates[0];
    v[0]=-.5*v[1];
    v[2]=fast_unit*coordinates[1];
    v[3]=fast_unit*coordinates[2];
    integrate(v,moments,slope);
    inverse.vmult(solution.f,moments);
    op.mass.vmult(rhs,v);
    op.mobility.vmult_add(rhs,solution.f);
    rhs-=op.load;
    return rhs.linfty_norm();
  };
  Values x(3),trial(3),correction(3),reduced(3);
  x[1]=x[2]=std::copysign(1.e-6/fast_unit,op.load[3]);
  for (unsigned int iteration=0; iteration<40; ++iteration)
    {
      const double residual=evaluate(x);
      inverse.mmult(derivative,slope);
      op.mobility.mmult(jacobian,derivative);
      jacobian.add(1.,op.mass);
      const double dv=rescale ? scale*std::cosh(x[0]) : 1.;
      Matrix system(3);
      for (unsigned int i=0; i<3; ++i)
        {
          system(i,0)=dv*(jacobian(i+1,1)-.5*jacobian(i+1,0));
          for (unsigned int j=1; j<=2; ++j)
            system(i,j)=fast_unit*jacobian(i+1,j+1);
          reduced[i]=rhs[i+1];
        }
      system.gauss_jordan();
      if (residual<=2.e-15*op.load.linfty_norm())
        {
          for (unsigned int i=0; i<3; ++i)
            reduced[i]=load_variation[i+1];
          system.vmult(correction,reduced);
          Values direction(4);
          direction[1]=dv*correction[0];
          direction[0]=-.5*direction[1];
          direction[2]=fast_unit*correction[1];
          direction[3]=fast_unit*correction[2];
          derivative.vmult(solution.tangent,direction);
          solution.success=true;
          return solution;
        }
      system.vmult(correction,reduced);
      bool improved=false;
      for (double alpha=1.; alpha>=1./65536.; alpha*=.5)
        {
          trial=x;
          trial.add(-alpha,correction);
          if ((!rescale || std::abs(trial[0])<120.) && evaluate(trial)<residual)
            {
              x=trial;
              improved=true;
              break;
            }
        }
      if (!improved)
        break;
    }
  evaluate(x);
  return solution;
}

void matrix_cases(const MPI_Comm comm)
{
  const unsigned int rank=Utilities::MPI::this_mpi_process(comm);
  const unsigned int ranks=Utilities::MPI::n_mpi_processes(comm);
  MaterialFaultTrace<2> curve;
  curve.initialize({-.5,0.}, {4.,1.}, {{0.,.5},{1.,.5},{2.,.5},{3.,.5}},0.,.5,true);
  CurveRateState parent(fixed_age,1., {});
  parent.initialize(4);
  const QGauss<1> rule(8);
  auto integrate=[&](const Values &v,Values &moments,Matrix &tangent)
  {
    NodalCohesiveTransfer::integrate_resistance(curve,parent,v,0.,pressure,moments,tangent);
  };
  std::ofstream file;
  if (rank==0)
    {
      file.open("matrix.txt");
      file<<std::setprecision(17);
    }
  for (unsigned int id=0; id<7; ++id)
    {
      const bool mixed=id>=2;
      const double small[]= {0.,1.e-6,0.,1.e-28,1.e-23,-1.e-28,-1.e-23};
      const double sign=id>=5 ? -1. : 1.;
      const double slow=small[id];
      NodalCohesiveTransfer op(curve);
      Values target(4),force(4),Q(4);
      target[0]=mixed ? -.5*slow : slow;
      target[1]=slow;
      target[2]=mixed ? sign*5.e-7 : slow;
      target[3]=mixed ? sign*1.e-6 : slow;
      Matrix H(4),inverse(op.mass);
      inverse.gauss_jordan();
      integrate(target,Q,H);
      inverse.vmult(force,Q);
      // Manufacture b with the actual FE moments. The reference uses
      // the resulting rounded data, not the manufactured answer.
      for (unsigned int j=0; j<3; ++j)
        for (unsigned int k=0; k<8; ++k)
          if ((8*j+k)%ranks==rank)
            {
              const auto foot=curve.project(Point<2>(j+rule.point(k)[0],.5));
              const double d=id==0 || (mixed && j==0) ? 0. : (j==2 && mixed ? .125 : .25);
              const double mu=material.degradation(d).fraction()/G;
              const double rate=mu==0. ? 0. : foot.interpolate(target)+mu*foot.interpolate(force);
              op.add(foot,rule.weight(k),rate,mu);
            }
      op.sum(comm);
      Values db(4);
      db[1]=.17*op.load.linfty_norm();
      db[2]=-.43*op.load.linfty_norm();
      db[3]=op.load.linfty_norm();
      const auto original=op.load;
      auto record=[&](const CurveSolution &state,const unsigned int method,const double perturbation)
      {
        if (rank!=0)
          return;
        file<<id<<' '<<method<<' '<<perturbation<<' '<<state.success<<' '<<state.evaluations;
        for (const auto &array:
        {
          op.load,db,target,state.v,state.f,state.tangent
        })
        for (const auto value:array)
          file<<' '<<value;
        for (unsigned int i=0; i<4; ++i)
          for (unsigned int j=0; j<4; ++j)
            file<<' '<<op.mobility(i,j);
        file<<'\n';
      };
      for (const double delta:
      {
        0.,1.e-5,-1.e-5,5.e-6,-5.e-6
      })
      {
        op.load=original;
        op.load.add(delta,db);
        CurveSolution state;
        Matrix D;
        try
          {
            const auto count=[&](const Values &v,Values &q,Matrix &jac)
            {
              ++state.evaluations;
              integrate(v,q,jac);
            };
            state.success=op.solve_signed_curve(count,state.v,state.f,D);
            if (state.success)
              D.vmult(state.tangent,db);
          }
        catch (const std::exception &)
          {
            state.success=false;
          }
        record(state,0,delta);
        if (mixed)
          {
            record(eliminate_immobile_row(op,integrate,db,true),1,delta);
            record(eliminate_immobile_row(op,integrate,db,false),2,delta);
          }
      }
    }
}

void cancellation(const MPI_Comm comm)
{
  scalar(comm);
  matrix_cases(comm);
}
