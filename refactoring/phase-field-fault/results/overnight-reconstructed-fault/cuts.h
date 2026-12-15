// Included inside the probe's anonymous namespace. The FE fields are
// manufactured nodal values on the real owned ASPECT cells, in SI units.
struct Query
{
  double angle, shift, front, amplitude, position, perturbation;
  unsigned int order;
};

struct CutPoint
{
  MaxwellState old;
  Stress plane, strain, test;
  double dz, phase, virtual_rate;
};

constexpr double half_duration=.125;

double smooth(double x)
{
  x=std::clamp(x,0.,1.);
  return x*x*(3.-2.*x);
}

struct Grid
{
  const int count;
  const double width;
  const FE_Q<2> quadratic {2}, linear {1};
  std::vector<bool> owned;

  explicit Grid(const SimulatorAccess<2> &sim)
    : count(std::lround(std::sqrt(sim.get_triangulation().n_global_active_cells()))),
      width(2./count), owned(count *count)
  {
    for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto p=cell->center();
          AssertThrow(std::abs(cell->measure()-width*width)<1.e-12, ExcInternalError());
          owned[int(p[0]/width)+count*int(p[1]/width)]=true;
        }
  }

  std::vector<CutPoint> column(const Query &q) const
  {
    const double angle=q.angle*numbers::PI/180.;
    const Tensor<1,2> t {{std::cos(angle),std::sin(angle)}}, n {{-t[1],t[0]}};
    const Point<2> center(1.-width*q.shift,1.+.7*width*q.shift);
    const auto first=center-.5*t;
    MaterialFaultTrace<2> curve;
    curve.initialize({0.,0.}, {2.,2.}, {first,first+t},0.,.4,true);
    const auto foot=first+q.position*t;
    std::vector<CutPoint> result;
    if (q.position<0. || q.position>1.)
      return result;
    std::vector<double> ends= {-.4,.4};
    for (unsigned int j=0; j<2; ++j)
      if (std::abs(n[j])>1.e-14)
        for (int i=1; i<count; ++i)
          {
            const double z=(i*width-foot[j])/n[j];
            if (z>-.4 && z<.4)
              ends.push_back(z);
          }
    std::sort(ends.begin(),ends.end());
    const QGauss<1> quadrature(q.order);
    const Tensor<1,3> tangent {{t[0],t[1],0.}},normal {{n[0],n[1],0.}};
    const auto plane=symmetrize(outer_product(tangent,normal));
    for (unsigned int segment=1; segment<ends.size(); ++segment)
      {
        const double length=ends[segment]-ends[segment-1];
        if (length==0.)
          continue;
        const Point<2> mid=foot+(.5*(ends[segment]+ends[segment-1]))*n;
        const int i=mid[0]/width, j=mid[1]/width;
        if (!owned.at(i+count*j))
          continue;
        const Point<2> origin(i*width,j*width);
        std::array<double,9> displacement, variation;
        for (unsigned int a=0; a<9; ++a)
          {
            const auto relative=origin-first+width*quadratic.get_unit_support_points()[a];
            const double s=relative*t,z=std::max(0.,relative*n);
            const double shape=smooth((s-q.front)/.18);
            const double sign=q.amplitude==2. ? 1.-2.*smooth((s-.61)/.18) : q.amplitude;
            variation[a]=2.e6*(.25+s)*z/G;
            displacement[a]=58.e6*sign*shape*z/G+q.perturbation*variation[a];
          }
        for (unsigned int k=0; k<q.order; ++k)
          {
            const double z=ends[segment-1]+length*quadrature.point(k)[0];
            const Point<2> p=foot+z*n;
            const auto projected=curve.project(p);
            AssertThrow(projected.active && std::abs(projected.xi-q.position)<1.e-12,ExcInternalError());
            const Point<2> local((p-origin)/width);
            double phase=0.,prestress=0.;
            // Disjoint support ensures the parent is exactly compatible
            // with a=0 and f=0 even on the coarsest oblique mesh.
            for (unsigned int a=0; a<4; ++a)
              {
                const double y=(origin-first+width*linear.get_unit_support_points()[a])*n;
                const double value=linear.shape_value(a,local);
                phase+=.25*value*std::clamp((y-.05)/.1,0.,1.);
                prestress+=95.e6*value*std::clamp((-.14-y)/.02,0.,1.);
              }
            Tensor<1,3> grad,test;
            for (unsigned int a=0; a<9; ++a)
              {
                const auto derivative=quadratic.shape_grad(a,local)/width;
                for (unsigned int d=0; d<2; ++d)
                  {
                    grad[d]+=displacement[a]*derivative[d];
                    test[d]+=variation[a]*derivative[d];
                  }
              }
            const auto increment=[&](const Tensor<1,3> &g)
            {
              return deviator(symmetrize(outer_product(tangent,g)));
            };
            AssertThrow(phase*prestress==0.,ExcInternalError());
            result.push_back({{2.*prestress*plane,{}},plane,increment(grad),increment(test),
              length*quadrature.weight(k),phase,1.e-6*(.37+z*z+std::sin(3.*z+q.position))
            });
          }
      }
    return result;
  }
};

// Interpolate accepted ages on the connected segment. The two end
// pieces use affine continuation of this fixture's affine initial age.
double parent_age(const CurveRateState &parent,const double s)
{
  const auto &labels=parent.curve_stations();
  const auto &ages=parent.ages_in_seconds();
  unsigned int i=1;
  while (i+1<labels.size() && labels[i].xi<s)
    ++i;
  const double alpha=(s-labels[i-1].xi)/(labels[i].xi-labels[i-1].xi);
  return ages[i-1]+alpha*(ages[i]-ages[i-1]);
}

void cuts(const SimulatorAccess<2> &sim,const MPI_Comm comm)
{
  const Grid grid(sim);
  CurveRateState parent(stage_law,1., {1.,1.25});
  parent.initialize(2);
  std::ifstream input("queries");
  std::ofstream out;
  if (Utilities::MPI::this_mpi_process(comm)==0)
    {
      out.open("cuts.txt");
      out<<std::setprecision(17);
      for (const auto &label:parent.curve_stations())
        std::ofstream("labels.txt",std::ios::app)<<std::setprecision(17)<<label.xi<<' '<<label.weight<<'\n';
    }
  // A separate sequence of prescribed loads advances only the real
  // station clocks. All other queries are stateless operator probes.
  const bool advance=std::ifstream("sequence").good();
  const auto &labels=parent.curve_stations();
  // Optionally query every interior interval before evaluating its two
  // neighbors on this step. Only the material labels advance history.
  const bool between=std::ifstream("between").good();
  unsigned int interval=0;
  std::vector<double> rates;
  std::ofstream ages;
  if (advance && out.is_open())
    ages.open("ages.txt");
  Query q;
  while (input>>q.angle>>q.shift>>q.front>>q.amplitude>>q.position>>q.perturbation>>q.order)
    {
      const bool sample=between && interval+1<labels.size();
      if (sample)
        {
          AssertThrow(advance && labels[interval].xi<q.position && q.position<labels[interval+1].xi,
                      ExcInternalError());
          ++interval;
        }
      else if (advance)
        {
          const double s=labels.at(rates.size()).xi;
          AssertThrow(std::abs(s-q.position)<1.e-14,ExcInternalError());
          q.position=s;
        }
      const auto column=grid.column(q);
      std::array<long double,5> local {};
      for (const auto &p:column)
        {
          const auto stage=material.response(p.old,p.strain,p.phase,half_duration,p.plane,0.);
          local[0]+=p.dz;
          local[1]+=p.dz*stage.rate;
          local[2]+=p.dz*stage.fraction/(G*half_duration);
          local[3]+=p.dz*material.derivative(stage,p.test,0.,half_duration,p.plane,0.).rate;
          local[4]+=p.dz*p.virtual_rate;
        }
      std::vector<double> moments(local.begin(),local.end());
      Utilities::MPI::sum(moments,comm,moments);
      const bool active=q.position>=0. && q.position<=1.;
      AssertThrow(std::abs(moments[0]-(active ? .8 : 0.))<1.e-13,ExcInternalError());
      const double age=active ? parent_age(parent,q.position) : 0.;
      const auto solution=active ? balance(stage_law,age,half_duration,moments[1],moments[2]) : Balance {};
      const double v=solution.rate, f=solution.force, df=solution.derivative*moments[3];
      if (advance && !sample)
        {
          const auto repeated=parent.at_signed_rate(rates.size(),v,half_duration,pressure);
          AssertThrow(repeated.traction==f,ExcInternalError());
          rates.push_back(v);
        }
      std::vector<double> weak(8);
      for (const auto &p:column)
        {
          // Return the same physical force on the same area, also to
          // virgin material. No projection of the resisted rate.
          const auto stage=material.response(p.old,p.strain,p.phase,half_duration,p.plane,f);
          const auto tangent=material.derivative(stage,p.test,0.,half_duration,p.plane,df);
          weak[0]+=p.dz*stage.rate;
          weak[1]+=p.dz*f*stage.rate;
          weak[2]+=p.dz*f*p.virtual_rate;
          weak[3]+=p.dz*(stage.stress*p.test);
          weak[4]+=p.dz*2.*G*((p.test-tangent.slip_strain*p.plane)*p.test);
          weak[5]+=p.dz*std::abs(stage.rate);
          weak[6]+=p.dz*tangent.rate;
          weak[7]+=p.dz*stage.driving;
        }
      Utilities::MPI::sum(weak,comm,weak);
      Stress plane;
      plane[0][1]=.5;
      const auto virgin=material.response({2.*95.e6*plane,{}}, {},0.,half_duration,plane,f);
      if (out.is_open())
        {
          for (const auto value:moments)
            out<<value<<' ';
          out<<v<<' '<<f<<' '<<df<<' '<<solution.residual<<' '
             <<(active ? stage_law.advance_age(std::abs(v),age,2.*half_duration) : 0.)<<' '
             <<virgin.driving/threshold<<' '
             <<material.derivative(virgin, {},0.,half_duration,plane,df).driving/threshold;
          for (const auto value:weak)
            out<<' '<<value;
          out<<'\n';
        }
      if (advance && rates.size()==labels.size())
        {
          for (unsigned int i=0; i<rates.size(); ++i)
            {
              parent.accept_rate(i,rates[i],2.*half_duration);
              if (ages.is_open())
                ages<<std::setprecision(17)<<parent.ages_in_seconds()[i]<<'\n';
            }
          rates.clear();
          interval=0;
        }
    }
  AssertThrow(rates.empty() && interval==0,ExcInternalError());
}
