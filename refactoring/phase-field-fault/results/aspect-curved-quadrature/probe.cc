/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include "bulk.h"
#include <aspect/material_model/phase_field_fault/stationary_growth.h>
#include <aspect/simulator_signals.h>
#include <aspect/fe_dgq_bernstein.h>
#include <sys/resource.h>

namespace aspect::Probe
{
  namespace
  {
    std::ofstream output(const std::string &name)
    {
      std::ofstream file(name);
      file.exceptions(std::ios::badbit | std::ios::failbit);
      file.precision(17);
      return file;
    }

    // Each rank contributes only its owned trace. Do not average two DG
    // values when a diagnostic section lies exactly on a vertical face.
    Values traces(const Bulk &b)
    {
      const auto pieces=clip(b.lines,Point<2>(b.lines[0][b.nx/4+1],0.),Tensor<1,2>({0.,1.}));
      const auto &span=pieces.at(1);
      AssertThrow(span.other==b.impulse && span.cell==b.impulse+1,ExcInternalError());
      Values values(4);
      for (const auto &c : b.owned)
        if (c.number==span.cell || c.number==span.other)
          {
            const unsigned int side=c.number==span.cell ? 1 : 0;
            FEValues<2> fe(b.sim.get_mapping(),b.sim.get_fe(),Quadrature<2>(Point<2>(1-side,.5)),update_values);
            fe.reinit(c.cell);
            for (unsigned int i=22; i<31; ++i)
              values[side]+=b.indicator[c.ids[i]]*fe.shape_value(b.local[i],0);
            values[2+side]=1;
          }
      sum(values,b.comm);
      AssertThrow(values==Values({1.,0.,1.,1.}),ExcMessage("Merged or lost DG trace."));
      return values;
    }

    struct Address
    {
      unsigned int station, sample, slot;
    };

    // One vector of points per physical cell, visited only by that cell's
    // owner. Slots used in collectives follow sorted physical keys.
    struct Layout
    {
      Rule sections;
      std::vector<std::vector<Address>> cells;
      unsigned int count=0;
      std::size_t bytes=0;

      Layout(const Bulk &b,
             const Graph &guide,
             bool direct,
             bool split,
             unsigned int strike,
             unsigned int normal,
             bool reverse)
        : cells(b.nx *b.ny)
      {
        if (direct)
          sections=horizontal_rule(b.lines);
        else
          {
            auto edges=panels(b.lines,guide,split,strike,normal);
            if (reverse)
              std::reverse(edges.begin(),edges.end());
            for (const auto &p : edges)
              append(sections,b.lines,guide,p);
            std::sort(sections.begin(),sections.end(),[](const Section &a, const Section &z)
            {
              return std::tie(a.panel.left,a.node)<std::tie(z.panel.left,z.node);
            });
          }
        for (unsigned int k=0; k<sections.size(); ++k)
          {
            const auto &s=sections[k];
            AssertThrow(k==0 || s.foot[0]>sections[k-1].foot[0],ExcMessage("Repeated station."));
            bytes+=sizeof(Section)+s.spans.capacity()*sizeof(Span)+s.samples.capacity()*sizeof(Sample);
            for (unsigned int i=0; i<s.samples.size(); ++i)
              {
                const auto &q=s.samples[i];
                AssertThrow(q.span*s.panel.normal_order+q.node==i,ExcInternalError());
                cells.at(s.spans.at(q.span).cell).push_back({k,i,count++});
              }
          }
        for (auto &points : cells)
          {
            bytes+=sizeof(points)+points.capacity()*sizeof(Address);
            if (reverse)
              std::reverse(points.begin(),points.end());
          }
      }
    };

    struct Shape
    {
      std::array<double,18> projection;
      std::array<double,9> basis;
      double area, stress, impulse;
    };

    // Check independent Cartesian gradients, including all four Q2
    // derivatives. In particular a diagonal strain resolved in this frame
    // is nonzero even though its global xy component vanishes.
    void evaluate(const Bulk &b,
                  const Cell &c,
                  const Layout &rule,
                  std::vector<Shape> &shapes,
                  Values &errors,
                  Values &straight,
                  const bool direct)
    {
      const auto &addresses=rule.cells[c.number];
      std::vector<Point<2>> units;
      Values weights;
      const double measure=c.cell->measure();
      for (const auto &a : addresses)
        {
          const auto &s=rule.sections[a.station];
          const auto &q=s.samples[a.sample];
          units.push_back(q.unit);
          weights.push_back(s.area(q)/measure);
        }
      const auto velocity=b.sim.introspection().extractors.velocities;
      FEValues<2> fe(b.sim.get_mapping(),b.sim.get_fe(),Quadrature<2>(units,weights),
                     update_gradients|update_values|update_quadrature_points|update_JxW_values);
      fe.reinit(c.cell);
      shapes.resize(addresses.size());
      std::array<Point<2>,4> pressure_nodes;
      const auto &pressure_element=b.sim.get_fe().base_element(b.sim.introspection().base_elements.pressure);
      for (unsigned int i=0; i<4; ++i)
        pressure_nodes[i]=b.sim.get_mapping().transform_unit_to_real_cell(c.cell,pressure_element.unit_support_point(i));
      const auto check=[&](unsigned int i, double value)
      {
        AssertThrow(std::isfinite(value),ExcMessage("Invalid FE data."));
        errors[i]=std::max(errors[i],std::abs(value));
      };
      for (const auto j : fe.quadrature_point_indices())
        {
          const auto &a=addresses[j];
          const auto &s=rule.sections[a.station];
          const auto &q=s.samples[a.sample];
          auto &shape=shapes[j];
          const auto &point=fe.quadrature_point(j);
          const double x=point[0], y=point[1];
          shape.area=fe.JxW(j);
          check(0,point.distance(q.point)/.5);
          check(1,shape.area/s.area(q)-1);
          double constant=0, pressure=0;
          Point<2> coordinates;
          for (unsigned int i=18; i<22; ++i)
            {
              const double v=fe.shape_value(b.local[i],j);
              constant+=v;
              pressure+=v*b.virtual_field[c.ids[i]];
              for (unsigned int d=0; d<2; ++d)
                coordinates[d]+=v*pressure_nodes[i-18][d];
            }
          check(2,constant-1);
          check(2,coordinates.distance(point)/.5);
          check(2,pressure-(1+x-2*y));
          const auto reference=GrowingFault::section_basis(q.unit);
          shape.impulse=0;
          for (unsigned int i=0; i<9; ++i)
            {
              shape.basis[i]=fe.shape_value(b.local[22+i],j);
              check(3,shape.basis[i]-reference[i]);
              shape.impulse+=shape.basis[i]*b.indicator[c.ids[22+i]];
            }
          check(3,shape.impulse-(c.number==b.impulse));

          Tensor<2,2> gradient;
          double shift=0, spin=0, shear_z=0, extension_z=0, virtual_z=0;
          for (unsigned int i=0; i<18; ++i)
            {
              const auto id=c.ids[i];
              const double test=2*(s.tangent*(fe[velocity].symmetric_gradient(b.local[i],j)*s.normal));
              shape.projection[i]=test;
              gradient[i/9]+=b.virtual_field[id]*fe.shape_grad(b.local[i],j);
              shift+=test*b.translation[id];
              spin+=test*b.rotation[id];
              shear_z+=test*b.shear_lift[id];
              extension_z+=test*b.extension[id];
              virtual_z+=test*b.virtual_field[id];
            }
          const double p=s.tangent[1]/s.tangent[0], cos2=(1-p*p)/(1+p*p), sin2=2*p/(1+p*p);
          shape.stress=G*shear_z;
          check(4,shift);
          check(5,spin);
          check(6,shape.stress/shear-cos2);
          check(7,extension_z+.5*sin2);
          const double xx=2*x+y, xy=x+.6, yx=.7*x*y+.25-.2*y, yy=-1.4*y+.35*x*x-.2*x;
          check(8,gradient[0][0]-xx);
          check(8,gradient[0][1]-xy);
          check(8,gradient[1][0]-yx);
          check(8,gradient[1][1]-yy);
          check(9,virtual_z-(cos2*(xy+yx)+sin2*(yy-xx)));
          if (!straight.empty())
            {
              const double data[]= {double(c.number),x,y,q.unit[0],q.unit[1],q.z,q.wz,s.ws,shape.area,
                                    gradient[0][0],gradient[0][1],gradient[1][0],gradient[1][1],virtual_z
                                   };
              for (unsigned int i=0; i<14; ++i)
                {
                  double &value=straight.at(14*a.slot+i);
                  if (direct)
                    value=data[i];
                  else
                    {
                      if (i==0)
                        AssertThrow(data[i]==value,ExcInternalError());
                      const double scale=i>=6 && i<=8 ? value : (i==1 || i==2 || i==5 ? .5 : 1.);
                      check(10,(data[i]-value)/scale);
                    }
                }
            }
        }
    }

    constexpr unsigned int cell_width=16, station_width=8;

    struct Result
    {
      Values moments, loads, inventory, work, errors;
      std::vector<unsigned int> occupancy, active;
      std::vector<std::array<double,12>> detail;
      unsigned int local_points=0;

      Result(const Bulk &b, const Layout &rule)
        : moments(cell_width *b.nx *b.ny), loads(b.translation.size()),
          inventory(station_width *rule.sections.size()), work(3), errors(11),
          occupancy(rule.count), active(rule.sections.size())
      {}

      void scatter(const Bulk &b,
                   const Cell &c,
                   const Layout &rule,
                   const std::vector<Shape> &shapes)
      {
        const auto &addresses=rule.cells[c.number];
        auto *m=moments.data()+cell_width*c.number;
        for (unsigned int j=0; j<shapes.size(); ++j)
          {
            const auto &a=addresses[j];
            const auto &s=rule.sections[a.station];
            const auto &q=s.samples[a.sample];
            const auto &shape=shapes[j];
            ++occupancy[a.slot];
            active[a.station]=1;
            ++local_points;
            const double w=shape.area, x=q.point[0], y=q.point[1];
            m[0]+=w;
            m[1]+=w*x;
            m[2]+=w*y;
            m[3]+=w*x*y;
            for (unsigned int i=0; i<9; ++i)
              {
                const double test=w*shape.basis[i];
                m[4+i]+=test;
                // Signed mechanical part of the phase row at d=f=0 (J/m).
                loads[c.ids[22+i]]-=density*test*std::pow(shape.stress/cohesion,2);
              }
            const double A=.001*(.45+1.2*x-3.4*y+2*x*y+1.3*shape.impulse);
            for (unsigned int i=0; i<18; ++i)
              loads[c.ids[i]]-=G*w*A*shape.projection[i];

            auto *ray=inventory.data()+station_width*a.station;
            const double f=1.e6*(.25+std::sin(8*s.foot[0]));
            const double smooth=.001*(.13+2*x+4*y+3*x*y);
            const double variation=.001*std::sin(1.+17*a.sample+7*s.node);
            ray[0]+=q.wz;
            ray[1]+=q.wz*q.z;
            ray[2]+=q.wz*x;
            ray[3]+=q.wz*y;
            ray[4]+=q.inventory_weight();
            ray[5]+=q.inventory_weight()*A;
            ray[6]+=q.inventory_weight()*variation;
            ray[7]+=q.inventory_weight()*smooth;

            // Independent applications of the force on the area side.
            const double traction=q.resistance_factor()*f;
            work[0]+=w*traction*variation;
            work[1]+=w*traction*smooth;
            work[2]+=w*f*smooth; // Deliberately omit R.
            m[13]+=w*traction*smooth;
            m[14]+=w*shape.impulse;
            m[15]+=w*A;
            if (b.nx==36 && c.number==45)
              detail.push_back({{
                  x,y,q.unit[0],q.unit[1],s.foot[0],s.ws,q.wz,q.J,w,
                  shape.basis[6],shape.stress/shear,q.z
                }
              });
          }
      }

      void reduce(const MPI_Comm comm)
      {
        sum(moments,comm);
        sum(loads,comm);
        sum(inventory,comm);
        sum(work,comm);
        AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,errors.data(),errors.size(),MPI_DOUBLE,MPI_MAX,comm));
        AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,occupancy.data(),occupancy.size(),MPI_UNSIGNED,MPI_SUM,comm));
        AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,active.data(),active.size(),MPI_UNSIGNED,MPI_SUM,comm));
        AssertThrow(std::all_of(occupancy.begin(),occupancy.end(),[](unsigned int n)
        {
          return n==1;
        }),
        ExcMessage("Section point lost or counted twice."));
      }
    };

    void dump(const Bulk &b,
              const Layout &rule,
              const Result &r,
              const std::string &name,
              const Values &timing,
              const unsigned int prefix,
              std::ostream &table)
    {
      const auto minimum=Utilities::MPI::min(r.local_points,b.comm);
      const auto maximum=Utilities::MPI::max(r.local_points,b.comm);
      if (!r.detail.empty())
        {
          auto file=output(name+".detail");
          for (const auto &row : r.detail)
            {
              for (const auto value : row)
                file << value << ' ';
              file << '\n';
            }
        }
      if (Utilities::MPI::this_mpi_process(b.comm)!=0)
        return;
      auto stations=output(name+".stations"), spans=output(name+".spans");
      long double work=0, smooth=0;
      for (unsigned int i=0; i<rule.sections.size(); ++i)
        {
          const auto &s=rule.sections[i];
          const auto &p=s.panel;
          stations << p.left << ' ' << p.right << ' ' << p.strike_order << ' ' << p.normal_order << ' '
                   << s.node << ' ' << s.foot << ' ' << s.tangent << ' ' << s.normal << ' ' << s.ws << ' '
                   << s.curvature << ' ' << s.spans.front().lo << ' ' << s.spans.back().hi << ' ' << s.spans.size();
          for (unsigned int j=0; j<station_width; ++j)
            stations << ' ' << r.inventory[i*station_width+j];
          stations << '\n';
          for (const auto &span : s.spans)
            spans << span.cell << ' ' << span.lo << ' ' << span.hi << '\n';
          const double f=1.e6*(.25+std::sin(8*s.foot[0]));
          work+=s.ws*f*r.inventory[i*station_width+6];
          smooth+=s.ws*f*r.inventory[i*station_width+7];
        }

      auto cells=output(name+".cells"), rows=output(name+".rows");
      for (unsigned int i=0; i<r.moments.size(); ++i)
        cells << r.moments[i] << (i%cell_width==cell_width-1 ? '\n' : ' ');
      long double mechanical=0;
      for (const auto id : b.global)
        {
          rows << r.loads[id] << '\n';
          mechanical+=r.loads[id]*b.virtual_field[id];
        }
      const auto shared=std::count_if(r.active.begin(),r.active.end(),[](unsigned int n)
      {
        return n>1;
      });
      table << name << ' ' << rule.sections.size() << ' ' << rule.count << ' ' << minimum << ' ' << maximum
            << ' ' << shared << ' ' << prefix << ' ' << rule.bytes << ' ' << mechanical << ' ' << work
            << ' ' << r.work[0] << ' ' << smooth << ' ' << r.work[1] << ' ' << r.work[2];
      for (const auto error : r.errors)
        table << ' ' << error;
      for (const auto value : timing)
        table << ' ' << value;
      table << std::endl;
    }

    void run(const Access &sim)
    {
      check_geometry();
      Bulk b(sim);
      const bool root=Utilities::MPI::this_mpi_process(b.comm)==0;
      const bool reverse=std::ifstream("reverse").good();
      if (reverse)
        std::reverse(b.owned.begin(),b.owned.end());
      const auto fixed=b.action(), face=traces(b);
      std::ofstream table;
      if (root)
        {
          auto mesh=output("mesh"), dofs=output("dofs");
          for (unsigned int i=0; i<b.physical_cells.size(); ++i)
            mesh << b.physical_cells[i] << (i%9==8 ? '\n' : ' ');
          for (unsigned int i=0; i<b.global.size(); ++i)
            {
              const auto id=b.global[i];
              dofs << id << ' ' << b.position(i) << ' ' << b.virtual_field[id] << ' '
                   << b.indicator[id] << ' ' << fixed[id] << '\n';
            }
          table=output("summary");
          table << "name stations samples min_owned max_owned shared prefix bytes mechanical line area smooth_line"
                << " smooth_area missing_R position measure pressure basis shift spin shear extension gradient"
                << " projection direct build fe scatter reduce rss_kib\n";
          auto checks=output("controls");
          checks << graph(.08).minimum_jacobian << ' ' << face[0] << ' ' << face[1] << ' ' << b.surface.mass << '\n';
        }

      Values straight;
      const auto test=[&](const std::string &name, double alpha, bool split, unsigned int strike, unsigned int normal)
      {
        const bool direct=name=="direct";
        const auto guide=graph(alpha);
        AssertThrow(guide.minimum_jacobian>.595,ExcInternalError());
        AssertThrowMPI(MPI_Barrier(b.comm));
        const double start=MPI_Wtime();
        const Layout layout(b,guide,direct,split,strike,normal,reverse);
        Values timing {MPI_Wtime()-start,0.,0.,0.,0.};
        if (direct)
          straight.resize(14*layout.count);
        else if (alpha!=0.)
          straight.clear();

        Result result(b,layout);
        std::vector<Shape> shapes;
        for (const auto &c : b.owned)
          {
            const double before=MPI_Wtime();
            evaluate(b,c,layout,shapes,result.errors,straight,direct);
            const double after=MPI_Wtime();
            result.scatter(b,c,layout,shapes);
            timing[1]+=after-before;
            timing[2]+=MPI_Wtime()-after;
          }
        const double reduce_start=MPI_Wtime();
        result.reduce(b.comm);
        timing[3]=MPI_Wtime()-reduce_start;
        struct rusage usage;
        getrusage(RUSAGE_SELF,&usage);
        timing[4]=usage.ru_maxrss;
        AssertThrowMPI(MPI_Allreduce(MPI_IN_PLACE,timing.data(),timing.size(),MPI_DOUBLE,MPI_MAX,b.comm));
        const unsigned int prefix=name=="p84" ? check_prefix(b.lines,layout.sections) : 0;
        dump(b,layout,result,name,timing,prefix,table);
      };

      test("direct",0,false,8,4);
      test("flat",0,true,8,4);
      constexpr double slopes[]= {.08,-.08};
      constexpr unsigned int orders[]= {4,5,6,7,8};
      for (const double alpha : slopes)
        {
          const std::string sign=alpha>0 ? "p" : "n";
          test(sign+"base",alpha,false,8,4);
          for (const unsigned int order : orders)
            test(sign+std::to_string(order)+"4",alpha,true,order,4);
          test(sign+"63",alpha,true,6,3);
          test(sign+"83",alpha,true,8,3);
          test(sign+"86",alpha,true,8,6);
          // Rebind the same ASPECT cells after changing the entire guide.
          const Bulk again(sim);
          AssertThrow(again.physical_cells==b.physical_cells && again.global==b.global &&
                      again.virtual_field==b.virtual_field && again.indicator==b.indicator &&
                      again.surface.mass==b.surface.mass && traces(again)==face,ExcInternalError());
          const auto action=again.action();
          for (const auto id : b.global)
            AssertThrow(std::abs(fixed[id]-action[id])<1.e-13,ExcMessage("Changed Cartesian action."));
        }
    }

    template <int dim>
    void connect(SimulatorSignals<dim> &signals)
    {
      if constexpr (dim==2)
        {
          // Default Bernstein selection also selects a time integrator.
          // Use the standard variable signal for this static test instead.
          signals.edit_finite_element_variables.connect([](std::vector<VariableDeclaration<2>> &fields)
          {
            auto &field=fields.back();
            AssertThrow(field.name=="compositions" && field.multiplicity==1 && field.fe->degree==2,
                        ExcMessage("Expected a single DG2 phase field."));
            field.fe=std::make_shared<FE_DGQBernstein<2>>(2);
          });
          signals.post_set_initial_state.connect(&run);
        }
    }
  }
}

ASPECT_REGISTER_SIGNALS_CONNECTOR(aspect::Probe::connect<2>,aspect::Probe::connect<3>)
