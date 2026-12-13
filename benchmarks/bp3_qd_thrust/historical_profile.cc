/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/reconstructed_fault/loading_reference.h>
#include <aspect/simulator/solver/fault_compression_observer.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/geometry_model/box.h>
#include <aspect/initial_composition/interface.h>
#include <aspect/material_model/phase_field_fault/slip_speed_prescription.h>
#include <aspect/mesh_refinement/interface.h>
#include <aspect/material_model/phase_field_fault/prescribed_contact_region.h>
#include <aspect/phase_field/degradation.h>
#include <aspect/simulator_signals.h>
#include <fstream>

namespace aspect
{
  namespace
  {
    constexpr double sine = 0.86602540378443864676;
    constexpr double peak = .6, ell = 20., plate_speed = 1.e-9;

    void declare_deep_creep(ParameterHandler &prm)
    {
      prm.declare_entry("Deep creep start arclength", "40000", Patterns::Double(0.),
                        "Distance in metres from the first ordered fault vertex to the shared station "
                        "where BP3 deep creep begins. Stations at and beyond this arclength slide "
                        "at the plate speed used by BP3 integrated loading.");
    }

    MaterialModel::SlipSpeedPrescription::Rule deep_creep(const ParameterHandler &prm)
    {
      const double start = prm.get_double("Deep creep start arclength");
      // The reference polyline accumulates lengths of thousands of segments.
      // Include a junction station rounded just below the specified arclength.
      const double roundoff = 64.*std::numeric_limits<double>::epsilon()*std::max(1.,start);
      return [start, roundoff](const double station) -> std::optional<double>
      {
        return station >= start-roundoff ? std::optional<double>(plate_speed) : std::nullopt;
      };
    }

    const bool registered_deep_creep = (MaterialModel::SlipSpeedPrescription::register_rule(
                                          "BP3 deep creep", declare_deep_creep, deep_creep), true);

    // The AT1 first integral is tabulated in theta, phi=peak*cos(theta)^2.
    // The common scale of h=1/g-1 cancels in both the ODE and normalized ramp.
    struct TransverseProfile
    {
      std::vector<double> radius, phase, primitive;
      QGauss<1> gauss {8};

      TransverseProfile()
      {
        constexpr unsigned int count=5000;
        const double step=numbers::PI_2/(count-1);
        const double h=PhaseField::excess_compliance(peak,1.);
        double previous=0.;
        for (unsigned int i=0; i<count; ++i)
          {
            const double theta=i*step;
            const double phi=peak*std::pow(std::cos(theta),2);
            const double dh=(1.+3.*peak)/std::pow(1.-peak,3);
            const double derivative=(i==0 ? 2.*ell*std::sqrt(peak*h/(peak*dh-h)) :
                                     i+1==count ? 2.*ell*std::sqrt(peak*h/(h-peak)) :
                                     2.*ell*peak*std::sin(theta)*std::cos(theta)*
                                     std::sqrt(h/(h*phi-peak*PhaseField::excess_compliance(phi,1.))));
            radius.push_back(i==0 ? 0. : radius.back()+.5*step*(previous+derivative));
            phase.push_back(phi);
            primitive.push_back(i==0 ? 0. : primitive.back()+panel(i,1.));
            previous=derivative;
          }
      }

      // Integral of h over a fraction of one piecewise-linear phase interval.
      double panel(unsigned int right,double fraction) const
      {
        double sum=0.;
        for (unsigned int q=0; q<gauss.size(); ++q)
          sum+=gauss.weight(q)*PhaseField::excess_compliance(phase[right-1]+fraction*gauss.point(q)[0]*
                                                             (phase[right]-phase[right-1]),1.);
        return sum*fraction*(radius[right]-radius[right-1]);
      }

      double value(double distance,bool integrated=false) const
      {
        const double r=std::abs(distance);
        if (r>=radius.back())
          return integrated ? std::copysign(.5,distance) : 0.;
        const unsigned int j=std::upper_bound(radius.begin(),radius.end(),r)-radius.begin();
        const double f=(r-radius[j-1])/(radius[j]-radius[j-1]);
        if (integrated)
          return std::copysign((primitive[j-1]+panel(j,f))/(2.*primitive.back()),distance);
        return phase[j-1]+f*(phase[j]-phase[j-1]);
      }
    };

    const TransverseProfile &profile()
    {
      static const TransverseProfile table;
      return table;
    }

    template <int dim>
    const GeometryModel::Box<dim> &box(const SimulatorAccess<dim> &sim)
    {
      return Plugins::get_plugin_as_type<const GeometryModel::Box<dim>>(sim.get_geometry_model());
    }

    template <int dim>
    double distance(const Point<dim> &p,const GeometryModel::Box<dim> &geometry)
    {
      return sine*p[0]+.5*(p[1]-geometry.get_origin()[1]-geometry.get_extents()[1]);
    }

    template <int dim>
    double finest(const SimulatorAccess<dim> &sim)
    {
      const auto &geometry=box(sim);
      return std::ldexp(geometry.get_extents()[0]/geometry.get_repetitions()[0],
                        -static_cast<int>(sim.get_parameters().initial_global_refinement));
    }

    // Snap the basal contact to the ordinary band lattice, then cover the same
    // 36 by 12 coarse squares on the full box and on the historical crop.
    template <int dim>
    BoundingBox<dim> bottom_patch(const SimulatorAccess<dim> &sim)
    {
      const auto &g=box(sim);
      const double h=2.*finest(sim);
      AssertThrow(h==3.90625,ExcMessage("BP3 bottom patch needs a 3.90625 m ordinary band."));
      const double basal_x=.5*g.get_extents()[1]/sine;
      Point<dim> lo=g.get_origin(), hi=lo;
      lo[0]+=h*(std::floor((basal_x-lo[0])/h)-20.);
      hi[0]=lo[0]+36.*h;
      hi[1]=lo[1]+12.*h;
      return BoundingBox<dim>({lo,hi});
    }

    bool use_patch(const ParameterHandler &prm)
    {
      return prm.get_bool({"Mesh refinement","BP3 historical footprint"},"Refine bottom contact");
    }

  }

  namespace InitialComposition
  {
    template <int dim>
    class HistoricalPhase : public Interface<dim>, public SimulatorAccess<dim>
    {
      public:
        void parse_parameters(ParameterHandler &prm) override
        {
          patched=use_patch(prm);
        }

        double initial_composition(const Point<dim> &point,const unsigned int field) const override
        {
          if (field!=this->introspection().compositional_index_for_name("phase_field"))
            return 0.;
          const auto &geometry=box(*this);
          const double h=finest(*this)*(patched ? 2. : 1.);
          const auto interpolate = [&](const Point<dim> &p, double spacing, const auto &value)
          {
            auto lower=p;
            for (unsigned int d=0; d<2; ++d)
              lower[d]=geometry.get_origin()[d]+spacing*std::floor((p[d]-geometry.get_origin()[d])/spacing);
            const auto xi=(p-lower)/spacing;
            double result=0.;
            for (unsigned int i=0; i<2; ++i)
              for (unsigned int j=0; j<2; ++j)
                {
                  auto node=lower;
                  node[0]+=spacing*i;
                  node[1]+=spacing*j;
                  result+=(i ? xi[0] : 1.-xi[0])*(j ? xi[1] : 1.-xi[1])*value(node);
                }
            return result;
          };
          const auto analytic=[&](const Point<dim> &node) {return profile().value(distance(node,geometry));};
          if (patched)
            {
              const auto bounds=bottom_patch(*this).get_boundary_points();
              const auto inside=[&](const Point<dim> &p)
              {
                // Continue this same lattice below the wall on exterior rays.
                return p[0]>bounds.first[0] && p[0]<bounds.second[0] && p[1]<bounds.second[1];
              };
              if (inside(point))
                return interpolate(point,h/2.,[&](const Point<dim> &node)
                {
                  // Hanging midpoint values on all three internal edges are
                  // the coarse Q1 trace, including at the rectangle corners.
                  return inside(node) ? analytic(node) : interpolate(node,h,analytic);
                });
            }
          return interpolate(point,h,analytic);
        }
      private:
        bool patched=false;
    };
    ASPECT_REGISTER_INITIAL_COMPOSITION_MODEL(HistoricalPhase,"BP3 historical AT1",
                                              "Stationary vertex-interpolated transverse AT1 phase with zero initial stress.")
  }

  namespace BoundaryVelocity
  {
    template <int dim>
    class HistoricalLoading : public StageTimeInterface<dim>, public SimulatorAccess<dim>
    {
      public:
        Tensor<1,dim> boundary_velocity_at_time(const types::boundary_id id, const Point<dim> &position, double) const override
        {
          return boundary_velocity(id,position);
        }

        Tensor<1,dim> boundary_velocity(const types::boundary_id,const Point<dim> &position) const override
        {
          const double speed=-plate_speed*profile().value(distance(position,box(*this)),true);
          Tensor<1,dim> velocity;
          velocity[0]=.5*speed;
          velocity[1]=-sine*speed;
          return velocity;
        }
    };
    ASPECT_REGISTER_BOUNDARY_VELOCITY_MODEL(HistoricalLoading,"BP3 integrated loading",
                                            "Plate velocity along dip from the normalized integral of diffuse slip.")

    template <int dim>
    class BalancedLoading : public HistoricalLoading<dim>, public FaultLoadingReference<dim>,
                            public FaultLoadingVelocityGradient<dim>, public FaultCompressionObserver<dim>
    {
      public:
        Tensor<1,dim> velocity(const Point<dim> &x) const override
        {
          return this->boundary_velocity(0,x);
        }

        Tensor<2,dim> velocity_gradient(const Point<dim> &x) const override
        {
          // velocity = updip * plate_speed * integral(density, signed distance).
          // The distance increases along the left normal of the downdip tangent.
          Tensor<1,dim> updip, normal;
          updip[0] = -.5;
          updip[1] = sine;
          normal[0] = sine;
          normal[1] = .5;
          return (plate_speed * density(x)) * outer_product(updip, normal);
        }

        double density(const Point<dim> &x) const override
        {
          return PhaseField::excess_compliance(profile().value(distance(x,box(*this))),1.) / normal_integral();
        }

        double reference_speed() const override { return plate_speed; }
        double normal_integral() const override { return 2.*profile().primitive.back(); }
        std::string checkpoint_identity() const override { return "BP3 straight 60 degree analytic AT1 lift v1"; }

        void begin_evaluation() const override
        {
          if (step != this->get_timestep_number())
            {
              step=this->get_timestep_number();
              cuts=0;
              previous_dt=this->get_timestep();
            }
          if (previous_dt!=this->get_timestep())
            {
              ++cuts;
              previous_dt=this->get_timestep();
            }
          minima={};
        }

        void native(const Point<dim> &x,const CellId &cell,unsigned int q,
                    double raw,double p,double d) const override
        {
          retain(0,x,cell,q,raw,p,d);
          if (std::abs(x[1]-junction[1])<=50.)
            retain(1,x,cell,q,raw,p,d);
          if (patch.point_inside(x))
            retain(2,x,cell,q,raw,p,d);
          const auto &[lo,hi]=patch.get_boundary_points();
          if (x[1]<=hi[1]+4. && x[0]>=lo[0]-4. && x[0]<=hi[0]+4. &&
              std::min({std::abs(x[1]-hi[1]),std::abs(x[0]-lo[0]),std::abs(x[0]-hi[0])})<=4.)
            retain(patch.point_inside(x) ? 3 : 4,x,cell,q,raw,p,d);
          if (x[1]>=surface_height-4.)
            retain(7,x,cell,q,raw,p,d);
          if (x[1]<=2.)
            retain(8,x,cell,q,raw,p,d);
        }

        std::vector<Point<dim>> probe_positions() const override
        {
          auto plane=junction;
          plane[0]-=.5*3.6343;
          plane[1]+=sine*3.6343;
          auto site=plane;
          site[0]-=sine*2.32274;
          site[1]-=.5*2.32274;
          return {site,plane};
        }

        void probe(unsigned int i,const Point<dim> &x,const CellId &cell,double raw,double p,double d) const override
        {
          retain(5+i,x,cell,numbers::invalid_unsigned_int,raw,p,d);
        }

        bool needs_record(bool accepted) const override
        {
          return accepted || rejected!=std::make_pair(step,previous_dt);
        }

        void finish(const std::string &outcome) const override
        {
          const bool accepted=outcome=="accepted";
          if (!accepted) rejected={step,previous_dt};
          const auto comm=this->get_mpi_communicator();
          const unsigned int rank=Utilities::MPI::this_mpi_process(comm);
          static const char *names[]={"band","junction","patch","edge_inside","edge_outside","site","plane","surface","bottom"};
          std::ostringstream record;
          record << std::setprecision(17);
          for (unsigned int i=0; i<minima.size(); ++i)
            {
              const auto &m=minima[i];
              const double value=Utilities::MPI::min(m.priority,comm);
              const unsigned int owner=Utilities::MPI::min(m.valid && m.priority==value ? rank : numbers::invalid_unsigned_int,comm);
              if (owner==numbers::invalid_unsigned_int)
                continue;
              std::ostringstream local;
              if (rank==owner)
                local << std::setprecision(17) << m.cell << ' ' << (i==5 || i==6 ? -1 : static_cast<int>(m.q))
                      << ' ' << m.x << ' ' << m.raw << ' ' << m.p << ' ' << m.d;
              record << outcome << ' ' << step << ' ' << this->get_time() << ' ' << previous_dt << ' '
                     << this->get_time()-previous_dt << ' ' << cuts << ' ' << names[i] << ' '
                     << Utilities::MPI::broadcast(comm,local.str(),owner) << '\n';
            }
          if (accepted)
            pending_record=record.str();
          else
            append_record(record.str());
        }

        void discard_pending() const override
        {
          pending_record.clear();
        }

        void publish_pending() const override
        {
          append_record(pending_record);
          last_record=std::move(pending_record);
        }

        void validate_trace(const MaterialFaultTrace<dim> &trace,const int sense) const override
        {
          const auto &g=box(*this);
          Point<dim> surface, base;
          surface[1]=g.get_origin()[1]+g.get_extents()[1];
          base[0]=.5*g.get_extents()[1]/sine;
          base[1]=g.get_origin()[1];
          const auto &labels=trace.labels();
          AssertThrow(dim==2 && sense==-1 && labels.front().position.distance(surface)<1.e-7 &&
                      labels.back().position.distance(base)<1.e-7,
                      ExcMessage("Balanced BP3 requires the ordered 60-degree surface-to-base trace and updip slip."));
          for (unsigned int i=0; i+1<labels.size(); ++i)
            AssertThrow(trace.segment(i).tangent[1]<0.,ExcMessage("Balanced BP3 material IDs must increase downdip."));
          for (const auto &label : labels)
            AssertThrow(std::abs(distance(label.position,g))<1.e-7 && label.half_width>=profile().radius.back(),
                        ExcMessage("Balanced BP3 requires a straight trace admitting the complete transverse profile."));
        }

        void initialize() override
        {
          const auto &g=box(*this);
          AssertThrow(FaultLoadingReference<dim>::get(this->get_boundary_velocity_manager())!=nullptr,
                      ExcMessage("The selected boundary model requires a core supporting the fault velocity lift."));
          surface_height=g.get_origin()[1]+g.get_extents()[1];
          junction[0]=20000.;
          junction[1]=surface_height-40000.*sine;
          patch=bottom_patch(*this);
          AssertThrow(Plugins::plugin_type_matches<const MaterialModel::PhaseFieldFault<dim>>(this->get_material_model()) &&
                      !Plugins::get_plugin_as_type<const MaterialModel::PhaseFieldFault<dim>>(this->get_material_model()).uses_coupled_phase_mechanics(),
                      ExcMessage("Balanced BP3 loading requires the mature phase field fault material."));
        }
        std::string accepted_compression() const override {return last_record;}

      private:
        void append_record(const std::string &record) const
        {
          const auto comm=this->get_mpi_communicator();
          bool output_ok=true;
          if (Utilities::MPI::this_mpi_process(comm)==0)
            {
              std::ofstream out(this->get_output_directory()+"bp3-compression.txt",std::ios::app);
              if (out.tellp()==0)
                out << "outcome step time_s dt_s parent_s cuts region cell q x_m y_m raw_Pa pressure_Pa minus_tau_nn_Pa\n";
              out << record;
              out.close();
              output_ok=out.good();
            }
          AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(output_ok),comm),ExcMessage("Could not write BP3 compression observations."));
        }

        struct Measurement
        {
          bool valid=false;
          double priority=std::numeric_limits<double>::infinity(),raw=0.,p=0.,d=0.;
          CellId cell;
          unsigned int q=0;
          Point<dim> x;
        };
        void retain(unsigned int region,const Point<dim> &x,const CellId &cell,unsigned int q,
                    double raw,double p,double d) const
        {
          const double priority=std::isfinite(raw) ? raw : -std::numeric_limits<double>::infinity();
          auto &m=minima[region];
          if (!m.valid || priority<m.priority) m={true,priority,raw,p,d,cell,q,x};
        }
        mutable std::array<Measurement,9> minima;
        mutable std::string pending_record, last_record;
        mutable unsigned int step=numbers::invalid_unsigned_int,cuts=0;
        mutable double previous_dt=-1.;
        mutable std::pair<unsigned int,double> rejected={numbers::invalid_unsigned_int,-1.};
        double surface_height=0.;
        Point<dim> junction;
        BoundingBox<dim> patch;
    };
    ASPECT_REGISTER_BOUNDARY_VELOCITY_MODEL(BalancedLoading,"BP3 balanced loading",
                                            "Integrated BP3 plate motion with a volume lift and a Stokes velocity correction.")
  }

  namespace MeshRefinement
  {
    template <int dim>
    class HistoricalMesh : public Interface<dim>, public SimulatorAccess<dim>, public PrescribedContactRegion<dim>
    {
      public:
        static void declare_parameters(ParameterHandler &prm)
        {
          prm.enter_subsection("Mesh refinement");
          prm.enter_subsection("BP3 historical footprint");
          prm.declare_entry("Refine bottom contact","false",Patterns::Bool(),
                            "Use a 1.953125 m basal patch, retaining the 3.90625 m band. "
                            "Include one extra initial global pass to reach this level.");
          prm.declare_entry("Local qualification mesh","false",Patterns::Bool(),
                            "Use 62.5 m band cells away from the surface, junction and bottom in local startup tests.");
          prm.leave_subsection();
          prm.leave_subsection();
        }

        void parse_parameters(ParameterHandler &prm) override
        {
          patched=use_patch(prm);
          local_mesh=prm.get_bool({"Mesh refinement","BP3 historical footprint"},"Local qualification mesh");
        }

        std::optional<BoundingBox<dim>> prescribed_contact_region() const override
        {
          return patched ? std::optional<BoundingBox<dim>>(bottom_patch(*this)) : std::nullopt;
        }

        void initialize() override
        {
          // Measure the final p4est mesh, after grading and repartitioning.
          // This also runs on restart, before histories are rebound to the mesh.
          this->get_signals().edit_parameters_pre_setup_dofs.connect(
            [this](const SimulatorAccess<dim> &, Parameters<dim> &) { write_footprint(); },
            boost::signals2::at_front);
        }

        void tag_additional_cells() const override
        {
          AssertThrow(dim==2,ExcMessage("The historical BP3 experiment requires a two-dimensional box."));
          const auto &g=box(*this);
          const double fine=finest(*this)*(patched ? 2. : 1.);
          const auto region=prescribed_contact_region();
          const double coarse=std::ldexp(g.get_extents()[0]/g.get_repetitions()[0],
                                         -static_cast<int>(this->get_parameters().min_grid_level));
          const double band=std::max(2.*ell,profile().radius.back()+2.*fine);
          const double footprint=(profile().radius.back()+coarse*(sine+.5))/sine+fine;
          const double top=g.get_origin()[1]+g.get_extents()[1];
          for (const auto &cell:this->get_triangulation().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const auto lo=cell->vertex(0), hi=cell->vertex(GeometryInfo<dim>::vertices_per_cell-1);
                const double h=hi[0]-lo[0];
                AssertThrow(std::abs(h-(hi[1]-lo[1]))<1.e-10*h,ExcMessage("BP3 grading requires square cells."));
                const double d=std::abs(distance(cell->center(),g))-.5*h*(sine+.5);
                double target=d<=band ? fine : std::min(coarse,2.*fine+(d-band)/4.);
                for (double y :
                     {
                       top,g.get_origin()[1]
                     })
                  {
                    const double x=(top-y)*.5/sine;
                    if (lo[0]<=x+footprint && hi[0]>=x-footprint && lo[1]<=y+2.*fine && hi[1]>=y-2.*fine)
                      target=fine;
                  }
                if (local_mesh)
                  {
                    const double junction=top-40000.*sine;
                    const double near=std::min({std::abs(cell->center()[1]-junction),top-cell->center()[1],
                                                cell->center()[1]-g.get_origin()[1]})-.5*h;
                    target=std::max(target,std::min(62.5,std::max(fine,(near-64.)/3.)));
                  }
                if (intersects(region,lo,hi))
                  target=fine/2.;
                cell->clear_refine_flag();
                cell->clear_coarsen_flag();
                if (h>target*(1.+1.e-12))
                  cell->set_refine_flag();
              }
        }

      private:
        bool patched=false;

        bool local_mesh=false;

        static bool intersects(const std::optional<BoundingBox<dim>> &region,
                               const Point<dim> &lo,
                               const Point<dim> &hi)
        {
          if (!region)
            return false;
          const auto &[a,b]=region->get_boundary_points();
          return lo[0]<b[0] && hi[0]>a[0] && lo[1]<b[1] && hi[1]>a[1];
        }

        void write_footprint() const
        {
          const auto &geometry=box(*this);
          const double fine=finest(*this)*(patched ? 2. : 1.);
          const auto region=prescribed_contact_region();
          const double coarse=std::ldexp(geometry.get_extents()[0]/geometry.get_repetitions()[0],
                                         -static_cast<int>(this->get_parameters().min_grid_level));
          const double top=geometry.get_origin()[1]+geometry.get_extents()[1];
          const double bottom=geometry.get_origin()[1];
          const double pad=(profile().radius.back()+coarse*(sine+.5))/sine+fine;
          // Count cells and incorrect sizes independently on the support,
          // base contact and surface contact. A cell can belong to several.
          std::vector<unsigned int> counts(11);
          double patch_min=std::numeric_limits<double>::max(), band_min=patch_min;
          std::vector<double> bounds(4,-std::numeric_limits<double>::infinity());
          std::vector<double> patch_bounds(4,-std::numeric_limits<double>::infinity());
          double area=0.;
          for (const auto &cell:this->get_triangulation().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                const auto lo=cell->vertex(0), hi=cell->vertex(GeometryInfo<dim>::vertices_per_cell-1);
                const auto width=hi-lo;
                area+=cell->measure();
                for (unsigned int d=0; d<2; ++d)
                  {
                    bounds[2*d]=std::max(bounds[2*d],-lo[d]);
                    bounds[2*d+1]=std::max(bounds[2*d+1],hi[d]);
                  }
                const bool in_patch=intersects(region,lo,hi);
                const double expected=in_patch ? fine/2. : fine;
                const bool resolved=width[0]==expected && width[1]==expected;
                if (in_patch)
                  {
                    for (unsigned int d=0; d<2; ++d)
                      {
                        patch_bounds[2*d]=std::max(patch_bounds[2*d],-lo[d]);
                        patch_bounds[2*d+1]=std::max(patch_bounds[2*d+1],hi[d]);
                      }
                    ++counts[7];
                    counts[8]+=!resolved;
                    patch_min=std::min(patch_min,width[0]);
                  }
                counts[10]+=width[0]>fine && width[1]>fine;
                const auto count=[&](const unsigned int region)
                {
                  ++counts[2*region];
                  counts[2*region+1]+=!resolved;
                };
                if (std::abs(distance(cell->center(),geometry)) <= profile().radius.back()+.5*(sine*width[0]+.5*width[1]))
                  {
                    count(0);
                    if (!in_patch && cell->center()[1]>bottom+46.875)
                      {
                        ++counts[9];
                        band_min=std::min(band_min,width[0]);
                      }
                  }
                for (unsigned int end=0; end<2; ++end)
                  {
                    const double y=end==0 ? bottom : top;
                    const double x=(top-y)*.5/sine;
                    if (lo[0]<=x+pad && hi[0]>=x-pad && lo[1]<=y+2.*fine && hi[1]>=y-2.*fine)
                      count(end+1);
                  }
                counts[6]+=width[0]>coarse || width[1]>coarse;
              }
          const auto comm=this->get_mpi_communicator();
          Utilities::MPI::sum(counts,comm,counts);
          Utilities::MPI::max(bounds,comm,bounds);
          if (patched)
            Utilities::MPI::max(patch_bounds,comm,patch_bounds);
          area=Utilities::MPI::sum(area,comm);
          patch_min=Utilities::MPI::min(patch_min,comm);
          band_min=Utilities::MPI::min(band_min,comm);
          const auto total=this->get_triangulation().n_global_active_cells();
          bool success=true;
          if (Utilities::MPI::this_mpi_process(comm)==0)
            {
              std::ofstream out(this->get_output_directory()+"bp3-mesh.txt");
              out << "cells xmin xmax ymin ymax area_m2 fine_m support bad_support base bad_base surface bad_surface bad_coarse patch bad_patch distant exterior patch_m band_m patch_xmin patch_xmax patch_ymin patch_ymax\n"
                  << std::setprecision(17) << total << ' ' << -bounds[0] << ' ' << bounds[1] << ' '
                  << -bounds[2] << ' ' << bounds[3] << ' ' << area << ' ' << fine;
              for (const auto n:counts) out << ' ' << n;
              out << ' ' << (patched ? patch_min : 0.) << ' ' << band_min;
              for (unsigned int d=0; d<2; ++d)
                out << ' ' << (patched ? -patch_bounds[2*d] : 0.) << ' ' << (patched ? patch_bounds[2*d+1] : 0.);
              out << '\n';
              out.close();
              success=out.good();
            }
          AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(success),comm),
                      ExcMessage("Could not write the historical BP3 mesh inventory."));
          AssertThrow(!patched || (counts[7]==1728 && !counts[8] && counts[9] && counts[10]),
                      ExcMessage("Missing or incorrectly resolved BP3 patch, distant band or exterior."));
          AssertThrow(counts[0] && counts[2] && counts[4] && !((!local_mesh && counts[1]) || counts[3] || counts[5] || counts[6]),
                      ExcMessage("The historical mesh does not resolve the physical support or contact footprints."));
        }
    };
    ASPECT_REGISTER_MESH_REFINEMENT_CRITERION(HistoricalMesh,"BP3 historical footprint",
                                              "Startup-only dyadic support and contact refinement of the historical BP3 box.")
  }
}
