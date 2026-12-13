/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */

#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator/assemblers/fault_stress.h>
#include <aspect/simulator_signals.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/affine_constraints.templates.h>

#include <fstream>
#include <iomanip>
#include <mutex>

namespace aspect::MaterialModel
{
  namespace
  {
    using Fields = LinearAlgebra::BlockVector;
    using Index = types::global_dof_index;
    // Physical SI quantities in patch.prm. The analytic solution translates
    // along the initial stress isolines, with zero strain. Only the parent is isotropic in plane.
    constexpr double dt = .1, G = 10., eta = 1., impedance = 4.;
    constexpr double beta = 1./(1.+.5*dt *G/eta), kappa = .5*dt *G *beta;
    constexpr double speed = 1./(impedance+kappa), wall = .125+.25*dt/2.;
    double parent(const Point<2> &x)
    {
      return .3+.5*x[1];
    }

    double field(const unsigned int c, const Point<2> &x, const bool direction)
    {
      const double y = x[1]<.5 ? x[1] : 1.-x[1];
      const double b = x[0]*(1.-x[0])*y*(.5-y);
      if (c == 0)
        return direction ? -.6*b : wall+1.1*b;
      if (c == 1)
        return direction ? .9*b : -.7*b;
      return direction ? -.4*x[0]+.1*x[1] : .5+.3*x[0]-.2*x[1]+.12*x[0]*x[1];
    }

    SymmetricTensor<2,2> strain(const Point<2> &x, const bool dir)
    {
      const double y = x[1]<.5 ? x[1] : 1.-x[1];
      const double bx = (1.-2.*x[0])*y*(.5-y);
      const double by = x[0]*(1.-x[0])*(.5-2.*y)*(x[1]<.5 ? 1. : -1.);
      const double a = dir ? -.6 : 1.1, b = dir ? .9 : -.7;
      SymmetricTensor<2,2> e;
      e[0][0] = a*bx;
      e[1][1] = b*by;
      e[0][1] = .5*(a*by+b*bx);
      return e;
    }

    struct CellAssembly
    {
      FullMatrix<double> matrix;
      Vector<double> rhs;
      std::vector<Index> ids;
    };

    // Observe the actual last volume assembler before ASPECT scatters its row.
    // This closed box has neither traction faces nor body forces.
    struct NativeAssembly : Assemblers::Interface<2>
    {
      const SimulatorAccess<2> &sim;
      mutable std::map<CellId,CellAssembly> cells;
      mutable std::unique_ptr<AffineConstraints<double>> constraints;
      mutable std::mutex mutex;

      explicit NativeAssembly(const SimulatorAccess<2> &sim) : sim(sim) {}
      void execute(internal::Assembly::Scratch::ScratchBase<2> &scratch,
                   internal::Assembly::CopyData::CopyDataBase<2> &data) const override
      {
        if (sim.get_timestep_number()!=1)
          return;
        const auto &s = dynamic_cast<const internal::Assembly::Scratch::StokesSystem<2>&>(scratch);
        const auto &d = dynamic_cast<const internal::Assembly::CopyData::StokesSystem<2>&>(data);
        const std::lock_guard<std::mutex> lock(mutex);
        if (!constraints)
          constraints = std::make_unique<AffineConstraints<double>>(sim.get_current_constraints());
        auto &stored = cells[s.cell->id()];
        stored.ids = d.local_dof_indices;
        stored.rhs = d.local_rhs;
        if (s.rebuild_stokes_matrix)
          stored.matrix = d.local_matrix;
      }
    };

    std::ofstream output(const SimulatorAccess<2> &sim, const std::string &name)
    {
      std::ofstream file(sim.get_output_directory()+name+"-"+
                         std::to_string(Utilities::MPI::this_mpi_process(sim.get_mpi_communicator()))+".csv");
      file << std::setprecision(17);
      AssertThrow(file,ExcIO());
      return file;
    }

    // Observe the pointwise Maxwell endpoint and the rotated DG field before
    // outward transport. Neither supplies data for the expected stresses.
    void observe_recovery(const PhaseFieldFault<2>    &material,
                          const FaultStokesCoupling<2> &fault,
                          const Transport::CellStress  &rotated)
    {
      const auto &fe = material.get_fe();
      const auto &intro = material.introspection();
      const auto &dg = fe.base_element(intro.base_elements.compositional_fields[0]);
      const Quadrature<2> nodes(dg.get_unit_support_points());
      FEValues<2> values(material.get_mapping(),fe,nodes,update_gradients | update_values | update_quadrature_points);
      std::vector<SymmetricTensor<2,2>> strain_rates(nodes.size());
      std::vector<Tensor<1,2>> velocity(nodes.size());
      auto out = output(material,"recovery");
      out << "cell,component,basis,maxwell_Pa,rotated_Pa,ux,uy\n";
      for (const auto rate : fault.initial_rates())
        AssertThrow(std::abs(rate-speed)<2.e-10,ExcMessage("Unexpected accepted parent slip rate."));
      for (const auto &cell : material.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            values.reinit(cell);
            values[intro.extractors.velocities].get_function_symmetric_gradients(material.get_solution(),strain_rates);
            values[intro.extractors.velocities].get_function_values(material.get_old_solution(),velocity);
            for (unsigned int i=0; i<nodes.size(); ++i)
              {
                const auto tensor = material.endpoint_stress(cell,values.quadrature_point(i),.35,strain_rates[i]);
                for (unsigned int c=0; c<3; ++c)
                  out << cell->id() << ',' << c << ',' << i << ',' << tensor.access_raw_entry(c) << ','
                      << rotated.at(cell->id())[i].access_raw_entry(c) << ',' << velocity[i][0] << ',' << velocity[i][1] << '\n';
              }
          }
    }

    using CellLoads = std::map<CellId,Vector<double>>;

    // Difference the production slip projection and Q3 RHS assembler at a
    // fixed transported parent, before either nonlinear driver touches it.
    CellLoads difference_slip_load(const SimulatorAccess<2> &sim, FaultStokesCoupling<2> &fault)
    {
      const auto &intro = sim.introspection();
      const auto &fields = sim.get_old_solution();
      const auto &fe = sim.get_fe();
      const unsigned int n = intro.stokes_dof_info.size();
      const QGauss<2> q(3);
      const QGauss<1> face(3);
      internal::Assembly::Scratch::StokesSystem<2> scratch(fe,sim.get_mapping(),q,face,
                                                           update_values | update_gradients | update_JxW_values | update_quadrature_points,
                                                           update_default,intro.n_compositional_fields,n,false,false,true,false,false);
      Assemblers::FaultStressLoad<2> load;
      load.initialize_simulator(sim.get_simulator());
      load.create_additional_material_model_outputs(scratch.material_model_outputs);
      const auto incoming = fault.initial_rates();
      CellLoads difference;
      constexpr double h = 1.e-4;
      for (const double step :
      {
        -h,h
      })
      {
        std::vector<double> perturbed(3);
        for (unsigned int i=0; i<3; ++i)
          perturbed[i] = speed+step*(.07+.05*i);
        fault.set_trial_rates(fields,perturbed);
        for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              internal::Assembly::CopyData::StokesSystem<2> data(n,false);
              scratch.reinit(cell);
              cell->get_dof_indices(scratch.local_dof_indices);
              data.extract_stokes_dof_indices(scratch.local_dof_indices,intro);
              scratch.material_model_inputs.reinit(scratch.finite_element_values,cell,intro,fields);
              sim.get_material_model().evaluate(scratch.material_model_inputs,scratch.material_model_outputs);
              load.execute(scratch,data);
              if (step<0.)
                difference[cell->id()] = data.local_rhs;
              else
                {
                  data.local_rhs -= difference.at(cell->id());
                  data.local_rhs *= .5/h;
                  difference.at(cell->id()) = data.local_rhs;
                }
            }
      }
      fault.set_trial_rates(fields,incoming);
      return difference;
    }

    void check(const SimulatorAccess<2> &sim, const FaultStokesCoupling<2> &fault,
               const NativeAssembly &assembly, const CellLoads &centered_slip, const Fields &accepted)
    {
      for (const auto rate : fault.initial_rates())
        AssertThrow(std::abs(rate-speed)<2.e-10,ExcMessage("Unexpected converged slip rate."));
      const auto comm = sim.get_mpi_communicator();
      const auto &intro = sim.introspection();
      const auto &fe = sim.get_fe();
      const auto &dofs = sim.get_dof_handler();
      AssertThrow(assembly.constraints && !assembly.cells.empty(),ExcMessage("Missing midpoint Stokes assembly."));
      const auto &constraints = *assembly.constraints;
      const auto &extract = intro.extractors;
      const double scaling = sim.get_pressure_scaling();
      const auto &partition = intro.index_sets;
      Fields physical(partition.system_partitioning,comm), direction(physical);
      physical = accepted; // retain the fixed phase for Newton's bulk sampling
      std::map<Index,std::pair<unsigned int,Point<2>>> nodes;
      std::vector<Index> ids(fe.n_dofs_per_cell());
      for (const auto &cell : dofs.active_cell_iterators())
        if (cell->is_locally_owned() || cell->is_ghost())
          {
            cell->get_dof_indices(ids);
            for (const auto &entry : intro.stokes_dof_info)
              {
                const unsigned int i = entry.local_dof_index;
                const auto x = sim.get_mapping().transform_unit_to_real_cell(cell,fe.unit_support_point(i));
                const unsigned int c = fe.system_to_component_index(i).first;
                nodes[ids[i]] = {c,x};
                if (dofs.locally_owned_dofs().is_element(ids[i]))
                  {
                    physical(ids[i]) = field(c,x,false);
                    direction(ids[i]) = field(c,x,true);
                  }
              }
          }
      physical.compress(VectorOperation::insert);
      direction.compress(VectorOperation::insert);
      const auto apply_matrix = [&](const Fields &values)
      {
        Fields src(partition.stokes_partitioning,comm), dst(src);
        src.block(0) = values.block(0);
        src.block(1) = values.block(1);
        src.block(1) /= scaling;
        IndexSet stokes(dofs.n_dofs());
        stokes.add_range(0,src.size());
        constraints.get_view(stokes).set_zero(src);
        const auto &A = sim.get_system_matrix();
        for (unsigned int i=0; i<2; ++i)
          {
            A.block(i,0).vmult(dst.block(i),src.block(0));
            A.block(i,1).vmult_add(dst.block(i),src.block(1));
          }
        return dst;
      };
      const auto gathered = [&](const Fields &values)
      {
        Fields result(partition.system_partitioning,partition.system_relevant_partitioning,comm);
        result = values;
        return result;
      };
      auto action = apply_matrix(physical);
      const auto A_direction = apply_matrix(direction);
      auto tangent = A_direction;
      auto equilibrium = apply_matrix(accepted);
      const auto p = gathered(physical), d = gathered(direction);
      const std::vector<double> rates(3,speed), dr = {.07,.12,.17};
      const auto section = fault.linearize_section_balance(p,rates);
      Fields slip(partition.stokes_partitioning,comm);
      section.add_slip_rhs(dr,slip);
      tangent -= slip;
      const auto Gd = section.bulk_to_fault(d), Kd = section.balance.rate_tangent(dr);
      auto section_file = output(sim,"section");
      section_file << "station,tangent,centered_1e3,centered_1e4,reference\n";
      std::vector<std::vector<double>> centered;
      for (const double h :
      {
        1.e-3,1.e-4
      })
      {
        auto plus = physical, minus = physical;
        plus.add(h,direction);
        minus.add(-h,direction);
        auto vp = rates, vm = rates;
        for (unsigned int j=0; j<rates.size(); ++j)
          {
            vp[j] += h*dr[j];
            vm[j] -= h*dr[j];
          }
        const auto rp = fault.linearize_section_balance(gathered(plus),vp).balance.residual;
        const auto rm = fault.linearize_section_balance(gathered(minus),vm).balance.residual;
        auto &fd = centered.emplace_back(rp);
        for (unsigned int j=0; j<rates.size(); ++j)
          fd[j] = (rp[j]-rm[j])/(2.*h);
      }

      Fields rhs(partition.stokes_partitioning,comm), bare(rhs), fd_load(rhs);
      // Integrate at five Gauss points per axis independently of the Q3
      // Stokes and Q8 strip/projector rules. All integrands here are polynomial.
      const QGauss<2> rule(5);
      FEValues<2> fv(sim.get_mapping(),fe,rule,update_values | update_gradients |
                     update_quadrature_points | update_JxW_values);
      enum Term { stage, derivative, parent_term, pressure_term, count };
      std::vector<Fields> ref(count,rhs);
      Fields uncondensed(rhs);
      std::vector<double> section_ref(3);
      auto dg_file = output(sim,"published");
      dg_file << "cell,component,basis,x,y,published_Pa,reference_Pa,stage_variant_Pa,moment_Pa_m2,reference_moment_Pa_m2\n";
      const auto &dg = fe.base_element(intro.base_elements.compositional_fields[0]);
      const unsigned int n = dg.n_dofs_per_cell();
      for (const auto &cell : dofs.active_cell_iterators())
        if (cell->is_locally_owned())
          {
            const auto &native = assembly.cells.at(cell->id());
            constraints.distribute_local_to_global(native.rhs,native.ids,rhs,native.matrix);
            constraints.distribute_local_to_global(native.rhs,native.ids,bare);
            constraints.distribute_local_to_global(centered_slip.at(cell->id()),native.ids,fd_load);
            fv.reinit(cell);
            cell->get_dof_indices(ids);
            std::vector<Vector<double>> local(count,Vector<double>(native.ids.size()));
            FullMatrix<double> mass(n,n);
            std::array<Vector<double>,3> moments;
            for (auto &v : moments)
              v.reinit(n);
            for (unsigned int q=0; q<rule.size(); ++q)
              {
                const auto &x = fv.quadrature_point(q);
                const auto I = unit_symmetric_tensor<2>();
                const double T = parent(x), scale = fv.JxW(q);
                const double dv = .07+.1*x[1];
                const auto e = strain(x,false), de = strain(x,true);
                auto tau = beta*T*I+2.*kappa*(e-trace(e)/3.*I);
                // For upward ordered labels the left normal is (-1,0), so
                // subtracting the slip strain adds kappa V to tau_xy.
                tau[0][1] += kappa*speed;
                auto dtau = 2.*kappa*(de-trace(de)/3.*I);
                dtau[0][1] += kappa*dv;
                const auto seg = x[1]<.5 ? 0U : 1U;
                const double xi = 2.*x[1]-seg;
                // Driving shear is -tau_xy. The state-free resistance is Z V.
                const double dforce = -dtau[0][1]-impedance*dv;
                section_ref[seg] += scale*(1.-xi)*dforce;
                section_ref[seg+1] += scale*xi*dforce;
                for (unsigned int a=0; a<native.ids.size(); ++a)
                  {
                    const unsigned int i = intro.stokes_dof_info[a].local_dof_index;
                    const auto test = fv[extract.velocities].symmetric_gradient(i,q);
                    const double div = trace(test), psi = fv[extract.pressure].value(i,q);
                    local[pressure_term][a] -= scale*field(2,x,false)*div;
                    local[parent_term][a] += scale*T*div;
                    local[stage][a] += scale*(tau*test-field(2,x,false)*div-scaling*psi*trace(e));
                    local[derivative][a] += scale*(dtau*test-field(2,x,true)*div-scaling*psi*trace(de));
                  }
                for (unsigned int a=0; a<n; ++a)
                  {
                    const double w = scale*dg.shape_value(a,rule.point(q));
                    for (unsigned int b=0; b<n; ++b)
                      mass(a,b) += w*dg.shape_value(b,rule.point(q));
                    moments[0][a] += w*(2.*beta-1.)*T;
                    moments[1][a] += w*(2.*beta-1.)*T;
                    moments[2][a] += w*2.*kappa*speed;
                  }
              }
            for (unsigned int t=0; t<count; ++t)
              constraints.distribute_local_to_global(local[t],native.ids,ref[t]);
            uncondensed.add(native.ids,local[stage]);
            auto inverse = mass;
            inverse.gauss_jordan();
            for (unsigned int c=0; c<3; ++c)
              {
                Vector<double> coefficients(n), native_moments(n), expected(n);
                for (unsigned int a=0; a<n; ++a)
                  coefficients[a] = accepted(ids[fe.component_to_system_index(intro.component_indices.compositional_fields[c],a)]);
                mass.vmult(native_moments,coefficients);
                inverse.vmult(expected,moments[c]);
                for (unsigned int a=0; a<n; ++a)
                  {
                    const auto x = sim.get_mapping().transform_unit_to_real_cell(cell,dg.unit_support_point(a));
                    const double published_stage = .5*(coefficients[a]+(c<2 ? parent(x) : 0.));
                    dg_file << cell->id() << ',' << c << ',' << a << ',' << x[0] << ',' << x[1] << ','
                            << coefficients[a] << ',' << expected[a] << ',' << published_stage << ','
                            << native_moments[a] << ',' << moments[c][a] << '\n';
                  }
              }
          }
      for (auto *v :
           {
             &rhs,&bare,&uncondensed,&fd_load
           })
        v->compress(VectorOperation::add);
      equilibrium -= rhs;
      for (auto &v : ref)
        v.compress(VectorOperation::add);
      Utilities::MPI::sum(section_ref,comm,section_ref);
      for (unsigned int j=0; j<rates.size(); ++j)
        section_file << j << ',' << Gd[j]-Kd[j] << ',' << centered[0][j] << ',' << centered[1][j] << ',' << section_ref[j] << '\n';
      auto row_file = output(sim,"rows");
      row_file << "row,component,x,y,Au,rhs,raw_rhs,residual,reference,tangent,tangent_reference,slip_rhs,"
               << "parent,pressure,transpose,endpoint_variant,equilibrium,centered_tangent\n";
      auto bc_file = output(sim,"constraints");
      bc_file << "row,component,x,y,lift,entries,polynomial_error\n";
      for (const auto &[row,node] : nodes)
        if (dofs.locally_owned_dofs().is_element(row))
          {
            const auto &[c,x] = node;
            if (constraints.is_constrained(row))
              {
                const auto &line = *constraints.get_constraint_entries(row);
                const double lift = constraints.get_inhomogeneity(row)*(c==2 ? scaling : 1.);
                double e = lift-field(c,x,false);
                for (const auto &[master,weight] : line)
                  e += weight*field(c,nodes.at(master).second,false);
                bc_file << row << ',' << c << ',' << x[0] << ',' << x[1] << ',' << lift
                        << ',' << line.size() << ',' << e << '\n';
              }
            else
              {
                const double residual = action(row)-rhs(row);
                // Private counterfactual: double the complete native mechanical
                // stress term and subtract the parent once, retaining -p div w.
                const double endpoint = 2.*residual-ref[parent_term](row)-ref[pressure_term](row);
                row_file << row << ',' << c << ',' << x[0] << ',' << x[1] << ',' << action(row) << ',' << rhs(row)
                         << ',' << bare(row) << ',' << residual << ',' << ref[stage](row) << ',' << tangent(row)
                         << ',' << ref[derivative](row) << ',' << slip(row) << ',' << ref[parent_term](row)
                         << ',' << ref[pressure_term](row) << ',' << ref[stage](row)-uncondensed(row) << ','
                         << (c==2 ? residual : endpoint) << ',' << equilibrium(row) << ',' << A_direction(row)-fd_load(row) << '\n';
              }
          }
    }
  }

  template <int dim>
  class MatureMidpointPatch : public PhaseFieldFault<dim>
  {
    public:
      static void declare_parameters(ParameterHandler &prm)
      {
        prm.enter_subsection("Material model");
        prm.enter_subsection("Mature midpoint patch");
        prm.declare_entry("Stage constraints","pressure",
                          Patterns::Selection("pressure|top normal|top normal and pressure"),
                          "Prescribe the lower-left pressure, the top normal velocity, or both at the stage.");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void parse_parameters(ParameterHandler &prm) override
      {
        PhaseFieldFault<dim>::parse_parameters(prm);
        prm.enter_subsection("Material model");
        prm.enter_subsection("Mature midpoint patch");
        stage_constraints = prm.get("Stage constraints");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void initialize() override
      {
        PhaseFieldFault<dim>::initialize();
        if constexpr (dim==2)
          {
            if (this->get_parameters().pressure_normalization=="no")
              this->get_signals().post_constraints_creation_at_time.connect(
                [this](const SimulatorAccess<2> &sim, const double t, AffineConstraints<double> &constraints)
              {
                const auto &fe = sim.get_fe();
                if (stage_constraints != "pressure" && t<.075)
                  {
                    const FEValuesExtractors::Scalar vertical(sim.introspection().component_indices.velocities[1]);
                    const auto rows = DoFTools::extract_boundary_dofs(sim.get_dof_handler(),fe.component_mask(vertical), {3});
                    for (const auto row : rows)
                      if (constraints.can_store_line(row) && !constraints.is_constrained(row))
                        constraints.add_line(row);
                  }
                if (stage_constraints == "top normal")
                  return;
                const unsigned int p = sim.introspection().component_indices.pressure;
                std::vector<Index> ids(fe.n_dofs_per_cell());
                for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
                  if ((cell->is_locally_owned() || cell->is_ghost()) && cell->vertex(0).norm()<1.e-12)
                    {
                      cell->get_dof_indices(ids);
                      const Index row = ids[fe.component_to_system_index(p,0)];
                      constraints.add_line(row);
                      constraints.set_inhomogeneity(row,.4+2.*t);
                    }
              });
            this->get_signals().set_assemblers.connect([this](const SimulatorAccess<2> &, Assemblers::Manager<2> &manager)
            {
              auto snapshot = std::make_unique<NativeAssembly>(*this);
              assembly = snapshot.get();
              manager.stokes_system.push_back(std::move(snapshot));
            });
            this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<2> &, const bool temperature,
                                                                     const unsigned int c, const SolverControl &)
            {
              if (!temperature && this->get_timestep_number()==1 && c==this->introspection().compositional_index_for_name("stress_xy"))
                centered_slip = difference_slip_load(*this,*this->coupling);
            });
            this->coupling->post_stress_recovery.connect([this](const Transport::CellStress &rotated)
            {
              if (this->get_timestep_number()==1)
                observe_recovery(*this,*this->coupling,rotated);
            });
            this->get_signals().post_accept_timestep.connect([this](Fields &accepted)
            {
              if (this->get_timestep_number()==1)
                check(*this,*this->coupling,*assembly,centered_slip,accepted);
            });
          }
      }
    private:
      std::string stage_constraints;
      const NativeAssembly *assembly = nullptr;
      CellLoads centered_slip;
  };

  ASPECT_REGISTER_MATERIAL_MODEL(MatureMidpointPatch,"mature midpoint patch",
                                 "Measure native mature Stokes rows and the accepted stress DG moments.")
}
