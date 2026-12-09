/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/material_model/phase_field_fault/slip_speed_prescription.h>
#include <aspect/simulator/assemblers/fault_stress.h>
#include <aspect/simulator/solver/phase_field_fault_assembly.h>
#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/simulator_signals.h>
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
    constexpr double probe_speed = .04; // mean speed, m/s

    // The unit-square specimen has three equal strips. The affine profile
    // is exact in mature Q1 and its strip average equals its midpoint value.
    double speed_factor(bool varying, double x)
    {
      return varying ? .5+x : 1.;
    }

    // A Q2 FE velocity (m/s) whose shear varies in both directions.
    double virtual_velocity(const Point<2> &p)
    {
      const double y = p[1]-.5;
      return (1.+p[0])*(y+4.*y*std::abs(y));
    }

    // V = Vfree - M f. Impose V kinematically, including its derivative at
    // fixed V. This test does not invoke a friction root or carry an age.
    class PrescribedRate : public Rheology::FaultResistance
    {
      public:
        PrescribedRate(double imposed, bool varying) : imposed(imposed), varying(varying) {}
        std::string name() const override
        {
          return "patch kinematics";
        }
        void initialize(unsigned int count) override
        {
          n_sections = count;
        }
        std::vector<double> parameters() const override
        {
          return varying ? std::vector<double> {imposed,1.} :
                 std::vector<double> {imposed};
        }
        Rheology::FaultTraction at_speed(unsigned int, double, double, double) const override
        {
          return {0., 0., 0.}; // all mature vertices have prescribed rates
        }
        Rheology::SectionRoot solve_strip(unsigned int strip, double free, double mobility, double, double) const override
        {
          AssertThrow(mobility > 0., ExcMessage("Missing formed-band mobility."));
          AssertIndexRange(strip,n_sections);
          const double target = trial.value_or(imposed)*speed_factor(varying,(strip+.5)/n_sections);
          return {target, (free-target)/mobility, 1./mobility};
        }
        // Scoped to the private FaultStageSystem evaluation on this MPI process.
        static inline thread_local std::optional<double> trial;
      private:
        double imposed;
        bool varying;
        unsigned int n_sections = 0;
    };

    const bool registered = []()
    {
      Rheology::FaultResistance::register_law("patch kinematics",
                                              [](ParameterHandler &prm, Rheology::FaultResistance::Route)
      {
        prm.declare_entry("Patch speed", "1e-30", Patterns::Double(0.),
                          "Mean section speed in m/s.");
        prm.declare_entry("Vary patch speed", "false", Patterns::Bool(),
                          "Prescribe the affine profile on the unit trace.");
      }, [](const ParameterHandler &prm, Rheology::FaultResistance::Route) -> std::unique_ptr<Rheology::FaultResistance>
      {
        return std::make_unique<PrescribedRate>(prm.get_double("Patch speed"),prm.get_bool("Vary patch speed"));
      });
      SlipSpeedPrescription::register_rule("patch kinematics", [](ParameterHandler &) {},
      [](const ParameterHandler &prm) -> SlipSpeedPrescription::Rule
      {
        return [v=prm.get_double("Patch speed"), varying=prm.get_bool("Vary patch speed")](double x)
        {
          return v*speed_factor(varying,x);
        };
      });
      return true;
    }();

    double value(unsigned int c, const Point<2> &p, bool direction)
    {
      const double x = p[0], y = p[1];
      if (c==0) return direction ? .08*x*x+.07*y : .3*y;
      if (c==1) return direction ? -.12*y*y+.07*x : .3*x;
      return direction ? .2*x+.1*y : .5+.16*x-.1*y+.08*x*y;
    }

    std::ofstream file(const SimulatorAccess<2> &sim, const std::string &name)
    {
      std::ofstream out(sim.get_output_directory()+name+"-"+
                        std::to_string(Utilities::MPI::this_mpi_process(sim.get_mpi_communicator()))+".csv");
      AssertThrow(out,ExcIO());
      out << std::setprecision(17);
      return out;
    }

    struct LocalMatrix
    {
      FullMatrix<double> matrix;
      Vector<double> rhs;
    };

    // Last volume assembler: record exactly the matrix and load that ASPECT
    // scatters. Prescribed wall values and the pressure pin still have rows here.
    struct Capture : Assemblers::Interface<2>
    {
      explicit Capture(const SimulatorAccess<2> &sim) : sim(sim) {}
      void execute(internal::Assembly::Scratch::ScratchBase<2> &scratch,
                   internal::Assembly::CopyData::CopyDataBase<2> &copy) const override
      {
        if (sim.get_timestep_number()!=1) return;
        const auto &s = dynamic_cast<internal::Assembly::Scratch::StokesSystem<2>&>(scratch);
        const auto &d = dynamic_cast<internal::Assembly::CopyData::StokesSystem<2>&>(copy);
        const std::lock_guard<std::mutex> lock(mutex);
        auto &cell = matrices[s.cell->id()];
        if (s.rebuild_stokes_matrix) cell.matrix = d.local_matrix;
        cell.rhs = d.local_rhs;
      }
      const SimulatorAccess<2> &sim;
      mutable std::mutex mutex;
      mutable std::map<CellId,LocalMatrix> matrices;
    };

    using Loads = std::map<CellId,std::array<Vector<double>,2>>;

    struct Node
    {
      unsigned int c;
      Point<2> x;
    };
    using Nodes = std::map<Index,Node>;
    Nodes nodes(const SimulatorAccess<2> &sim);

    Loads prescribed_loads(const SimulatorAccess<2> &sim, FaultStokesCoupling<2> &fault, bool varying)
    {
      const auto &intro = sim.introspection();
      const auto &fields = sim.get_old_solution();
      const auto &fe = sim.get_fe();
      const unsigned int n = intro.stokes_dof_info.size();
      internal::Assembly::Scratch::StokesSystem<2> s(fe,sim.get_mapping(),QGauss<2>(3),QGauss<1>(3),
                                                     update_values|update_gradients|update_JxW_values|update_quadrature_points,update_default,
                                                     intro.n_compositional_fields,n,false,false,true,false,false);
      Assemblers::FaultStressLoad<2> load;
      load.initialize_simulator(sim.get_simulator());
      load.create_additional_material_model_outputs(s.material_model_outputs);
      Loads loads;
      const auto saved = fault.initial_rates();
      std::vector<double> speeds(saved.size());
      for (unsigned int k=0; k<2; ++k)
        {
          // Zero removes the slip contribution from the bulk operator only.
          for (unsigned int j=0; j<speeds.size(); ++j)
            speeds[j] = k*probe_speed*speed_factor(varying,double(j)/(speeds.size()-1));
          fault.set_trial_rates(fields,speeds);
          for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                internal::Assembly::CopyData::StokesSystem<2> d(n,false);
                s.reinit(cell);
                cell->get_dof_indices(s.local_dof_indices);
                d.extract_stokes_dof_indices(s.local_dof_indices,intro);
                s.material_model_inputs.reinit(s.finite_element_values,cell,intro,fields);
                sim.get_material_model().evaluate(s.material_model_inputs,s.material_model_outputs);
                load.execute(s,d);
                loads[cell->id()][k] = d.local_rhs;
              }
        }
      const auto &material = dynamic_cast<const PhaseFieldFault<2> &>(sim.get_material_model());
      auto sample = file(sim,"native");
      sample << "x,y,strip,area,phase,rate,xx,yy,xy,zz,parent_xx,parent_yy,parent_xy\n";
      FEValues<2> fv(sim.get_mapping(),fe,QGauss<2>(8),update_values|update_quadrature_points|update_JxW_values);
      SymmetricTensor<2,2> strain;
      strain[0][1] = .3;
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            fv.reinit(cell);
            std::vector<double> phase(fv.n_quadrature_points);
            fv[intro.extractors.compositional_fields[intro.compositional_index_for_name("phase_field")]].get_function_values(fields,phase);
            for (unsigned int q=0; q<phase.size(); ++q)
              {
                const auto &x = fv.quadrature_point(q);
                const auto transfer = material.phase_profile().sample(x,phase[q]);
                const auto ep = material.endpoint_stress(cell,x,phase[q],strain);
                const auto parent = 2.*material.stage_stress(cell,x,phase[q],strain)-ep;
                sample << x[0] << ',' << x[1] << ',' << transfer.foot.first_vertex << ',' << fv.JxW(q) << ','
                       << phase[q] << ',' << transfer.rate(speeds)*transfer.chi << ',' << ep[0][0] << ',' << ep[1][1] << ','
                       << ep[0][1] << ',' << -(ep[0][0]+ep[1][1]) << ','
                       << parent[0][0] << ',' << parent[1][1] << ',' << parent[0][1] << '\n';
              }
          }
      if (varying)
        {
          Fields direction(intro.index_sets.system_partitioning,sim.get_mpi_communicator());
          for (const auto &[id,p] : nodes(sim))
            if (p.c==intro.component_indices.velocities[0] && sim.get_dof_handler().locally_owned_dofs().is_element(id))
              direction[id] = virtual_velocity(p.x);
          direction.compress(VectorOperation::insert);
          Fields relevant(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,sim.get_mpi_communicator());
          relevant = direction;
          const auto row = fault.linearize_section_balance(fields,speeds).bulk_to_fault(relevant);
          auto reverse = file(sim,"reverse");
          reverse << "section,power_W_m\n";
          for (unsigned int j=0; j<row.size(); ++j)
            reverse << j << ',' << speeds[j]*row[j] << '\n';
        }
      fault.set_trial_rates(fields,saved);
      return loads;
    }

    Nodes nodes(const SimulatorAccess<2> &sim)
    {
      Nodes result;
      const auto &fe = sim.get_fe();
      std::vector<Index> ids(fe.n_dofs_per_cell());
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned() || cell->is_ghost())
          {
            cell->get_dof_indices(ids);
            for (const auto &info : sim.introspection().stokes_dof_info)
              {
                const auto i = info.local_dof_index;
                result[ids[i]] = {fe.system_to_component_index(i).first,
                                  sim.get_mapping().transform_unit_to_real_cell(cell,fe.unit_support_point(i))
                                 };
              }
          }
      return result;
    }

    void mature_rows(const SimulatorAccess<2> &sim, const Capture &snapshot, const Loads &loads,
                     const double imposed)
    {
      const auto &fe = sim.get_fe();
      const auto &intro = sim.introspection();
      const double scaling = sim.get_pressure_scaling();
      const auto points = nodes(sim);
      auto out = file(sim,"rows");
      out << "id,c,x,y,constrained,lift,bulk,formed,tangent,ordinary\n";
      std::vector<Index> ids(fe.n_dofs_per_cell());
      const auto &constraints = sim.get_current_constraints();
      const auto comm = sim.get_mpi_communicator();
      const auto &owned = sim.get_dof_handler().locally_owned_dofs();
      Fields free_trial(intro.index_sets.stokes_partitioning,comm), free_dir(free_trial);
      Fields lifted_rhs(free_trial), tangent_lift(free_trial);
      for (const auto &[id,p] : points)
        if (owned.is_element(id) && !constraints.is_constrained(id))
          {
            const double scale = p.c==2 ? scaling : 1.;
            free_trial[id] = value(p.c,p.x,false)/scale;
            free_dir[id] = value(p.c,p.x,true)/scale;
          }
      free_trial.compress(VectorOperation::insert);
      free_dir.compress(VectorOperation::insert);
      for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(ids);
            const auto &native = snapshot.matrices.at(cell->id());
            const auto &rhs = loads.at(cell->id());
            const auto n = intro.stokes_dof_info.size();
            Vector<double> trial(n), dir(n), lift_dir(n), action(n), tangent(n);
            std::vector<Index> local_rows(n);
            for (unsigned int j=0; j<n; ++j)
              {
                local_rows[j] = ids[intro.stokes_dof_info[j].local_dof_index];
                const auto &p = points.at(local_rows[j]);
                trial[j] = value(p.c,p.x,false)/(p.c==2 ? scaling : 1.);
                dir[j] = value(p.c,p.x,true)/(p.c==2 ? scaling : 1.);
                if (constraints.is_constrained(local_rows[j])) lift_dir[j] = dir[j];
              }
            // b_free - A_free,fixed * lift, and the change in the lift
            // when differentiating the prescribed wall data along dir.
            constraints.distribute_local_to_global(native.rhs,local_rows,lifted_rhs,native.matrix);
            native.matrix.vmult(tangent,lift_dir);
            constraints.distribute_local_to_global(tangent,local_rows,tangent_lift);
            native.matrix.vmult(action,trial);
            native.matrix.vmult(tangent,dir);
            for (unsigned int j=0; j<n; ++j)
              {
                const auto id = ids[intro.stokes_dof_info[j].local_dof_index];
                const auto &p = points.at(id);
                const bool fixed = constraints.is_constrained(id);
                const double scale = p.c==2 ? scaling : 1.;
                const double lifted = fixed ? scale*constraints.get_inhomogeneity(id) : 0.;
                // Matrix columns take p/scaling; the native pressure test row
                // carries scaling as well. Convert the scaled pressure datum back to Pa.
                out << id << ',' << p.c << ',' << p.x[0] << ',' << p.x[1] << ',' << fixed << ',' << lifted << ','
                    << (action[j]-rhs[0][j])/scale << ',' << (action[j]-rhs[1][j])/scale << ','
                    << tangent[j]/scale << ',' << (action[j]-native.rhs[j])/scale << '\n';
                AssertThrow(std::abs(native.rhs[j]-(rhs[0][j]+(imposed/probe_speed)*(rhs[1][j]-rhs[0][j])))<2e-11,
                            ExcMessage("Observed ASPECT load differs from prescribed-slip load."));
              }
          }
      lifted_rhs.compress(VectorOperation::add);
      tangent_lift.compress(VectorOperation::add);
      const auto &matrix = sim.get_system_matrix();
      Fields global_action(free_trial), global_tangent(free_trial);
      for (unsigned int i=0; i<2; ++i)
        {
          matrix.block(i,0).vmult(global_action.block(i),free_trial.block(0));
          matrix.block(i,1).vmult_add(global_action.block(i),free_trial.block(1));
          matrix.block(i,0).vmult(global_tangent.block(i),free_dir.block(0));
          matrix.block(i,1).vmult_add(global_tangent.block(i),free_dir.block(1));
        }
      global_action -= lifted_rhs;
      global_tangent += tangent_lift;
      auto assembled = file(sim,"assembled");
      assembled << "c,x,y,ordinary,tangent\n";
      for (const auto &[id,p] : points)
        if (owned.is_element(id) && !constraints.is_constrained(id))
          {
            const double scale = p.c==2 ? scaling : 1.;
            assembled << p.c << ',' << p.x[0] << ',' << p.x[1] << ','
                      << global_action[id]/scale << ',' << global_tangent[id]/scale << '\n';
          }
    }

    void growing_rows(const SimulatorAccess<2> &sim, const GrowingFault::StripMaterialHistory<2> &material, bool varying)
    {
      using System = GrowingFault::FaultStageSystem;
      auto timing = file(sim,"assembly");
      timing << "operation,seconds\n";
      const double start = MPI_Wtime();
      System op(sim,material,sim.get_solution());
      timing << "setup," << MPI_Wtime()-start << '\n';
      op.freeze_direction_neighborhood();
      const auto points = nodes(sim);
      auto x = op.initial, dir = op.stage_vector(), shear = op.stage_vector();
      for (const auto i : op.owned)
        if (i<op.phase_begin)
          {
            const auto &p = points.at(i);
            const double scale = p.c==2 ? 1./op.G : op.h;
            x[i] = scale*value(p.c,p.x,false);
            dir[i] = scale*value(p.c,p.x,true);
            shear[i] = p.c==0 ? .5*op.h*p.x[1]*p.x[1] : 0.;
          }
      x.update_ghost_values();
      dir.update_ghost_values();
      shear.update_ghost_values();
      // Time the existing operator calls without additional stage evaluations.
      // Each rank records its local interval. The comparison uses their maximum.
      const auto assemble = [&](const System::StageVector &fields, const System::EvaluationMode mode)
      {
        const double before = MPI_Wtime();
        auto evaluation = op.assemble_stage(fields,mode);
        const double seconds = MPI_Wtime()-before;
        const char *name = mode==System::EvaluationMode::linearization ? "linearization" :
                           mode==System::EvaluationMode::residual ? "residual" : "recovery";
        timing << name << ',' << seconds << '\n';
        return evaluation;
      };
      PrescribedRate::trial = 0.;
      const auto bulk = assemble(x,System::EvaluationMode::linearization);
      const auto unloaded_end = assemble(x,System::EvaluationMode::candidate_recovery);
      PrescribedRate::trial = probe_speed;
      const auto formed = assemble(x,System::EvaluationMode::linearization);
      const auto end = assemble(x,System::EvaluationMode::candidate_recovery);
      const auto perturbed = [&](const System::StageVector &direction, const double step)
      {
        auto perturbed_x = x;
        for (const auto i : op.owned)
          perturbed_x[i] += step*direction[i];
        perturbed_x.update_ghost_values();
        return perturbed_x;
      };
      if (varying)
        {
          auto velocity = op.stage_vector();
          for (const auto i : op.owned)
            if (i<op.nv && points.at(i).c==0)
              velocity[i] = op.h*virtual_velocity(points.at(i).x);
          velocity.update_ghost_values();
          const auto loaded = assemble(perturbed(velocity,1.),System::EvaluationMode::residual);
          auto reverse = file(sim,"reverse");
          reverse << "section,power_W_m\n";
          for (unsigned int k=0; k<op.angles.size(); ++k)
            {
              // At fixed V, the change in the condensed reaction is the
              // section action of the virtual velocity, in Pa.
              const double ds = material.sections().length(k,op.angles[k]);
              reverse << k << ',' << ds *formed.roots[k].rate*(loaded.roots[k].resistance-formed.roots[k].resistance) << '\n';
            }
          auto energy = file(sim,"storage");
          energy << "cohesive_J_m,adjoint_defect_J_m\n" << end.ledger.cohesive << ',' << end.ledger.adjoint_defect << '\n';
        }
      const auto centered = [&](const System::StageVector &direction, const double step, const auto &evaluate)
      {
        const auto forward = evaluate(perturbed(direction,step),System::EvaluationMode::residual);
        const auto backward = evaluate(perturbed(direction,-step),System::EvaluationMode::residual);
        auto result = op.stage_vector();
        for (const auto i : op.owned)
          result[i] = (forward.residual[i]-backward.residual[i])/(2.*step);
        return result;
      };
      const auto fd1 = centered(dir,.001,assemble), fd2 = centered(dir,.0001,assemble);
      const auto condensed_action = [&](const System::Evaluation &evaluation, const System::StageVector &direction)
      {
        auto result = op.stage_vector();
        // Each border equation has unit traction diagonal. Eliminating it at
        // fixed section speed gives df = -J_fx dx, including off-rank cells.
        std::vector<double> df(op.angles.size());
        for (const auto &[ij,a] : evaluation.jacobian)
          if (ij.first>=op.n)
            df[ij.first-op.n] -= a*direction[ij.second];
        Utilities::MPI::sum(df,op.comm,df);
        for (const auto &[ij,a] : evaluation.jacobian)
          if (ij.first<op.n)
            result[ij.first] += a*(ij.second>=op.n ? df[ij.second-op.n] : direction[ij.second]);
        op.finish_assembly(result);
        return result;
      };
      const auto bulk_action = condensed_action(bulk,dir), action = condensed_action(formed,dir);
      // Fixed parent and strip speed. d(du_x/dy)=y redistributes the local
      // shear rate even though its strip integral stays fixed. Use endpoint
      // recovery to measure the actual native slip increments on both sides.
      constexpr double shear_step = .001;
      const auto shear_action = condensed_action(formed,shear);
      const auto plus = op.assemble_stage(perturbed(shear,shear_step),System::EvaluationMode::candidate_recovery);
      const auto minus = op.assemble_stage(perturbed(shear,-shear_step),System::EvaluationMode::candidate_recovery);
      const double inverse_span = .5/shear_step;
      const auto shear_fd = centered(shear,.0001,[&](const System::StageVector &fields, const System::EvaluationMode mode)
      {
        return op.assemble_stage(fields,mode);
      });
      // The mobility profile is symmetric about y=1/2. Each prescribed strip
      // needs the same delta(f)=kappa/2 Pa to cancel its mean free-rate change.
      for (unsigned int k=0; k<op.angles.size(); ++k)
        AssertThrow(std::abs(inverse_span*(plus.roots[k].resistance-minus.roots[k].resistance)-10./17.) < 2e-11,
                    ExcMessage("Wrong fixed-speed traction response to nonuniform shear."));
      auto phase_check = file(sim,"mixed-phase");
      phase_check << "id,tangent,fd_1e3,fd_1e4\n";
      for (const auto i : op.owned)
        if (i>=op.phase_begin)
          phase_check << i << ',' << shear_action[i] << ','
                      << inverse_span*(plus.residual[i]-minus.residual[i]) << ',' << shear_fd[i] << '\n';
      PrescribedRate::trial.reset();
      const auto ordinary = assemble(x,System::EvaluationMode::residual);
      auto out = file(sim,"rows");
      out << "id,c,x,y,constrained,lift,bulk,formed,tangent,ordinary,fd_1e3,fd_1e4,bulk_tangent,mixed_tangent,mixed_fd_1e3,mixed_fd_1e4\n";
      for (const auto i : op.owned)
        if (i<op.phase_begin)
          {
            const auto &p = points.at(i);
            const auto it = op.fixed.find(i);
            const bool fixed = it!=op.fixed.end();
            const double scale = p.c==2 ? 1./op.h : op.G;
            const double lift = fixed ? it->second*(p.c==2 ? op.G : 1./op.h) : 0.;
            out << i << ',' << p.c << ',' << p.x[0] << ',' << p.x[1] << ',' << fixed << ',' << lift << ','
                << scale *bulk.residual[i] << ',' << scale *formed.residual[i] << ','
                << scale *action[i] << ',' << scale *ordinary.residual[i] << ',' << scale *fd1[i] << ',' << scale *fd2[i] << ',' << scale *bulk_action[i] << ','
                << scale *shear_action[i] << ',' << scale *inverse_span*(plus.residual[i]-minus.residual[i]) << ',' << scale *shear_fd[i] << '\n';
          }
      auto samples = file(sim,"native");
      samples << "x,y,strip,area,phase,rate,xx,yy,xy,zz,parent_xx,parent_yy,parent_xy,mixed_rate\n";
      for (const auto &[id,cell] : op.cells)
        for (unsigned int q=0; q<cell.points.size(); ++q)
          {
            const auto &p = cell.points[q];
            const auto &ep = end.candidate.cells.at(id)[q];
            const auto &old = material.history().cells.at(id)[q];
            const auto &parent = material.transported_parent(id)[q].stress;
            const double bulk_rate = (unloaded_end.candidate.cells.at(id)[q].signed_shear-old.signed_shear)/(2.*op.h);
            AssertThrow(std::abs(bulk_rate)<2e-11,ExcMessage("Zero imposed slip produced local shear."));
            samples << p.position[0] << ',' << p.position[1] << ',' << p.strip << ',' << p.area << ',' << p.incoming_phase << ','
                    << (ep.signed_shear-old.signed_shear)/(2.*op.h) << ','
                    << ep.stress[0][0] << ',' << ep.stress[1][1] << ',' << ep.stress[0][1] << ',' << ep.stress[2][2] << ','
                    << parent[0][0] << ',' << parent[1][1] << ',' << parent[0][1] << ','
                    << inverse_span*(plus.candidate.cells.at(id)[q].signed_shear-minus.candidate.cells.at(id)[q].signed_shear)/(2.*op.h) << '\n';
          }
    }
  }

  template <int dim>
  class BulkStokesPatch : public PhaseFieldFault<dim>
  {
    public:
      void parse_parameters(ParameterHandler &prm) override
      {
        this->parse_fault_parameters(prm, PhaseFieldFault<dim>::StripInputs::current);
        prm.enter_subsection("Material model");
        prm.enter_subsection("Phase field fault");
        varying = prm.get_bool("Vary patch speed");
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void initialize() override
      {
        PhaseFieldFault<dim>::initialize();
        if constexpr (dim==2)
          {
            this->get_signals().post_constraints_creation_at_time.connect(
              [](const SimulatorAccess<2> &sim, double, AffineConstraints<double> &cons)
            {
              const auto &fe = sim.get_fe();
              std::vector<Index> ids(fe.n_dofs_per_cell());
              for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
                if ((cell->is_locally_owned() || cell->is_ghost()) && cell->vertex(0).norm()==0.)
                  {
                    cell->get_dof_indices(ids);
                    const auto gauge = ids[fe.component_to_system_index(sim.introspection().component_indices.pressure,0)];
                    cons.add_line(gauge);
                    cons.set_inhomogeneity(gauge,.5);
                  }
            });
            if (!this->uses_coupled_phase_mechanics())
              {
                this->get_signals().set_assemblers.connect([this](const SimulatorAccess<2> &, Assemblers::Manager<2> &manager)
                {
                  auto capture = std::make_unique<Capture>(*this);
                  snapshot = capture.get();
                  manager.stokes_system.push_back(std::move(capture));
                });
                this->get_signals().post_advection_solver.connect([this](const SimulatorAccess<2> &, bool temp,
                                                                         unsigned int field, const SolverControl &)
                {
                  if (!temp && this->get_timestep_number()==1 && field==this->introspection().compositional_index_for_name("stress_xy"))
                    loads = prescribed_loads(*this,*this->coupled_newton_operator(),varying);
                });
              }
            this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &)
            {
              if (this->get_timestep_number()!=1) return;
              if (this->uses_coupled_phase_mechanics())
                growing_rows(*this,this->strip_history(),varying);
              else
                mature_rows(*this,*snapshot,loads,this->initial_rate());
            });
            this->get_signals().post_accept_timestep.connect([this](Fields &solution)
            {
              if (this->get_timestep_number()!=1) return;
              auto out = file(*this,"endpoint");
              out << "cell_x,cell_y,x,y,xx,yy,xy,phase_old,phase_new,u,v,p\n";
              const auto &fe = this->get_fe();
              const auto &intro = this->introspection();
              const auto &dg = fe.base_element(intro.base_elements.compositional_fields[0]);
              const auto phase = intro.extractors.compositional_fields[intro.compositional_index_for_name("phase_field")];
              FEValues<2> fv(this->get_mapping(),fe,Quadrature<2>(dg.get_unit_support_points()),update_values);
              Fields relevant(intro.index_sets.system_partitioning,intro.index_sets.system_relevant_partitioning,
                              this->get_mpi_communicator());
              relevant = solution;
              std::vector<double> old_phase(fv.n_quadrature_points), new_phase(fv.n_quadrature_points);
              std::vector<Tensor<1,2>> velocity(fv.n_quadrature_points);
              std::vector<double> pressure(fv.n_quadrature_points);
              std::vector<Index> ids(fe.n_dofs_per_cell());
              for (const auto &cell : this->get_dof_handler().active_cell_iterators())
                if (cell->is_locally_owned())
                  {
                    cell->get_dof_indices(ids);
                    fv.reinit(cell);
                    fv[phase].get_function_values(this->get_old_solution(),old_phase);
                    fv[phase].get_function_values(relevant,new_phase);
                    fv[intro.extractors.velocities].get_function_values(relevant,velocity);
                    fv[intro.extractors.pressure].get_function_values(relevant,pressure);
                    for (unsigned int j=0; j<dg.n_dofs_per_cell(); ++j)
                      {
                        const auto x = this->get_mapping().transform_unit_to_real_cell(cell,dg.unit_support_point(j));
                        out << cell->vertex(0)[0] << ',' << cell->vertex(0)[1] << ',' << x[0] << ',' << x[1];
                        for (unsigned int c=0; c<3; ++c)
                          out << ',' << solution[ids[fe.component_to_system_index(intro.component_indices.compositional_fields[c],j)]];
                        out << ',' << old_phase[j] << ',' << new_phase[j] << ','
                            << velocity[j][0] << ',' << velocity[j][1] << ',' << pressure[j] << '\n';
                      }
                  }
            });
          }
      }
    private:
      double initial_rate() const
      {
        return this->prescribed_slip_speeds().front().value()/speed_factor(varying,0.);
      }
      bool varying = false;
      const Capture *snapshot = nullptr;
      Loads loads;
  };
  // Measure the ordinary stage while its transported parent and physical
  // section rows are live. Only the uniform-law experiment installs this hook.
  void measure_uniform_stage(PhaseFieldFault<2> &material);

  template <int dim>
  class UniformFaultTrial : public PhaseFieldFault<dim>
  {
    public:
      void parse_parameters(ParameterHandler &prm) override
      {
        this->parse_fault_parameters(prm, PhaseFieldFault<dim>::StripInputs::current);
        prm.enter_subsection("Material model");
        prm.enter_subsection("Phase field fault");
        scheduled = prm.get("Resistance law") == "patch kinematics";
        prm.leave_subsection();
        prm.leave_subsection();
      }

      void update() override
      {
        PhaseFieldFault<dim>::update();
        if (scheduled)
          {
            // Test-only two-level input. The current mature API samples its
            // kinematic targets once at setup. Override only those targets in
            // this mutable fixture; accepted slip and rates belong to the trace.
            const double target = this->get_time()-.5*this->get_timestep() > .05 ? .02 : .04;
            PrescribedRate::trial = target;
            if (!this->uses_coupled_phase_mechanics())
              {
                auto &targets = const_cast<std::vector<std::optional<double>>&>(this->prescribed_slip_speeds());
                std::fill(targets.begin(),targets.end(),target);
              }
          }
      }

      void initialize() override
      {
        PhaseFieldFault<dim>::initialize();
        if constexpr (dim==2)
          this->get_signals().post_nonlinear_solver.connect([this](const SolverControl &control)
          {
            if (this->get_timestep()>0. && control.last_check()==SolverControl::success)
              measure_uniform_stage(*this);
          });
      }

    private:
      bool scheduled = false;
  };

  ASPECT_REGISTER_MATERIAL_MODEL(UniformFaultTrial,"uniform fault trial","Measure a homogeneous fault stage before publication.")

  ASPECT_REGISTER_MATERIAL_MODEL(BulkStokesPatch,"bulk Stokes patch","Observe the fixed-state physical bulk rows.")
}
