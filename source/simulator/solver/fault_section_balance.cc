/*
  This file is part of ASPECT, distributed under the GNU General Public
  License version 2 or later. See the file LICENSE for details.
*/

#include <aspect/simulator/solver/fault_stokes_coupling.h>
#include <aspect/material_model/phase_field_fault.h>
#include <aspect/simulator.h>
#include <aspect/utilities.h>
#include <deal.II/fe/fe_tools.h>
#include <Teuchos_LAPACK.hpp>

namespace aspect
{
  namespace
  {
    bool all_finite(const std::vector<double> &values)
    {
      return std::all_of(values.begin(),values.end(),[](const double value)
      {
        return std::isfinite(value);
      });
    }

    bool finite_balance_response(const MaterialModel::Rheology::FaultTraction &resistance)
    {
      // Only resolved-pressure Newton also differentiates compression.
      return std::isfinite(resistance.traction) && std::isfinite(resistance.speed_derivative) &&
             std::isfinite(resistance.vertex_age_derivatives[0]) && std::isfinite(resistance.vertex_age_derivatives[1]);
    }

    template <typename IsFixed>
    double free_row_norm(const std::vector<double> &residual,
                         const std::vector<double> &scale,
                         const IsFixed             &is_fixed)
    {
      double largest = 0.;
      for (unsigned int j=0; j<residual.size(); ++j)
        if (!is_fixed(j))
          largest = std::max(largest,std::abs(residual[j])/scale[j]);
      return largest;
    }

    // Each Q8 sample contributes to its two adjacent Q1 labels. The no-flux
    // ends of the Helmholtz filter add no boundary term.
    template <int dim>
    void add_filter_matrix(const typename FaultStokesCoupling<dim>::BulkPoint &point,
                           const MaterialFaultTrace<dim>                     &trace,
                           const double                                       length,
                           std::vector<double>                               &diagonal,
                           std::vector<double>                               &upper)
    {
      const auto &foot = point.transfer.foot;
      const unsigned int j = foot.first_vertex;
      const double w = point.volume*point.transfer.chi;
      const auto N = foot.shape_values();
      for (unsigned int i=0; i<2; ++i)
        diagonal[j+i] += w*N[i]*N[i];
      upper[j] += w*N[0]*N[1];
      const auto stiffness = [&](const unsigned int k, const double weight)
      {
        const double ratio = length/trace.segment(k).length;
        const double entry = weight*ratio*ratio;
        diagonal[k] += entry;
        diagonal[k+1] += entry;
        upper[k] -= entry;
      };
      // At a vertex plane the two one-sided derivatives have equal weight.
      using Side = typename FaultStokesCoupling<dim>::BulkPoint::GradientTrace;
      if (point.gradient_trace==Side::left_vertex || point.gradient_trace==Side::right_vertex)
        {
          const unsigned int vertex=j+(point.gradient_trace==Side::right_vertex);
          if (vertex>0) stiffness(vertex-1,.5*w);
          if (vertex+1<diagonal.size()) stiffness(vertex,.5*w);
        }
      else if (point.gradient_trace==Side::segment)
        stiffness(j,w);
    }

    void factor_section_matrix(std::vector<double>       &diagonal,
                               const std::vector<double> &upper)
    {
      for (unsigned int j=0; j<diagonal.size(); ++j)
        {
          AssertThrow(std::isfinite(diagonal[j]) && diagonal[j]>0.,
                      ExcMessage("Unresolved material station in fault section matrix."));
          if (j+1<diagonal.size())
            diagonal[j+1] -= (upper[j]/diagonal[j])*upper[j];
        }
    }

    void solve_factored_section(const std::vector<double> &diagonal,
                                const std::vector<double> &upper,
                                std::vector<double>       &rhs)
    {
      for (unsigned int j=1; j<diagonal.size(); ++j)
        rhs[j] -= (upper[j-1]/diagonal[j-1])*rhs[j-1];
      rhs.back() /= diagonal.back();
      for (unsigned int j=rhs.size()-1; j>0; --j)
        rhs[j-1]=(rhs[j-1]-upper[j-1]*rhs[j])/diagonal[j-1];
    }
  }

  // Age feedback can make the section nonsymmetric or locally weakening.
  // Factor the three bands with adjacent-row pivoting in O(number of vertices).
  template <int dim>
  void FaultStokesCoupling<dim>::RateMatrix::factor()
  {
    const int n = diagonal.size();
    second_upper.resize(n-2);
    pivots.resize(n);
    int info;
    Teuchos::LAPACK<int,double>().GTTRF(n,lower.data(),diagonal.data(),upper.data(),
                                        second_upper.data(),pivots.data(),&info);
    AssertThrow(info == 0 && all_finite(diagonal) && all_finite(upper) && all_finite(lower) && all_finite(second_upper),
                ExcNonlinearSolverNoConvergence());
  }

  template <int dim>
  void FaultStokesCoupling<dim>::RateMatrix::solve(std::vector<double> &rhs) const
  {
    const int n = diagonal.size();
    int info;
    Teuchos::LAPACK<int,double>().GTTRS('N',n,1,lower.data(),diagonal.data(),upper.data(),
                                        second_upper.data(),pivots.data(),rhs.data(),n,&info);
    AssertThrow(info == 0, ExcInternalError());
    AssertThrow(all_finite(rhs), ExcNonlinearSolverNoConvergence());
  }

  // Prescribed and active vertices have zero increments. Their elimination
  // leaves the other right-hand sides intact.
  template <int dim>
  void FaultStokesCoupling<dim>::RateMatrix::fix_correction(const unsigned int vertex)
  {
    diagonal[vertex] = 1.;
    if (vertex > 0)
      lower[vertex-1] = upper[vertex-1] = 0.;
    if (vertex < upper.size())
      lower[vertex] = upper[vertex] = 0.;
  }

  // Solve (M + length² K) p = integral chi N value dA using the same bulk
  // samples as the friction rows. The absent end flux is homogeneous Neumann.
  template <int dim>
  std::vector<double> FaultStokesCoupling<dim>::project_traction(const std::vector<BulkPoint> &points,
                                                                 const double length,
                                                                 const std::function<double(const BulkPoint &)> &value) const
  {
    const auto &trace = material.active_section().trace;
    const unsigned int n = trace.labels().size();
    std::vector<double> diagonal(n), upper(n-1), rhs(n);
    for (const auto &point : points)
      {
        add_filter_matrix(point,trace,length,diagonal,upper);
        const double w = point.volume*point.transfer.chi;
        point.transfer.foot.add_to_vertex_moments(rhs, value(point), w);
      }
    for (auto *row :
         {
           &diagonal,&upper,&rhs
         })
      Utilities::MPI::sum(*row,this->get_mpi_communicator(),*row);
    AssertThrow(all_finite(diagonal) && all_finite(upper),ExcMessage("Nonfinite fault traction projection matrix."));
    factor_section_matrix(diagonal,upper);
    solve_factored_section(diagonal,upper,rhs);
    // A nonfinite filtered contact follows the existing collective rejection
    // and retry path in sample_bulk. Unfiltered outputs must be publishable.
    if (length==0.)
      AssertThrow(all_finite(rhs),ExcMessage("Nonfinite projected fault traction."));
    return rhs;
  }

  template <int dim>
  double FaultStokesCoupling<dim>::BulkPoint::mechanical_shear(const double speed) const
  {
    return driving_shear-stiffness*transfer.chi*(speed-transfer.reference_speed);
  }

  template <int dim>
  void FaultStokesCoupling<dim>::BulkPoint::add_balance(const double speed,
                                                        const MaterialModel::Rheology::FaultTraction &resistance,
                                                        std::vector<double> &rhs,
                                                        std::vector<double> &diagonal,
                                                        std::vector<double> &upper,
                                                        std::vector<double> &scale,
                                                        std::vector<double> *lower) const
  {
    const auto j=transfer.foot.first_vertex;
    const auto N = transfer.foot.shape_values();
    // One chi enters local slip stress, another enters the virtual-work measure.
    const double slip_stiffness=stiffness*transfer.chi;
    transfer.add_load(volume*(mechanical_shear(speed)-resistance.traction),rhs);
    transfer.add_load(volume*std::max(std::abs(driving_shear),std::abs(resistance.traction)),scale);
    const double weight = volume*transfer.chi;
    const double tangent = weight*(slip_stiffness+resistance.speed_derivative);
    const auto &age = resistance.vertex_age_derivatives;
    for (unsigned int i=0; i<2; ++i)
      diagonal[j+i] += N[i]*(tangent*N[i]+weight*age[i]);
    upper[j] += N[0]*(tangent*N[1]+weight*age[1]);
    if (lower != nullptr)
      (*lower)[j] += N[1]*(tangent*N[0]+weight*age[0]);
    else
      AssertThrow(age[0] == 0. && age[1] == 0., ExcMessage("The vertex age tangent requires both off-diagonal bands."));
  }

  template <int dim>
  FaultStokesCoupling<dim>::SectionBalance::SectionBalance(const unsigned int vertices)
    : residual(vertices), scale(vertices)
  {
    AssertThrow(vertices>=2,ExcMessage("A mature fault section needs at least two vertices."));
    tangent.diagonal.resize(vertices);
    tangent.upper.resize(vertices-1);
    tangent.lower.resize(vertices-1);
  }

  template <int dim>
  std::optional<MaterialModel::Rheology::FaultTraction>
  FaultStokesCoupling<dim>::SectionBalance::add_point(const BulkPoint                               &point,
                                                      const std::vector<double>                     &rates,
                                                      const MaterialModel::Rheology::FaultResistance &law,
                                                      const double                                   half_duration)
  {
    const auto &foot = point.transfer.foot;
    const auto j = foot.first_vertex;
    AssertDimension(rates.size(),residual.size());
    AssertIndexRange(j+1,rates.size());
    if (!point.has_valid_weight())
      {
        valid_weights = false;
        return std::nullopt;
      }
    const double speed = point.transfer.rate(rates);
    if (!std::isfinite(speed))
      {
        valid_samples = false;
        return std::nullopt;
      }
    const std::array<double,2> vertex_rates = {{rates[j],rates[j+1]}};
    const auto resistance = law.at_midpoint(foot,speed,vertex_rates,half_duration,point.compression);
    if (!finite_balance_response(resistance))
      {
        valid_samples = false;
        return std::nullopt;
      }
    point.add_balance(speed,resistance,residual,tangent.diagonal,tangent.upper,scale,&tangent.lower);
    return resistance;
  }

  template <int dim>
  void FaultStokesCoupling<dim>::SectionBalance::sum(const MPI_Comm comm, const std::vector<BulkPoint> &points)
  {
    const unsigned int local[] = {valid_weights,valid_samples};
    unsigned int global[2];
    Utilities::MPI::min(local,comm,global);
    AssertThrow(global[0],ExcMessage("Invalid fault section quadrature weight."));
    AssertThrow(global[1],ExcMessage("Nonfinite fault section sample or resistance derivative."));
    for (auto *band :
         {
           &residual,&tangent.diagonal,&tangent.upper,&tangent.lower,&scale
         })
      Utilities::MPI::sum(*band,comm,*band);
    unsigned int unscaled = numbers::invalid_unsigned_int;
    for (unsigned int j=0; j<scale.size(); ++j)
      {
        AssertThrow(std::isfinite(residual[j]) && std::isfinite(scale[j]) && std::isfinite(tangent.diagonal[j]) &&
                    (j==tangent.upper.size() || (std::isfinite(tangent.upper[j]) && std::isfinite(tangent.lower[j]))),
                    ExcMessage("Nonfinite fault force balance at material vertex "+std::to_string(j)+"."));
        if (scale[j]==0. && unscaled==numbers::invalid_unsigned_int)
          unscaled = j;
      }

    // With nonnegative weights a positive S already proves participation.
    // The replicated scales put every rank on the same exceptional path.
    // M_i = integral chi N_i dA (m) measures support, not matrix rank.
    if (unscaled==numbers::invalid_unsigned_int)
      return;
    std::vector<double> support(scale.size());
    for (const auto &point : points)
      point.transfer.add_load(point.volume,support);
    Utilities::MPI::sum(support,comm,support);
    const double measure = support[unscaled];
    AssertThrow(std::isfinite(measure),ExcMessage("Nonfinite fault section participation measure."));
    std::ostringstream message;
    message << std::setprecision(17) << "Fault section at material vertex " << unscaled
            << (measure==0. ? " has no resolved bulk support." :
                " has bulk support but zero force scale. Relative error is undefined.")
            << " M=" << measure << " m, R=" << residual[unscaled] << " Pa m, S=" << scale[unscaled] << " Pa m.";
    AssertThrow(false,ExcMessage(message.str()));
  }

  template <int dim>
  typename FaultStokesCoupling<dim>::SectionLinearization
  FaultStokesCoupling<dim>::linearize_section_balance(const LinearAlgebra::BlockVector &iterate,
                                                      const std::vector<double>        &rates) const
  {
    AssertThrow(!material.interior_seed,ExcMessage("Coupled Newton requires a boundary-spanning mature fault."));
    const auto &trace = material.active_section().trace;
    const unsigned int n = trace.labels().size();
    AssertDimension(rates.size(),n);
    const bool admissible = std::all_of(rates.begin(),rates.end(),[this](const double rate)
    {
      return std::isfinite(rate) && rate>=material.minimum_speed;
    });
    AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(admissible),this->get_mpi_communicator()),
                ExcMessage("Invalid mature fault Newton trial rate or rate below the admissible minimum."));

    SectionLinearization system(*this,n);
    const double half_duration = .5*this->get_timestep();
    const bool resolved_pressure = !material.normal_stress.uses_adiabat();
    const bool filtered = resolved_pressure && material.normal_filter_length>0.;
    if (filtered)
      {
        system.filter_diagonal.resize(n);
        system.filter_upper.resize(n-1);
        system.friction_mass_diagonal.resize(n);
        system.friction_mass_upper.resize(n-1);
      }

    // Sample the actual section residual once. Keep the Q8 indices to evaluate
    // the velocity/pressure test and trial functions at exactly those points.
    std::vector<SampledCell> support;
    const auto points = sample_bulk(iterate,&support);
    const auto &intro = this->introspection();
    const auto &fe = this->get_fe();
    FEValues<dim> section_fe(this->get_mapping(),fe,section_rule,update_values | update_gradients);
    FEValues<dim> stokes_fe(this->get_mapping(),fe,intro.quadratures.velocities,update_gradients | update_JxW_values);
    const auto &vel = intro.extractors.velocities;
    const auto &p = intro.extractors.pressure;

    // A slip direction first creates Q8 stress samples, then DGQ2 coefficients,
    // then Q3 values seen by FaultStressLoad. Compose the same two maps here;
    // the Stokes quadrature is independent of the section quadrature.
    const auto &dg = stress_element();
    FullMatrix<double> basis(stokes_fe.n_quadrature_points,dg.n_dofs_per_cell());
    FETools::compute_interpolation_to_quadrature_points_matrix(dg,intro.quadratures.velocities,basis);
    FullMatrix<double> projected_at_stokes(stokes_fe.n_quadrature_points,section_rule.size());
    basis.mmult(projected_at_stokes,stress_projection);

    std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
    unsigned int first = 0;
    bool has_compression_slope = true;
    for (const auto &sampled : support)
      {
        const auto &cell = sampled.cell;
        auto &block = system.cells.emplace_back();
        const unsigned int count = sampled.quadrature_indices.size();
        for (unsigned int k=0; k<count; ++k)
          {
            const auto vertex = points[first+k].transfer.foot.first_vertex;
            block.vertices.push_back(vertex);
            block.vertices.push_back(vertex+1);
          }
        std::sort(block.vertices.begin(),block.vertices.end());
        block.vertices.erase(std::unique(block.vertices.begin(),block.vertices.end()),block.vertices.end());
        cell->get_dof_indices(indices);
        for (const auto &dof : intro.stokes_dof_info)
          block.dofs.push_back(indices[dof.local_dof_index]);
        const auto nr = block.vertices.size();
        const auto nd = block.dofs.size();
        block.shear.reinit(nr,nd);
        block.load.reinit(nr,nd);
        if (resolved_pressure)
          block.normal.reinit(nr,nd);
        // Quadrature samples of the projected stress produced by a unit speed
        // at each supported vertex. Its negative acts on the bulk RHS.
        std::vector<std::vector<Stress>> negative_slip_stress(nr,std::vector<Stress>(stokes_fe.n_quadrature_points));
        section_fe.reinit(cell);
        stokes_fe.reinit(cell);
        for (unsigned int k=0; k<count; ++k)
          {
            const auto &point = points[first+k];
            const auto q = sampled.quadrature_indices[k];
            const auto &foot = point.transfer.foot;
            const auto j = foot.first_vertex;
            const auto resistance = system.balance.add_point(point,rates,*material.friction,half_duration);
            if (!resistance)
              continue;
            const double mu = resistance->compression_derivative;
            if (resolved_pressure && !std::isfinite(mu))
              {
                has_compression_slope = false;
                continue;
              }

            const auto &normal = trace.segment(j).normal;
            const auto slip_plane = material.active_section().profile.slip_plane(j);
            const MaterialModel::Rheology::FaultMaxwellStress maxwell
            {
              point.stiffness
            };
            const double w = point.volume*point.transfer.chi;
            const auto N = foot.shape_values();
            if (filtered)
              {
                add_filter_matrix(point,trace,material.normal_filter_length,system.filter_diagonal,system.filter_upper);
                for (unsigned int l=0; l<2; ++l)
                  system.friction_mass_diagonal[j+l] += w*mu*N[l]*N[l];
                system.friction_mass_upper[j] += w*mu*N[0]*N[1];
              }
            const unsigned int left = std::lower_bound(block.vertices.begin(),block.vertices.end(),j)-block.vertices.begin();
            for (unsigned int i=0; i<nd; ++i)
              {
                const auto local = intro.stokes_dof_info[i].local_dof_index;
                const auto strain = Utilities::Tensors::consistent_deviator(section_fe[vel].symmetric_gradient(local,q));
                const Stress delta_stress = maxwell.trial_stress(Stress(), strain);
                const double delta_shear = maxwell.resolved_shear(delta_stress, slip_plane);
                const double delta_compression = section_fe[p].value(local,q) - normal*(delta_stress*normal);
                for (unsigned int l=0; l<2; ++l)
                  {
                    block.shear(left+l,i) += w*N[l]*delta_shear;
                    if (resolved_pressure)
                      block.normal(left+l,i) += w*N[l]*(filtered ? 1. : mu)*delta_compression;
                  }
              }
            for (unsigned int l=0; l<2; ++l)
              {
                const auto slip_derivative = maxwell.stress_variation(Stress(), 1., slip_plane, point.transfer.chi*N[l]);
                for (unsigned int s=0; s<stokes_fe.n_quadrature_points; ++s)
                  negative_slip_stress[left+l][s] -= projected_at_stokes(s,q) * slip_derivative;
              }
          }
        for (unsigned int l=0; l<nr; ++l)
          for (unsigned int i=0; i<nd; ++i)
            for (unsigned int s=0; s<stokes_fe.n_quadrature_points; ++s)
              block.load(l,i) += stokes_fe.JxW(s)*(negative_slip_stress[l][s]*
                                                   stokes_fe[vel].symmetric_gradient(intro.stokes_dof_info[i].local_dof_index,s));
        first += count;
      }
    AssertDimension(first,points.size());
    const auto comm = this->get_mpi_communicator();
    AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(has_compression_slope),comm),
                ExcMessage("Resolved-pressure Newton requires the fault law's derivative with respect to compression."));
    system.balance.sum(comm,points);
    if (filtered)
      {
        for (auto *band :
             {
               &system.filter_diagonal,&system.filter_upper,&system.friction_mass_diagonal,&system.friction_mass_upper
             })
          {
            Utilities::MPI::sum(*band,comm,*band);
            AssertThrow(all_finite(*band),ExcMessage("Nonfinite fault compression filter band."));
          }
        factor_section_matrix(system.filter_diagonal,system.filter_upper);
      }

    // At the lower rate bound the virtual sliding direction is nonnegative.
    // Negative driving is balanced by a bound reaction; positive driving
    // releases this vertex at the next Newton linearization.
    system.active.resize(n);
    system.free_rates = system.balance.tangent;
    for (unsigned int j=0; j<n; ++j)
      {
        system.active[j] = rates[j]==material.minimum_speed && system.balance.residual[j]<=0.;
        if (system.rate_correction_is_fixed(j))
          system.free_rates.fix_correction(j);
      }
    system.free_rates.factor();
    return system;
  }

  template <int dim>
  bool FaultStokesCoupling<dim>::SectionLinearization::rate_correction_is_fixed(const unsigned int vertex) const
  {
    return coupling.material.prescribed_slip_speeds()[vertex].has_value() || active[vertex];
  }

  template <int dim>
  double FaultStokesCoupling<dim>::SectionLinearization::norm() const
  {
    return free_row_norm(balance.residual,balance.scale,[this](const unsigned int j)
    {
      return rate_correction_is_fixed(j);
    });
  }

  template <int dim>
  std::vector<double>
  FaultStokesCoupling<dim>::SectionBalance::rate_tangent(const std::vector<double> &direction) const
  {
    AssertDimension(direction.size(),tangent.diagonal.size());
    std::vector<double> row(direction.size());
    for (unsigned int j=0; j<row.size(); ++j)
      {
        row[j] += tangent.diagonal[j]*direction[j];
        if (j+1<row.size())
          {
            row[j] += tangent.upper[j]*direction[j+1];
            row[j+1] += tangent.lower[j]*direction[j];
          }
      }
    return row;
  }

  template <int dim>
  std::vector<double>
  FaultStokesCoupling<dim>::SectionLinearization::solve_rates(std::vector<double> rhs) const
  {
    AssertDimension(rhs.size(),balance.residual.size());
    AssertThrow(all_finite(rhs),ExcNonlinearSolverNoConvergence());
    for (unsigned int j=0; j<rhs.size(); ++j)
      if (rate_correction_is_fixed(j))
        rhs[j]=0.;
    free_rates.solve(rhs);
    return rhs;
  }

  template <int dim>
  std::vector<double>
  FaultStokesCoupling<dim>::SectionLinearization::bulk_to_fault(const LinearAlgebra::BlockVector &direction) const
  {
    std::vector<double> row(balance.residual.size()), normal(balance.residual.size());
    for (const auto &block : cells)
      for (unsigned int i=0; i<block.dofs.size(); ++i)
        {
          const double value = direction[block.dofs[i]];
          for (unsigned int j=0; j<block.vertices.size(); ++j)
            {
              row[block.vertices[j]] += block.shear(j,i)*value;
              if (!block.normal.empty())
                normal[block.vertices[j]] += block.normal(j,i)*value;
            }
        }
    const auto comm = coupling.get_mpi_communicator();
    Utilities::MPI::sum(row,comm,row);
    if (!coupling.material.normal_stress.uses_adiabat())
      {
        Utilities::MPI::sum(normal,comm,normal);
        if (filter_diagonal.empty())
          for (unsigned int j=0; j<row.size(); ++j)
            row[j] -= normal[j];
        else
          {
            // G = shear - M_mu (M + ell² K)^(-1) normal. The friction
            // coefficient mu is evaluated at each Q8 point before assembly.
            solve_factored_section(filter_diagonal,filter_upper,normal);
            for (unsigned int j=0; j<row.size(); ++j)
              {
                row[j] -= friction_mass_diagonal[j]*normal[j];
                if (j+1<row.size())
                  {
                    row[j] -= friction_mass_upper[j]*normal[j+1];
                    row[j+1] -= friction_mass_upper[j]*normal[j];
                  }
              }
          }
      }
    return row;
  }

  template <int dim>
  void FaultStokesCoupling<dim>::SectionLinearization::add_slip_rhs(const std::vector<double> &direction,
                                                                    LinearAlgebra::BlockVector &rhs) const
  {
    AssertDimension(direction.size(),balance.residual.size());
    for (const auto &block : cells)
      {
        Vector<double> load(block.dofs.size());
        for (unsigned int j=0; j<block.vertices.size(); ++j)
          {
            const double rate = direction[block.vertices[j]];
            for (unsigned int i=0; i<block.dofs.size(); ++i)
              load[i] += block.load(j,i)*rate;
          }
        coupling.get_current_constraints().distribute_local_to_global(load,block.dofs,rhs);
      }
    rhs.compress(VectorOperation::add);
  }

  template <int dim>
  std::vector<double> FaultStokesCoupling<dim>::solve_rates(const LinearAlgebra::BlockVector &iterate) const
  {
    const auto points = sample_bulk(iterate);
    const double half_duration = .5*this->get_timestep();
    auto rates = initial_rates();
    const auto &prescribed = material.prescribed_slip_speeds();
    const unsigned int n = rates.size();

    for (unsigned int iteration=0; iteration<100; ++iteration)
      {
        SectionBalance balance(n);
        for (const auto &point : points)
          balance.add_point(point,rates,*material.friction,half_duration);
        balance.sum(this->get_mpi_communicator(),points);

        const auto fixed = [&](const unsigned int j)
        {
          return prescribed[j].has_value();
        };
        if (free_row_norm(balance.residual,balance.scale,fixed) <= 64.*std::numeric_limits<double>::epsilon())
          return rates;

        // At prescribed rates the original signed imbalance is the reaction.
        auto &matrix = balance.tangent;
        auto &rhs = balance.residual;
        for (unsigned int j=0; j<n; ++j)
          if (fixed(j))
            {
              matrix.fix_correction(j);
              rhs[j] = 0.;
            }
        matrix.factor();
        matrix.solve(rhs);

        double fraction = 1.;
        for (unsigned int j=0; j<n; ++j)
          if (rates[j]+rhs[j] < material.minimum_speed)
            fraction = std::min(fraction,.9*(rates[j]-material.minimum_speed)/(-rhs[j]));
        if (fraction <= 0.)
          {
            this->get_pcout() << "Fault section Newton correction reached the minimum admissible speed." << std::endl;
            throw ExcNonlinearSolverNoConvergence();
          }
        for (unsigned int j=0; j<n; ++j)
          rates[j] += fraction*rhs[j];
        AssertThrow(all_finite(rates),ExcNonlinearSolverNoConvergence());
      }
    this->get_pcout() << "Fault Q1 section balance did not converge in 100 iterations." << std::endl;
    throw ExcNonlinearSolverNoConvergence();
  }

#define INSTANTIATE(dim) \
  template class FaultStokesCoupling<dim>::SectionBalance; \
  template class FaultStokesCoupling<dim>::RateMatrix; \
  template double FaultStokesCoupling<dim>::BulkPoint::mechanical_shear(double) const; \
  template class FaultStokesCoupling<dim>::SectionLinearization; \
  template void FaultStokesCoupling<dim>::BulkPoint::add_balance(double, const MaterialModel::Rheology::FaultTraction &, \
                                                                 std::vector<double> &, std::vector<double> &, std::vector<double> &, std::vector<double> &, std::vector<double> *) const; \
  template std::vector<double> FaultStokesCoupling<dim>::project_traction(const std::vector<BulkPoint> &, double, \
                                                                          const std::function<double(const BulkPoint &)> &) const; \
  template FaultStokesCoupling<dim>::SectionLinearization FaultStokesCoupling<dim>::linearize_section_balance( \
      const LinearAlgebra::BlockVector &, const std::vector<double> &) const; \
  template std::vector<double> FaultStokesCoupling<dim>::solve_rates(const LinearAlgebra::BlockVector &) const;
  ASPECT_INSTANTIATE(INSTANTIATE)
#undef INSTANTIATE
}
