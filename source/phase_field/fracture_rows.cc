/* This file is part of ASPECT, distributed under the GNU GPL v2 or later. */
#include <aspect/phase_field/fracture_rows.h>
#include <deal.II/fe/fe_values.h>

namespace aspect::PhaseField
{
  void FractureRows::require_supported_geometry(const CrackGeometry &law)
  {
    // These configured geometries are quadratic, so their local Hessian is
    // constant. A non-polynomial geometry needs state-dependent cell rows.
    AssertThrow(&law == &CrackGeometry::select("AT1") ||
                &law == &CrackGeometry::select("CZM") ||
                &law == &CrackGeometry::select("AT2"),
                ExcMessage("DG fracture rows require a quadratic crack geometry."));
  }

  FractureRows::FractureRows(const SimulatorAccess<2> &sim, const unsigned int composition)
    : FractureRows(sim, composition, sim.get_parameters().surface_energy_model)
  {}

  FractureRows::FractureRows(const SimulatorAccess<2> &sim,
                             const unsigned int        composition,
                             const SurfaceEnergyModel &model)
  {
    const auto &law = model.geometry;
    require_supported_geometry(law);
    initial_slope = law.first_derivative(0.);
    const double curvature = law.second_derivative(0.);
    const double gradient_coefficient = 2. * model.length_scale * model.length_scale;

    const auto &system = sim.get_fe();
    const auto component = sim.introspection().component_indices.compositional_fields[composition];
    const auto block = sim.introspection().block_indices.compositional_fields[composition];
    const auto block_start = sim.get_solution().get_block_indices().block_start(block);
    const auto &element = system.base_element(system.component_to_base_index(component).first);

    const QGauss<2> volume_rule(5);
    const QGauss<1> face_rule(5);
    const auto flags = update_values | update_gradients;
    FEValues<2> volume(sim.get_mapping(), element, volume_rule, flags | update_JxW_values);
    const auto face_flags = flags | update_JxW_values | update_normal_vectors | update_quadrature_points;
    FEFaceValues<2> face(sim.get_mapping(),element,face_rule,face_flags);
    FESubfaceValues<2> subface(sim.get_mapping(),element,face_rule,face_flags);
    const auto phase_block_indices = [&](const auto &cell)
    {
      std::vector<Index> global(system.n_dofs_per_cell()), indices(element.n_dofs_per_cell());
      cell->get_dof_indices(global);
      for (unsigned int i=0; i<indices.size(); ++i)
        indices[i] = global[system.component_to_system_index(component,i)] - block_start;
      return indices;
    };

    for (const auto &cell : sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto rows = phase_block_indices(cell);
          volume.reinit(Triangulation<2>::cell_iterator(cell));
          for (unsigned int q=0; q<volume_rule.size(); ++q)
            for (unsigned int i=0; i<rows.size(); ++i)
              {
                mass[rows[i]] += volume.JxW(q) * volume.shape_value(i,q);
                for (unsigned int j=0; j<rows.size(); ++j)
                  stiffness[ {rows[i],rows[j]}] += volume.JxW(q) * gradient_coefficient
                                                   * (volume.shape_grad(i,q) * volume.shape_grad(j,q));
              }

          if (curvature != 0.)
            for (unsigned int i=0; i<rows.size(); ++i)
              for (unsigned int j=0; j<rows.size(); ++j)
                {
                  double integral = 0.;
                  for (unsigned int q=0; q<volume_rule.size(); ++q)
                    integral += volume.JxW(q) * volume.shape_value(i,q) * volume.shape_value(j,q);
                  density_tangent[ {rows[i], rows[j]}] = curvature * integral;
                }

          // Each rank assembles test rows only for its owned cells. Integrate
          // the two traces on the same physical interval, including when it is
          // just one half of the current face. The neighbor builds its test rows
          // with the opposite outward normal. Exterior faces have natural flux.
          const auto add_face_rows = [&](const FEFaceValuesBase<2> &trace,
                                         const auto                &neighbor,
                                         const unsigned int         face_no,
                                         const double               piece_length)
          {
            std::vector<Point<2>> neighbor_points;
            for (const auto &point : trace.get_quadrature_points())
              neighbor_points.push_back(sim.get_mapping().transform_real_to_unit_cell(neighbor,point));
            FEValues<2> neighbor_values(sim.get_mapping(),element,Quadrature<2>(neighbor_points),flags);
            neighbor_values.reinit(Triangulation<2>::cell_iterator(neighbor));
            const auto neighbor_columns = phase_block_indices(neighbor);
            // Limit the penalty length by the smaller of the two normal
            // cell heights, including for rectangular cells. The areas below
            // are the portions subtended by this common physical face piece.
            const double cell_area = cell->measure() * (piece_length/cell->face(face_no)->measure());
            const double neighbor_area = neighbor->measure() *
                                         (piece_length/neighbor->face(cell->neighbor_face_no(face_no))->measure());
            const double penalty = sim.get_parameters().phase_discontinuous_penalty * std::pow(element.degree+1,2)
                                   * gradient_coefficient * piece_length
                                   / std::min(cell_area,neighbor_area);
            for (unsigned int q=0; q<face_rule.size(); ++q)
              for (unsigned int i=0; i<rows.size(); ++i)
                {
                  const double test = trace.shape_value(i,q);
                  const double average_test_flux = .5 * gradient_coefficient
                                                   * (trace.normal_vector(q) * trace.shape_grad(i,q));
                  for (unsigned int j=0; j<rows.size(); ++j)
                    {
                      // The trial jump is the interior trace minus the exterior trace.
                      const double interior_jump = trace.shape_value(j,q);
                      const double exterior_jump = -neighbor_values.shape_value(j,q);
                      stiffness[ {rows[i],rows[j]}] += trace.JxW(q) *
                                                       ((penalty*test - average_test_flux)*interior_jump
                                                        - .5*gradient_coefficient*test*(trace.normal_vector(q)*trace.shape_grad(j,q)));
                      stiffness[ {rows[i],neighbor_columns[j]}] += trace.JxW(q) *
                                                                   ((penalty*test - average_test_flux)*exterior_jump
                                                                    - .5*gradient_coefficient*test*(trace.normal_vector(q)*neighbor_values.shape_grad(j,q)));
                    }
                }
          };

          for (const auto f : cell->face_indices())
            if (!cell->at_boundary(f))
              {
                const auto neighbor = cell->neighbor(f);
                if (neighbor->is_active())
                  {
                    // Equal levels, or this is the fine side of a hanging face.
                    face.reinit(Triangulation<2>::cell_iterator(cell),f);
                    add_face_rows(face,neighbor,f,cell->face(f)->measure());
                  }
                else
                  for (unsigned int s=0; s<cell->face(f)->n_children(); ++s)
                    {
                      subface.reinit(Triangulation<2>::cell_iterator(cell),f,s);
                      add_face_rows(subface,cell->neighbor_child_on_subface(f,s),f,
                                    cell->face(f)->child(s)->measure());
                    }
              }
        }
  }
}

namespace aspect::PhaseField
{
  CartesianAT1::CartesianAT1(const std::array<std::vector<double>,2> &lines,
                             const SurfaceEnergyModel                &model,
                             const double                             penalty)
    : nx(lines[0].size()-1), ny(lines[1].size()-1), interior(9*nx*ny), stiffness(interior.size())
  {
    AssertThrow(model.geometry.name()=="AT1" && penalty>0,
                ExcMessage("The Cartesian obstacle requires AT1 and a positive DG penalty."));
    const long double width=(lines[0].back()-lines[0].front())/nx;
    for (const auto &axis : lines)
      for (unsigned int i=1; i<axis.size(); ++i)
        AssertThrow(std::abs((axis[i]-axis[i-1])/width-1)<1.e-12,
                    ExcMessage("The Cartesian obstacle requires uniform square cells."));
    const long double ell=model.length_scale;
    const long double density=model.fracture_energy/(model.geometry.normalization()*ell);
    mass=density*width*width/9;
    tolerance=1.e-10L*width/3;

    // Exact tensor products avoid subtracting nearly equal rounded face
    // loads after multiplication by the penalty. M/30 and K/3 are the
    // one-dimensional mass and gradient matrices on the unit interval.
    constexpr int M[3][3]= {{6,3,1},{3,4,3},{1,3,6}};
    constexpr int K[3][3]= {{4,-2,-2},{-2,4,-2},{-2,-2,4}};
    constexpr int jump[]= {0,0,1,-1,0,0}, average[]= {0,-1,1,-1,1,0};
    const auto factor=2*density*ell*ell;
    for (unsigned int y=0; y<ny; ++y)
      for (unsigned int x=0; x<nx; ++x)
        {
          const unsigned int first=9*(y*nx+x);
          for (unsigned int i=0; i<9; ++i)
            {
              interior[first+i]=(x>0 || i%3>0) && (x+1<nx || i%3<2) &&
                                (y>0 || i/3>0) && (y+1<ny || i/3<2);
              for (unsigned int j=0; j<9; ++j)
                stiffness[first+i][first+j]+=factor*(K[i/3][j/3]*M[i%3][j%3]+M[i/3][j/3]*K[i%3][j%3])/90;
            }
          for (const bool vertical : {true,false})
            if (vertical ? x+1<nx : y+1<ny)
              {
                const auto trace=[&](unsigned int normal,unsigned int tangent)
                {
                  return first+9*(normal/3)*(vertical ? 1 : nx)+(vertical ? normal%3+3*tangent : 3*(normal%3)+tangent);
                };
                for (unsigned int i=1; i<=4; ++i)
                  for (unsigned int j=1; j<=4; ++j)
                    {
                      const long double face=9*penalty*jump[i]*jump[j]-jump[i]*average[j]-average[i]*jump[j];
                      if (face!=0)
                        for (unsigned int a=0; a<3; ++a)
                          for (unsigned int b=0; b<3; ++b)
                            stiffness[trace(i,a)][trace(j,b)]+=factor*face*M[a][b]/30;
                    }
              }
        }
  }

  CartesianAT1::Values CartesianAT1::variation(const Values &phase) const
  {
    Values rows(phase.size(),mass);
    for (unsigned int i=0; i<phase.size(); ++i)
      for (const auto &[j,k] : stiffness[i])
        rows[i]+=k*phase[j];
    return rows;
  }
}
