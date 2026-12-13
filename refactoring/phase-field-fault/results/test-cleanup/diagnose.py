"""Relink a private copy with observation points only. Requires the Release unity build."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

build, out = map(Path, sys.argv[1:3])
out.mkdir()
changes = {}


def observe(file, anchor, trace, before=False):
    path = Path('source', file).resolve()
    code = changes.get(path, path.read_text())
    assert code.count(anchor)==1, anchor
    changes[path] = code.replace(anchor, trace+anchor if before else anchor+trace)


# The physical Picard residual and its initial normalization are different
# vectors, even on the first assembly.
observe('simulator/solver_schemes.cc', 'const double current_nonlinear_residual = solve_stokes(solution).first;', '''
    if (nonlinear_residual || initial_nonlinear_residual>0.)
      std::cerr << std::setprecision(17) << "bulk norms " << current_nonlinear_residual
                << " " << initial_nonlinear_residual << std::endl;
''')
coupling = 'simulator/solver/fault_stokes_coupling.cc'
observe(coupling, 'auto returned_rates = solve_rates(solution);', '''
    double largest = 0.;
    for (unsigned int j=0;j<trial_rates.size();++j)
      largest = std::max(largest, std::abs(returned_rates[j]-trial_rates[j])/std::max(returned_rates[j],trial_rates[j]));
    std::cerr << "rate change " << largest << std::endl;
''')
observe(coupling, 'const double change = project_interior_response(solution,true);', '''
        std::cerr << "returned projection " << change << std::endl;
''')
section = 'simulator/solver/fault_section_balance.cc'
observe(section, 'const unsigned int n = rates.size();\n\n    for (unsigned int iteration=0;', '''
    if (rates.size()==2 && this->get_timestep_number()==0)
      {
        FEValues<dim> fe(this->get_mapping(),this->get_fe(),QGaussLobatto<dim>(3),
                         update_values | update_quadrature_points);
        std::vector<Tensor<1,dim>> velocity(fe.n_quadrature_points);
        for (const auto &cell:this->get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              fe.reinit(cell);
              fe[this->introspection().extractors.velocities].get_function_values(iterate,velocity);
              for (unsigned int q=0;q<velocity.size();++q)
                std::cerr << "node " << fe.quadrature_point(q) << " " << velocity[q] << std::endl;
            }
        double moments[2]={};
        for (const auto &p:points)
          for (unsigned int i=0;i<2;++i)
            moments[i]+=p.volume*p.transfer.chi*p.driving_shear*(i?p.transfer.foot.xi:1.-p.transfer.foot.xi);
        std::cerr << std::setprecision(17) << "drive " << moments[0] << " " << moments[1] << std::endl;
      }
    ''', before=True)
observe(section, 'if (fraction <= 0.)', '''
        if (n==2)
          std::cerr << "update " << iteration << " " << rates[0] << " " << rates[1] << " "
                    << rhs[0] << " " << rhs[1] << " " << fraction << " " << material.minimum_speed << std::endl;
        ''', before=True)

heat = 'postprocess/heat_flux_map.cc'
observe(heat, 'for (unsigned int i = 0; i<dofs_per_cell; ++i)\n                    {\n                      local_rhs(i) +=', '''
                  if (dim==2)
                    for (const unsigned int face:cell->face_indices())
                      if (cell->at_boundary(face) && cell->face(face)->boundary_id()>=2)
                        {
                          // Sum of the nine Q2 tests restricted to the three nodes
                          // of this wall. The transverse coordinate runs from 0 to 1.
                          const bool top = cell->face(face)->boundary_id()==3;
                          const double h = cell->minimum_vertex_distance();
                          const double z = .5+(top?-1.:1.)*(fe_volume_values.quadrature_point(q)[1]-cell->center()[1])/h;
                          const double test = (1.-z)*(1.-2*z);
                          const double gradient = (top?-1.:1.)*(4*z-3)/h;
                          std::cerr << std::setprecision(17) << "cbf " << simulator_access.get_timestep_number()
                                    << " " << cell->face(face)->boundary_id()
                                    << " " << -diffusion_constant*temperature_gradients[q][1]*gradient*JxW
                                    << " " << -material_prefactor*(temperature_gradients[q]*in.velocity[q])*test*JxW
                                    << " " << -material_prefactor*temperature_time_derivative*test*JxW << std::endl;
                        }
                  ''', before=True)
observe(heat, '// Compute advective heat flux', '''
                    if (dim==3 && boundary_id==4)
                      for (unsigned int q=0;q<n_face_q_points;++q)
                        std::cerr << std::setprecision(17) << "south " << face_in.temperature[q] << " "
                                  << face_in.velocity[q] << " " << fe_face_values.normal_vector(q) << " "
                                  << face_out.densities[q]*face_out.specific_heat[q]*face_in.temperature[q]*fe_face_values.JxW(q)
                                  << std::endl;
                    ''', before=True)

link = (build/'CMakeFiles/aspect.exe.release.dir/link.txt').read_text()
for src, code in changes.items():
    (out/src.name).write_text(code)
    entry, = [e for e in json.loads((build/'compile_commands.json').read_text())
              if '/Unity/' in e['file'] and str(src) in Path(e['file']).read_text()]
    unity = out/Path(entry['file']).name
    unity.write_text(Path(entry['file']).read_text().replace(str(src),str(out/src.name)))
    obj = unity.with_suffix('.o')
    command = entry['command'].replace(entry['output'], str(obj)).replace(entry['file'], str(unity))
    subprocess.run(shlex.split(command), cwd=build, check=True)
    link = link.replace(entry['output'], str(obj))
link = link.replace(' -o aspect-release ', f' -o {out}/aspect-release ')
link = link.replace('CMakeFiles/aspect.exe.release.dir/link.d', str(out/'link.d'))
assert str(out/'aspect-release') in link
subprocess.run(shlex.split(link), cwd=build, check=True)
