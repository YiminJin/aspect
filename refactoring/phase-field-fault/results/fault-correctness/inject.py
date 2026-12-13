"""Inject bad data in private copies of the Picard plugin and one Release unity object."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

build, out = (Path(p).resolve() for p in sys.argv[1:])
out.mkdir()
src = Path('benchmarks/fixed_fault/picard_section')
(out/'CMakeLists.txt').write_text((src/'CMakeLists.txt').read_text())
probe = (src/'probe.cc').read_text()
probe = probe.replace('const Rheology::FaultTraction f', 'Rheology::FaultTraction f').replace('          if (observer)', '''
          const auto rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
          if (rank+1 == Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD))
            {
              const auto bad = std::numeric_limits<double>::quiet_NaN();
              if (std::getenv("BAD_TRACTION")) f.traction = bad;
              if (std::getenv("BAD_SLOPE")) f.speed_derivative = bad;
              if (std::getenv("BAD_AGE")) f.vertex_age_derivatives[0] = bad;
              if (std::getenv("NO_COMPRESSION")) f.compression_derivative = bad;
            }
          if (observer && !std::getenv("BAD_AGE"))''')
probe = probe.replace('if (arclength==0.)', 'if (arclength==0. || std::getenv("FIX_ALL"))')
probe = probe.replace("return .45;", "return .45+.2*arclength;")
probe = probe.replace('        PhaseFieldFault<dim>::initialize();', '''
        BulkPoint point{};
        point.volume = point.transfer.chi = point.stiffness = 1.;
        point.transfer.foot.first_vertex = 0;
        point.transfer.foot.xi = .5;
        point.driving_shear = 2.;
        for (double resistance : {1., .5, std::numeric_limits<double>::quiet_NaN()})
          {
            std::vector<double> rhs(2), diag(2), upper(1), scale(2);
            point.add_balance(1., {resistance, 0.}, rhs, diag, upper, scale);
            this->get_pcout() << "Center sample force " << rhs[0] << " scale " << scale[0] << std::endl;
          }
        point.driving_shear = 0.;
        point.transfer.reference_speed = 1.;
        for (double density : {1., 0.})
          {
            point.transfer.chi = density;
            std::vector<double> rhs(2), diag(2), upper(1), scale(2);
            point.add_balance(1., {0., 0.}, rhs, diag, upper, scale);
            this->get_pcout() << "Zero load scale " << scale[0] << " diagonal " << diag[0] << std::endl;
          }
        PhaseFieldFault<dim>::initialize();''')
(out/'probe.cc').write_text(probe)
subprocess.run(['cmake', '-S', out, '-B', out/'plugin', f'-DAspect_DIR={build}'], check=True)
subprocess.run(['cmake', '--build', out/'plugin', '-j1'], check=True)

# No production environment variables or visibility changes. Recompile using
# the exact compile command from the existing CMake unity build.
source = Path('source/simulator/solver/fault_stokes_coupling.cc').resolve()
code = source.read_text()
returned = 'auto returned_rates = solve_rates(solution);'
projected = 'FETools::compute_projection_from_quadrature_points(stress_projection,physical,frozen.stress);'
assert returned in code and projected in code
code = code.replace(returned, returned+'''
    if (std::getenv("BAD_RETURN"))
      returned_rates[0] = std::numeric_limits<double>::quiet_NaN();''')
code = code.replace(projected, projected+'''
          if (compare_with_assembly && Utilities::MPI::this_mpi_process(this->get_mpi_communicator())==0)
            {
              if (std::getenv("BAD_STRESS")) frozen.stress[0][0][0] = std::numeric_limits<double>::quiet_NaN();
              if (std::getenv("BAD_NORM")) frozen.stress[0][0][0] = 1.e250;
            }''')
(out/source.name).write_text(code)
entry, = [e for e in json.loads((build/'compile_commands.json').read_text())
          if '/Unity/' in e['file'] and str(source) in Path(e['file']).read_text()]
unity = out/'instrumented.cc'
unity.write_text(Path(entry['file']).read_text().replace(str(source), str(out/source.name)))
obj = out/'instrumented.o'
command = entry['command'].replace(entry['output'], str(obj)).replace(entry['file'], str(unity))
subprocess.run(shlex.split(command), cwd=build, check=True)
link = (build/'CMakeFiles/aspect.exe.release.dir/link.txt').read_text()
link = link.replace(entry['output'], str(obj)).replace(' -o aspect-release ', f' -o {out}/aspect-release ')
link = link.replace('CMakeFiles/aspect.exe.release.dir/link.d', str(out/'link.d'))
assert str(obj) in link and str(out/'aspect-release') in link
subprocess.run(shlex.split(link), cwd=build, check=True)
