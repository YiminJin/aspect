"""Auxiliary solenoidal initial guess for identical side traces.
One rank, rectangle and Q2/Q1 only. Leave every solver check in place.
"""
from pathlib import Path
import sys

from build import build, replace, sdk
from combine import recover

guess = r"""
    // This is an initial guess. Interior velocity fluctuations, pressures,
    // material trial rates and both reactions still have to be solved.
    AssertThrow(Utilities::MPI::n_mpi_processes(comm)==1,ExcInternalError());
    const auto &fe=sim.get_fe();
    const auto &intro=sim.introspection();
    const auto &support=fe.base_element(intro.base_elements.velocities).get_unit_support_points();
    AssertThrow(support.size()==9,ExcInternalError());
    const unsigned int layers=sim.get_triangulation().n_global_active_cells()/2;
    std::vector<std::array<Index,5>> grid(2*layers+1);
    std::vector<Index> indices(fe.n_dofs_per_cell());
    for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(indices);
          for (unsigned int q=0;q<support.size();++q)
            {
              const auto &node=support[q];
              const unsigned int i=2*(cell->center()[0]>.015625/2)+std::lround(2.*node[0]);
              const unsigned int j=2*static_cast<unsigned int>(cell->center()[1]*layers/.5)
                                   +std::lround(2.*node[1]);
              grid.at(j).at(i)=indices[fe.component_to_system_index(intro.component_indices.velocities[0],q)];
              const auto vertical=indices[fe.component_to_system_index(intro.component_indices.velocities[1],q)];
              if (!fixed.count(vertical))
                fields[vertical]=0.;
            }
        }
    // For a Q2 line the end Q1 moments are (v0+2vm)/6 and
    // (2vm+v1)/6 in reference coordinates. Zeroing one interior
    // midpoint and adding its value to both adjoining vertices leaves
    // every assembled continuous Q1 moment unchanged. The first and last
    // midpoints stay in place to preserve the top and bottom traces.
    std::vector<double> profile(grid.size());
    for (unsigned int j=0;j<grid.size();++j)
      {
        profile[j]=fields[grid[j][0]];
        AssertThrow(profile[j]==fields[grid[j][4]],ExcInternalError());
      }
    for (unsigned int j=3;j+2<grid.size();j+=2)
      {
        profile[j-1]+=profile[j];
        profile[j+1]+=profile[j];
        profile[j]=0.;
      }
    for (unsigned int j=1;j+1<grid.size();++j)
      for (unsigned int i=1;i<4;++i)
        {
          AssertThrow(!fixed.count(grid[j][i]),ExcInternalError());
          fields[grid[j][i]]=profile[j];
        }
    fields.update_ghost_values();
"""


def inject(text):
    anchor="    Evaluation projection;\n    projection.residual = midpoint_vector();"
    text=replace(recover(text),anchor,guess+anchor)
    if variant=="direct-lift":
        # The existing distributed 64-epsilon check already tests every
        # continuity row. Require that same gate for this explicit lift.
        text=replace(text,'if (assemble_continuity_residual(projection.residual, "before") && distributed)',
                     'if (assemble_continuity_residual(projection.residual, "before"))')
    return text


root=Path(sys.argv[1])
variant=sys.argv[2] if len(sys.argv)>2 else "lift"
base=root/(variant+"-base")
base.mkdir()
for path in (root/"bp/final").glob("unity_*_cxx.o"):
    if path.name!="unity_53_cxx.o":
        (base/path.name).symlink_to(path)
obj=root/"combined/unity_18_cxx.o"
(base/obj.name).symlink_to(obj)
build(sdk,base,root/variant,
      "source/simulator/solver/phase_field_fault_assembly.cc",inject)
