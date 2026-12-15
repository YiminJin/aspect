"""One known rigid translation. Private manufactured extension of the 9D fixture."""
from pathlib import Path
import shutil
import subprocess
import sys
import time

from build import build, history, replace, sdk

root = Path(sys.argv[1]).resolve()
work = root/"moving"

# All translations are in x. The manufactured inlet continues the same
# affine polynomial. Every transverse mode has identical shear stress in x.
phase_transport = """
  template <int dim>
  void translate_phase(const SimulatorAccess<dim> &sim,
                       const unsigned int          field,
                       const double                interval,
                       LinearAlgebra::BlockVector &solution)
  {
    const auto &intro=sim.introspection();
    const auto block=intro.block_indices.compositional_fields[field];
    const auto offset=solution.get_block_indices().block_start(block);
    const auto &fe=sim.get_fe();
    const unsigned int component=intro.component_indices.compositional_fields[field];
    LinearAlgebra::Vector phase(intro.index_sets.system_partitioning[block],sim.get_mpi_communicator());
    std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
    for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(ids);
          const auto index=[&](unsigned int j)
          {
            return ids[fe.component_to_system_index(component,j)]-offset;
          };
          const auto value=[&](unsigned int j)
          {
            return solution.block(block)[index(j)];
          };
          const double shift=1.e-5*interval/(cell->vertex(1)[0]-cell->vertex(0)[0]);
          for (unsigned int j=0;j<9;j+=3)
            {
              AssertThrow(std::abs(value(j)+value(j+2)-2.*value(j+1))<1.e-13,ExcInternalError());
              const double difference=value(j+2)-value(j);
              for (unsigned int i=j;i<j+3;++i)
                phase[index(i)]=value(i)-shift*difference;
            }
        }
    phase.compress(VectorOperation::insert);
    solution.block(block)=phase;
  }

"""


def moving_history(text):
    text=history(text)
    anchor="  template <int dim>\n  void CohesiveCurveHistory<dim>::transport_accepted_to_midpoint("
    text=replace(text,anchor,phase_transport+anchor)
    for target in ("parcel_fields","endpoint_fields"):
        anchor="half_step,"+target+");"
        text=replace(text,anchor,anchor+"\n        translate_phase(simulator,phase_field_index,interval,"+target+");")
    # Old and new fields at the same Eulerian point need not have the same
    # phase. Do not scale a local remainder and then again reconstruct a.
    start=text.index("                  const double discarded = reconstruct_native_strain_and_shear")
    stop=text.index('                  trace <<',start)
    return text[:start]+"""
                  const auto &old = source.cells.at(id)[q];
                  auto &next = incoming[q];
                  AssertThrow(stationary && !compatible && duration==0.,ExcInternalError());
                  const auto &row=source.cells.at(id);
                  const auto &left=row[q%8], &right=row[q%8+56];
                  const double width=fe.quadrature_point(56)[0]-fe.quadrature_point(0)[0];
                  const double dt=simulator.get_timestep()/2.;
                  const double shift=1.e-5*dt/width;
                  AssertThrow(std::abs(u[q][0]-1.e-5)<1.e-12 && std::abs(u[q][1])<1.e-12,
                              ExcMessage("The native departure requires rigid advection."));
                  next.signed_shear=old.signed_shear-shift*(right.signed_shear-left.signed_shear);
                  next.absolute_shear=old.absolute_shear-shift*(right.absolute_shear-left.absolute_shear);
                  AssertThrow((left.stress-right.stress).norm()<1.e-9,ExcInternalError());
                  // Use the native stress part of the sufficient representation.
                  // On this frictionless, bounded-H trajectory stress is invariant
                  // along the material paths. The shifted phase determines Z.
                  const auto d=point_law.degradation(next.phase);
                  AssertThrow(d.locked_fraction()>1.e-6,ExcInternalError());
                  const double Z_shear=(old.stress*curve_plane)/(point_law.G*d.locked_fraction());
                  next.cohesive_strain=d.fraction()*Z_shear*curve_plane;
                  next.stress=old.stress;
""" + text[stop:]


def fixture():
    work.mkdir()
    text=(root/"sims/frozen.cc").read_text()
    i=text.index("          static const auto values")
    j=text.index("          return v;",i)
    text=text[:i]+"""          Tensor<1,dim> v;
          v[0]=1.e-5;
"""+text[j:]
    text=replace(text,"const auto k=layer(cell->center()[1]);","""const auto k=layer(cell->center()[1]);
                const double left=cell->vertex(0)[0],width=cell->vertex(1)[0]-left;
                const auto gradient=[&](const double xi)
                {
                  return 1.-.001*(1.+(left+xi*width)/.015625);
                };""")
    text=replace(text,"=d[3*k+i/3];","=d[3*k+i/3]*gradient(.5*(i%3));")
    text=replace(text,"points[q].cohesive_strain[0][1]=.5*a[j];","""const auto point=material.native_quadrature(cell->id()).point(q);
                    const double r=point[1],taper=gradient(point[0]);
                    const double phase=taper*((1.-r)*(1.-r)*d[3*k]+2.*r*(1.-r)*d[3*k+1]+r*r*d[3*k+2]);
                    const double H=24.*phase*(1.+phase)/((1.-phase)*(1.-phase));
                    points[q].cohesive_strain[0][1]=.5*H*exact[j]/1.e6;""")
    text=replace(text,"=signed_sum[j];","=a[j]*taper;")
    text=replace(text,"=absolute_sum[j];","=2.*std::abs(a[j])*taper;")
    text=replace(text,"solution.block(block)=phase;","""solution.block(block)=phase;
          LinearAlgebra::Vector velocity(intro.index_sets.system_partitioning[0],this->get_mpi_communicator());
          for (const auto &cell:this->get_dof_handler().active_cell_iterators())
            if (cell->is_locally_owned())
              {
                cell->get_dof_indices(ids);
                for (unsigned int i=0;i<ids.size();++i)
                  if (fe.system_to_component_index(i).first==intro.component_indices.velocities[0]
                      && intro.index_sets.system_partitioning[0].is_element(ids[i]))
                    velocity[ids[i]]=1.e-5;
              }
          velocity.compress(VectorOperation::insert);
          solution.block(0)=velocity;""")
    (work/"frozen.cc").write_text(text)
    shutil.copy(root/"sims/simulator.sh",work)
    subprocess.run(["bash",work/"simulator.sh",work,"build"],check=True)


def run(name,ranks):
    case=work/name
    case.mkdir()
    original=root/"sims/compatible/z"
    for file in ("parent.txt","native","fixed"):
        shutil.copy(original/file,case)
    deck=(original/"hold.prm").read_text().replace(str(original.parent/"operator"),str(work/"operator"))
    if name!="first":
        deck=deck.replace("linear solver = direct","linear solver = distributed Krylov")
    (case/"hold.prm").write_text(deck)
    start=time.monotonic()
    with (case/"run.log").open("w") as out:
        subprocess.run(["mpirun","-np",str(ranks),work/"release/aspect-release","hold.prm"],
                       cwd=case,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=240)
    (case/"seconds").write_text(str(time.monotonic()-start))


for action in sys.argv[2:]:
    if action=="plugin":
        fixture()
    elif action=="build":
        build(sdk,root/"bp/final",work/"release",
              "source/material_model/phase_field_fault/cohesive_curve_history.cc",moving_history)
    else:
        run(action,2 if action=="pair" else 1)
