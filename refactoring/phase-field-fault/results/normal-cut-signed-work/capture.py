"""Freeze the Stage 12 native iterate immediately before the original gate."""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
prior = here.parent/"nonuniform-normal-cuts"
sys.path.insert(0,str(prior))
import build_experiment as stage
from build import replace

original = stage.assembly


def capture(source):
    text = original(source)
    text = replace(text, "              PointHistory endpoint_state;", r"""
              if (foot.active && columns.mesh.cuts)
                {
                  static std::ofstream samples("primitive-"+std::to_string(Utilities::MPI::this_mpi_process(comm))+".txt");
                  const auto free=maxwell.response(old,trial.strain_increment,trial.phase,h,slip_plane,0.,
                                                  CohesiveMaxwell::ResponseMode::physical);
                  samples << std::setprecision(17) << k << ' ' << point.position[0] << ' ' << point.position[1]
                          << ' ' << point.area << ' ' << columns.ds[k] << ' ' << h << ' ' << G << ' '
                          << maxwell.m << ' ' << trial.phase << ' ' << columns.age[k];
                  const auto tensor=[&](const Stress &value)
                  {
                    for (unsigned int i=0; i<3; ++i)
                      for (unsigned int j=i; j<3; ++j)
                        samples << ' ' << value[i][j];
                  };
                  tensor(old.stress);
                  tensor(old.cohesive_strain);
                  tensor(trial.strain_increment);
                  tensor(slip_plane);
                  samples << ' ' << free.fraction << ' ' << free.rate << ' ' << response.rate << ' ' << f
                          << ' ' << columns.stage[k].rate << ' ' << columns.load[k] << ' ' << columns.capacity[k]
                          << ' ' << response.stress[0][1] << ' ' << response.slip_strain << ' ' << response.driving
                          << ' ' << old.signed_shear << ' ' << old.absolute_shear << std::endl;
                }
              PointHistory endpoint_state;""")
    return text


def prepare(base,root,units):
    root.mkdir()
    (root/"experiment").mkdir()
    for name in ("base","operator"):
        (root/name).symlink_to((base/name).resolve())
    for unit in units:
        obj = f"unity_{unit}_cxx.o"
        (root/"experiment"/obj).symlink_to((base/"experiment"/obj).resolve())


if __name__=="__main__":
    base,root = [Path(p).resolve() for p in sys.argv[1:]]
    prepare(base,root,[18,22])
    stage.assembly = capture
    stage.build(root,"assembly")
