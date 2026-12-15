"""Rebuild the 4B overlap observer on this source. Capture the constrained
Krylov load before normalization or correction on each owned row."""
from pathlib import Path
import sys
import runpy

here=Path(__file__).resolve().parent
prior=runpy.run_path(str(here.parent/"overnight-4b-to-6/4b/build.py"))
instrument=prior["instrument"]
transport=prior["transport"]
from observe import observe, history, assembly, replace_once
from link import relink


def measure(text):
    anchor="const double scale = load.l2_norm();"
    return replace_once(text,anchor, '''{
      // A physical cell point and its local shape identify the same row
      // independent of global numbering. Export the owned values once.
      const auto rank=std::to_string(Utilities::MPI::this_mpi_process(s.comm));
      std::ofstream keys("keys-"+rank+".txt"), values("load-"+rank+".txt");
      keys<<std::setprecision(17);
      values<<std::setprecision(17);
      for (const auto &[id,cell] : s.cells)
        for (unsigned int j=0; j<cell.indices.size(); ++j)
          keys<<cell.points.front().position<<' '<<j<<' '<<cell.indices[j]<<' '
              <<id.get_coarse_cell_id()<<'\\n';
      for (const auto i : s.owned)
        values<<i<<' '<<(i<s.nv ? 0 : (i<s.phase_begin ? 1 : 2))<<' '<<fixed.count(i)
              <<' '<<residual[i]<<' '<<lift[i]<<' '<<product[i]<<' '<<load[i]<<'\\n';
    }
    '''+anchor)


solver="source/simulator/solver/"
changes={"unit_tests/fixed_fault.cc":None,
         "source/simulator/solver_schemes.cc":None,
         "source/material_model/phase_field_fault/cohesive_curve_history.cc":instrument(history),
         solver+"fault_newton.cc":None,
         solver+"mature_fault_newton.cc":None,
         solver+"growing_fault_step.cc":instrument(observe),
         solver+"phase_field_fault_assembly.cc":instrument(assembly),
         solver+"fault_stage_linear_solver.cc":instrument(measure),
         solver+"dg_transport.cc":transport}
relink(Path("build-handoff/build").resolve(),Path(sys.argv[1]).resolve()/"overlap",changes)
