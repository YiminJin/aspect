"""Private Release relink. The normal executable remains the DG control."""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]/"equation-contracts"))
from link import relink
from observe import observe, assembly, history, replace_once


def transport(text):
    anchor = "std::map<CellId,CellOperator<dim>> cells;"
    text = replace_once(text, anchor, anchor+"""
        const FiniteElement<dim> *element = nullptr;
        double lower = 1.e99, upper = -1.e99, transverse = 0.;""")
    anchor = "auto &row = op.cells[cell->id()];"
    text = replace_once(text, anchor, """op.element = &dg;
              for (const auto &v : u)
                {
                  op.upper = std::max(op.upper,v[0]);
                  op.lower = std::min(op.lower,v[0]);
                  op.transverse = std::max(op.transverse,std::abs(v[1]));
                }
              """+anchor)
    anchor = "      template <typename Value, std::size_t N, int dim>\n      Field<Value> advance("
    text = replace_once(text, anchor, (here/"translate.inc").read_text()+"\n"+anchor)
    anchor = "if (steps == 0)\n          return parent;"
    return replace_once(text, anchor, """if constexpr (dim==2 && (N==1 || N==2 || N==6))
          return translate_box<Value,N>(sim,op,std::move(parent),exterior,start_time,duration);
        """+anchor)


def instrument(transform):
    return lambda text: "#include <fstream>\n"+transform(text)


if __name__ == "__main__":
    sources = {"unit_tests/fixed_fault.cc": None,
               "source/simulator/solver/fault_newton.cc": None,
               "source/material_model/phase_field_fault/cohesive_curve_history.cc": instrument(history),
               "source/simulator/solver/phase_field_fault_assembly.cc": instrument(assembly),
               "source/simulator/solver/growing_fault_step.cc": instrument(observe)}
    if "dg" not in sys.argv:
        sources["source/simulator/solver/dg_transport.cc"] = transport
    if "tight" in sys.argv:
        path = "source/simulator/solver/fault_stage_linear_solver.cc"
        sources[path] = lambda s: replace_once(s, "relative_tolerance = CohesiveFaultSystem::prescribed_row_tolerance;",
                                                "relative_tolerance = 4.e-15;")
    relink(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sources)
