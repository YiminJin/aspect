"""Private matched correction replay for the Stage 3 uniform sharp pilot."""
from pathlib import Path
import sys

from link import relink

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"moving-profiles/production"))
from probe import history, assembly, replace_once


def observe(text):
    anchor = "unsigned int directions = 0, prescribed_solves = 0, backtracks = 0;"
    text = replace_once(text, anchor, anchor+"\n"+(here/"watch.inc").read_text())
    anchor = "correction = system.solve_prescribed_rows(*current_evaluation, prescribed);"
    text = replace_once(text, anchor, anchor+"""
          correction.update_ghost_values();
          record_rows("solved",current_evaluation->residual,correction);
          replay(correction);
          observe_action(current_evaluation->jacobian,correction);""")
    anchor = "auto recovered = system.assemble(fields, Mode::endpoint_recovery);"
    return replace_once(text, anchor, anchor+"""
    record_rows("recovered",recovered.residual,fields);""")


if __name__ == "__main__":
    relink(*[Path(arg).resolve() for arg in sys.argv[1:]], {
        "source/material_model/phase_field_fault/cohesive_curve_history.cc": lambda s: "#include <fstream>\n"+history(s),
        "source/simulator/solver/phase_field_fault_assembly.cc": lambda s: "#include <fstream>\n"+assembly(s),
        "source/simulator/solver/growing_fault_step.cc": lambda s: "#include <fstream>\n"+observe(s),
        "unit_tests/fixed_fault.cc": None,
    })
