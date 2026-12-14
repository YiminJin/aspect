"""Recompile both callers, Newton control, dispatch and the unit tests."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"equation-contracts"))
from link import relink

sources = ["unit_tests/fixed_fault.cc", "source/simulator/solver_schemes.cc",
           "source/simulator/solver/fault_newton.cc", "source/simulator/solver/growing_fault_step.cc",
           "source/simulator/solver/mature_fault_newton.cc"]
relink(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), dict.fromkeys(sources))
