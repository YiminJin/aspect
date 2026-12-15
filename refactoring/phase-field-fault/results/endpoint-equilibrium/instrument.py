"""Relink a scratch copy. A single-rank native trace on each leg, with two controls."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"equation-contracts"))
from link import relink


def instrument(text):
    # Both controls disable the two advections. Only stationary bypasses
    # replacement of native stress by the sampled DGQ2 stress.
    text = text.replace("namespace aspect::GrowingFault", """
#include <fstream>
#include <iomanip>
namespace aspect::GrowingFault""", 1)
    marker = "const auto phase_boundary = phase_inflow();"
    assert text.count(marker) == 2
    for signature in ("transport_accepted_to_midpoint(", "transport_trial_to_endpoint("):
        i = text.index(signature)
        j = text.index(marker, i)
        text = (text[:i] + text[i:j].replace("half_step", "interval") +
                "const double half_step = std::ifstream(\"fixed\") ? 0. : interval;\n        " + text[j:])
    marker = "double maximum_discarded = 0.;"
    text = text.replace(marker, marker + """
        const bool stationary = std::ifstream("native").good();
        std::ofstream trace("legs.txt",std::ios::app);
        trace << std::setprecision(17);""")
    marker = "auto &incoming = result[id];"
    text = text.replace(marker, marker + """
              FEValues<2> fe(simulator.get_mapping(),simulator.get_fe(),rule,
                             update_values|update_gradients|update_quadrature_points);
              fe.reinit(cell);
              const auto velocity = simulator.introspection().extractors.velocities;
              std::vector<Tensor<1,2>> u(rule.size());
              std::vector<double> div(rule.size());
              fe[velocity].get_function_values(simulator.get_old_solution(),u);
              fe[velocity].get_function_divergences(simulator.get_old_solution(),div);""")
    marker = "maximum_discarded = std::max(maximum_discarded,discarded);"
    assert text.count(marker) == 1
    return text.replace(marker, marker + r"""
                  const auto &old = source.cells.at(id)[q];
                  auto &next = incoming[q];
                  if (stationary)
                    next.stress = old.stress;
                  trace << fe.quadrature_point(q) << ' ' << cell->measure()*rule.weight(q)
                        << ' ' << u[q] << ' ' << div[q] << ' ' << phase[q] << ' ' << next.phase
                        << ' ' << 2.*resolved_increment[0][1] << ' ' << 2.*(donor[2]-local[2]);
                  const auto emit = [&](const auto &p)
                  {
                    trace << ' ' << 2.*p.cohesive_strain[0][1] << ' ' << p.stress[0][1]
                          << ' ' << p.signed_shear << ' ' << p.absolute_shear
                          << ' ' << (p.stress*p.stress)/(4.*point_law.G);
                  };
                  emit(old);
                  emit(next);
                  trace << '\n';""")


if __name__ == "__main__":
    sources = ["unit_tests/fixed_fault.cc", "source/simulator/solver_schemes.cc",
               "source/simulator/solver/fault_newton.cc", "source/simulator/solver/growing_fault_step.cc",
               "source/simulator/solver/mature_fault_newton.cc"]
    edits = dict.fromkeys(sources)
    edits["source/material_model/phase_field_fault/cohesive_curve_history.cc"] = instrument
    relink(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), edits)
