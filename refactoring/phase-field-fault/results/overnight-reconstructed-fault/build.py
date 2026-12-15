"""Rebuild individual Release unity units in private directories only."""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent/"endpoint-equilibrium"), str(here.parent/"overnight-4b-to-6/4c")]
from instrument import instrument
from probe import build

sdk = Path("build-handoff/build").resolve()


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def history(text):
    # Reuse the same per-leg measurements as 9D. Its native mode is the
    # uncompressed fixed-frame control. Never infer rest from a small speed.
    text = instrument(text)
    text = replace(text, 'std::ofstream trace("legs.txt",std::ios::app);', '''
        const bool compatible = std::ifstream("compatible").good();
        const auto rank = Utilities::MPI::this_mpi_process(comm);
        std::ofstream trace(rank==0 ? "legs.txt" : "legs-"+std::to_string(rank)+".txt",std::ios::app);
        trace << std::setprecision(17);''')
    text = replace(text, "next.stress = old.stress;", """next.stress = old.stress;
                  // Stationary frictionless experiment. Store Z at native sites
                  // and reconstruct both dependent fields on each read.
                  if (compatible)
                    {
                      AssertThrow(stationary && duration==0. && phase[q]==next.phase,
                                  ExcMessage("The Z control requires fixed parcels and frozen phase."));
                      const auto total = old.stress/(2.*point_law.G) + old.cohesive_strain;
                      const auto degradation = point_law.degradation(next.phase);
                      const double shear = 2.*(total*curve_plane);
                      next.cohesive_strain = degradation.fraction()*shear*curve_plane;
                      next.stress = 2.*point_law.G*((total-shear*curve_plane)
                                    + degradation.locked_fraction()*shear*curve_plane);
                    }""")
    # In both private fixed modes DG fields are derived output only.
    text = replace(text, "trial_balance.projection_energy = projection;", """
        if (std::ifstream("native"))
          projection = 0.;
        trial_balance.projection_energy = projection;""")
    return text


if __name__ == "__main__":
    base, out = [Path(p).resolve() for p in sys.argv[1:3]]
    build(sdk, base, out, "source/material_model/phase_field_fault/cohesive_curve_history.cc", history)
