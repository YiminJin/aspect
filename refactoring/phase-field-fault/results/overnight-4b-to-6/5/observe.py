"""Read-only observations at the normal traction publication quadrature."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"4c"))
from probe import build


def observe(text):
    def append(anchor, extra):
        nonlocal text
        assert text.count(anchor) == 1
        text = text.replace(anchor, anchor+extra)

    append("struct FaultStokesCoupling<dim>::RawContact\n  {", """
    std::vector<std::array<double,7>> terms;""")
    append("const double normal_stress = frame.normal*(stress*frame.normal);", """
              contact.terms.push_back({{x[0],x[1],pressure[q],-normal_stress,
                                        stress[0][0],stress[1][1],stress[0][1]}});""")
    append('record_compression_probes(iterate,contact,"accepted");', """
    if (contact_report)
      {
        std::ofstream stream("points-"+std::to_string(this->get_timestep_number())+"-"
                             +std::to_string(Utilities::MPI::this_mpi_process(comm))+".bin",std::ios::binary);
        for (unsigned int i=0; i<samples.size(); ++i)
          {
            const auto &point=samples[i];
            const auto &transfer=point.transfer;
            const auto &terms=contact.terms.at(i);
            const double record[] = {terms[0],terms[1],terms[2],terms[3],terms[4],terms[5],terms[6],
                                     point.raw_compression,point.compression,
                                     point.driving_shear,point.stiffness,point.volume,transfer.chi,
                                     static_cast<double>(transfer.foot.first_vertex),transfer.foot.xi,
                                     transfer.reference_speed,static_cast<double>(point.gradient_trace)};
            stream.write(reinterpret_cast<const char *>(record),sizeof(record));
          }
        AssertThrow(stream.good(),ExcMessage("Cannot capture BP3 samples."));
      }""")
    return "#include <fstream>\n"+text


root = Path(sys.argv[1]).resolve()
build(Path("build-handoff/build").resolve(), root/"final", root/"tensor",
      "source/simulator/solver/fault_stokes_coupling.cc", observe)
