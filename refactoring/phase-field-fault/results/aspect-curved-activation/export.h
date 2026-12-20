/* Private observation at the completed section map. No FE input changes. */
if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD)==0)
  {
    std::ofstream inputs("inputs.hex");
    inputs << std::hexfloat << alpha << ' ' << Probe::ell << ' ' << strike << ' ' << normal << '\n';
    for (const auto &axis : lines)
      {
        for (const double x : axis)
          inputs << x << ' ';
        inputs << '\n';
      }
    for (const double x : Probe::joins)
      inputs << x << ' ';
    inputs << '\n';

    // Every span records its owning cell. Each sample retains both
    // reference coordinates, the metric and the normal weight.
    std::ofstream rays("sections.hex");
    std::ofstream points("samples.bin",std::ios::binary);
    rays << std::hexfloat;
    for (const auto &section : sections)
      {
        rays << section.panel.left << ' ' << section.panel.right << ' '
             << section.node << ' ' << section.foot[0] << ' ' << section.ws << ' '
             << section.tangent[0] << ' ' << section.tangent[1] << ' ' << section.curvature << '\n';
        for (const auto &sample : section.samples)
          {
            const auto &span=section.spans[sample.span];
            const double values[]= {double(span.cell),double(sample.span),span.lo,span.hi,
                                    sample.unit[0],sample.unit[1],sample.J,sample.wz
                                   };
            points.write(reinterpret_cast<const char *>(values),sizeof(values));
          }
      }
    AssertThrow(inputs && rays && points,ExcMessage("Incomplete geometry observation."));
  }
