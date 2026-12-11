        History diagnostic_source;
        if (outgoing)
          {
            diagnostic_source=*trial;
            std::ifstream in(simulator.get_output_directory()+"recovery-"+
                             std::to_string(Utilities::MPI::this_mpi_process(simulator.get_mpi_communicator()))+".bin",std::ios::binary);
            AssertThrow(in.good(),ExcMessage("Missing centered recovery"));
            std::array<double,34> row;
            std::size_t count=0,expected=0;
            for (const auto &[id,points]:trial->cells) expected+=points.size();
            while (in.read(reinterpret_cast<char *>(row.data()),sizeof(row)))
              {
                auto &p=diagnostic_source.cells.at(CellId(static_cast<types::coarse_cell_id>(row[0]),std::vector<std::uint8_t>{})).at(row[1]);
                const auto restore=[&](Stress &v,const unsigned int i)
                {
                  v[0][0]=row[i]; v[1][1]=row[i+1]; v[2][2]=row[i+2]; v[0][1]=row[i+3];
                };
                restore(p.stress,18);
                restore(p.cohesive_strain,22);
                p.signed_shear=row[30];
                p.absolute_shear=row[31];
                ++count;
              }
            AssertThrow(count==expected,ExcMessage("Incomplete centered recovery"));
          }
