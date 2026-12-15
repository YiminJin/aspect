"""One-unit relinks for diagnostic serial load and independent cell assembly."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

from build import sdk, replace

work=Path(sys.argv[1])
base=work/"overlap"
variant=sys.argv[2]
out=work/variant
out.mkdir(exist_ok=True)
assert not any(out.iterdir())


def element_rows(text):
    begin=text.index("  void CohesiveFaultSystem::assemble_bulk_response(")
    end=text.index("    fracture.add_residual_and_tangent",begin)
    before,text,after=text[:begin],text[begin:end],text[end:]
    # Sum cell terms before a single scatter. The pressure-only control
    # retains the original velocity assembly to isolate the two blocks.
    anchor="    const auto &parent = material.history();"
    text=replace(text,anchor,anchor+"""
    const bool momentum = !std::ifstream("pressure-only");""")
    anchor="      std::vector<double> slip_load(size), slip_test(size);"
    text=replace(text,anchor,anchor+"""
      std::map<Index,double> cell_load;
      const auto value = [&](const Index row) -> double &
      {
        if (row >= phase_begin || (row < nv && !momentum))
          return evaluation.residual[row];
        return cell_load[row];
      };""")
    for index in ("p","u","cell.indices[j]"):
        text=replace(text,"evaluation.residual["+index+"]",
                     "value("+index+")")
    text=replace(text,"double &entry = evaluation.residual[row];","double &entry = value(row);")
    anchor="        value(cell.indices[j]) += slip_load[j];"
    return before+replace(text,anchor,anchor+"""
      for (const auto &[row,load] : cell_load)
        evaluation.residual[row] += load;""")+after


def serial_load(text):
    anchor="    const double scale = load.l2_norm();"
    return replace(text,anchor,"""    if (std::ifstream serial("serial-load.txt"); serial)
      {
        std::map<std::pair<unsigned int,unsigned int>,double> values;
        unsigned int cell_number,shape;
        double entry;
        while (serial>>cell_number>>shape>>entry)
          values[{cell_number,shape}]=entry;
        std::map<Index,double> local;
        for (const auto &[id,cell]:s.cells)
          for (unsigned int j=0;j<cell.indices.size();++j)
            if (s.owned.is_element(cell.indices[j]))
              {
                const double v=values.at({id.get_coarse_cell_id(),j});
                AssertThrow(local.emplace(cell.indices[j],v).first->second==v,ExcInternalError());
              }
        for (const auto i:s.owned)
          load[i]=local.at(i);
        load.compress(VectorOperation::insert);
      }
"""+anchor)


name,transform={"element":("phase_field_fault_assembly.cc",element_rows),
                "same":("fault_stage_linear_solver.cc",serial_load)}[variant]
source=base/name
modified=out/source.name
modified.write_text(transform(source.read_text()))
target=sdk/"CMakeFiles/aspect.exe.release.dir"
command=(target/"link.txt").read_text()
objects={p.name:p for p in base.glob("unity_*_cxx.o")}
assert len(objects)==5
for item in json.loads((sdk/"compile_commands.json").read_text()):
    unit=Path(item["file"])
    name=unit.with_suffix(".o").name
    if unit.parent!=target/"Unity" or name not in objects:
        continue
    obj=objects.pop(name)
    text=(base/unit.name).read_text()
    if str(source) in text:
        copy=out/unit.name
        copy.write_text(replace(text,str(source),str(modified)))
        obj=out/name
        compile_command=item["command"].replace(str(unit),str(copy)).replace(item["output"],str(obj))
        subprocess.run(shlex.split(compile_command),cwd=sdk,check=True)
    command=command.replace(item["output"],str(obj))
assert not objects and len(list(out.glob("*.o")))==1
command=replace(command," -o aspect-release ",f" -o {out}/aspect-release ")
command=command.replace("CMakeFiles/aspect.exe.release.dir/link.d",str(out/"link.d"))
subprocess.run(shlex.split(command),cwd=sdk,check=True)
