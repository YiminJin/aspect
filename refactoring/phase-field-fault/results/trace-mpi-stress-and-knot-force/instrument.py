"""Create diagnostic-only copies of the three production translation units and link a separate executable."""
from pathlib import Path
import sys,json,shlex,subprocess
from concurrent.futures import ThreadPoolExecutor

root=Path.cwd()
w,b=map(lambda p:Path(p).resolve(),sys.argv[1:3])
w.mkdir(exist_ok=True,parents=True)
def replace(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)

dg=root/'source/simulator/solver/dg_transport.cc'
coh=root/'source/material_model/phase_field_fault/cohesive_curve_history.cc'
mech=root/'source/simulator/solver/phase_field_fault_assembly.cc'
# Each record contains native-endian binary64, including the small integer physical identifiers.
def output(tag, sim='sim'):
    return f'std::ofstream {tag}({sim}.get_output_directory()+"{tag}-"+std::to_string(Utilities::MPI::this_mpi_process({sim}.get_mpi_communicator()))+".bin",std::ios::binary);'
def emit(stream,expr):
    return '{const double entry=('+expr+'); '+stream+'.write(reinterpret_cast<const char *>(&entry),sizeof(entry));}'
def tensor(stream,var):
    return ''.join(emit(stream,var+'['+str(i)+']['+str(j)+']') for i,j in ((0,0),(1,1),(2,2),(0,1)))

s=mech.read_text()
s=replace(s,'    Evaluation evaluation;', '''    std::ofstream recovery;
    if (publish)
      recovery.open(sim.get_output_directory()+"recovery-"+std::to_string(Utilities::MPI::this_mpi_process(comm))+".bin",std::ios::binary);
    Evaluation evaluation;''')
s=replace(s,'              evaluation.candidate.cells[id].push_back(endpoint_state);', '''
              '''+''.join(emit('recovery',e) for e in ('id.get_coarse_cell_id()','q','point.position[0]','point.position[1]','trial.phase','response.rate'))+
          ''.join(tensor('recovery',v) for v in ('old.stress','trial.strain_increment','endpoint_state.stress'))+'''
              evaluation.candidate.cells[id].push_back(endpoint_state);''')
s=replace(s,'    Evaluation evaluation;', '''    if (publish)
      {
        '''+output('kinematics')+'''
        const auto &fe=sim.get_fe();
        const auto &vel=sim.introspection().extractors.velocities;
        for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            {
              const auto &rule=material.native_quadrature(cell->id());
              FEValues<2> values(sim.get_mapping(),fe,rule,update_values|update_gradients);
              values.reinit(cell);
              std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
              cell->get_dof_indices(ids);
              for (unsigned int q=0;q<rule.size();++q)
                {
                  Tensor<1,2> u;
                  Tensor<2,2> grad;
                  for (unsigned int j=0;j<ids.size();++j)
                    if (ids[j]<nv)
                      {
                        u+=stage_fields[ids[j]]*values[vel].value(j,q);
                        grad+=stage_fields[ids[j]]*values[vel].gradient(j,q);
                      }
                  '''+''.join(emit('kinematics',e) for e in ('cell->id().get_coarse_cell_id()','q','u[0]/h','u[1]/h','grad[0][0]/h','grad[0][1]/h','grad[1][0]/h','grad[1][1]/h'))+'''
                }
            }
      }
    Evaluation evaluation;''')
sources={mech:s}

s=coh.read_text()
s=replace(s,'        auto strain = project_mobile_strain(stress_fields[0],source,fields,start);','''        auto strain = project_mobile_strain(stress_fields[0],source,fields,start);
        if (!outgoing)
          {
            '''+output('subcell','simulator')+'''
            for (const auto &[id,points] : native_remainder)
              for (unsigned int q=0;q<points.size();++q)
                {'''+emit('subcell','id.get_coarse_cell_id()')+emit('subcell','q')+emit('subcell','points[q][1]-points[q][0]')+'''}
          }''')
sources[coh]=s

s=dg.read_text()
start='          packed = advance(sim,op,std::move(packed),parcel_boundary,'
s=replace(s,start,'''          const auto save=[&](const std::string &name,const auto &map)
          {
            std::ofstream out(sim.get_output_directory()+name+"-"+std::to_string(Utilities::MPI::this_mpi_process(sim.get_mpi_communicator()))+".bin",std::ios::binary);
            for (const auto &[id,values]:map)
              for (unsigned int j=0;j<values.size();++j)
                {
                  '''+emit('out','id.get_coarse_cell_id()')+emit('out','j')+'''
                  for (unsigned int c=0;c<6;++c) '''+emit('out','values[j][c]')+'''
                }
            AssertThrow(out.good(), ExcMessage("Invalid diagnostic output"));
          };
          save(source_stress?"recovered_dg":"incoming_dg",packed);
          if (source_stress)
            {
              '''+output('flow')+'''
              const auto &fe=sim.get_fe();
              std::vector<types::global_dof_index> ids(fe.n_dofs_per_cell());
              for (const auto &cell:sim.get_dof_handler().active_cell_iterators())
                if (cell->is_locally_owned())
                  {
                    cell->get_dof_indices(ids);
                    '''+''.join(emit('flow',e) for e in ('cell->id().get_coarse_cell_id()','cell->vertex(0)[0]','cell->vertex(0)[1]','cell->vertex(3)[0]','cell->vertex(3)[1]'))+'''
                    for (unsigned int c=0;c<2;++c)
                      for (unsigned int j=0;j<9;++j)
                        '''+emit('flow','accepted[ids[fe.component_to_system_index(sim.introspection().component_indices.velocities[c],j)]]')+'''
                  }
              flow.close();
              // Reload the canonical whole-mesh data by cell and local basis id.
              // Each partition retains owned rows; advance() exchanges the ghosts at every RK stage.
              const std::string canonical=std::getenv("TRACE_CANONICAL");
              std::ifstream in(canonical+"/recovered_dg-0.bin",std::ios::binary);
              AssertThrow(in.is_open(),ExcMessage("Missing canonical recovered DG map"));
              auto common=packed;
              std::size_t loaded=0;
              std::array<double,8> record;
              while (in.read(reinterpret_cast<char *>(record.data()),sizeof(record)))
                {
                  const CellId id(static_cast<types::coarse_cell_id>(record[0]),std::vector<std::uint8_t>{});
                  if (auto cell=common.find(id);cell!=common.end())
                    {
                      for (unsigned int c=0;c<6;++c) cell->second.at(static_cast<unsigned int>(record[1]))[c]=record[c+2];
                      ++loaded;
                    }
                }
              AssertThrow(loaded==9*common.size(),ExcMessage("Incomplete canonical map"));
              save("common_input",common);
              common=advance(sim,op,std::move(common),parcel_boundary,
                             std::array<std::string,6>{{"xx","yy","xy","strain xx","strain yy","strain xy"}},
                             start_time,duration,false,steps);
              save("common_output",common);
            }
'''+start)
s=replace(s,'          for (auto &[id, stress] : result)','          if (source_stress) save("original_output",packed);\n          for (auto &[id, stress] : result)')
# Capture the actual bounded scalar source at the first incoming RK step.
pos=s.index('      return advance(',s.index('CellScalar transport_scalar_leg'))
# Read the same owned coefficients at the interface whether or not the source has nodal support points.
s=s[:pos]+'''      if (bounded && start_time==0.)
        {
          '''+output('parent_phase')+'''
          const auto coeff=read_owned_coefficients<double>(sim,std::array<unsigned int,1>{{field}},source,dg.n_dofs_per_cell());
          for (const auto &[id,v]:coeff)
            for (unsigned int j=0;j<v.size();++j)
              {'''+emit('parent_phase','id.get_coarse_cell_id()')+emit('parent_phase','j')+emit('parent_phase','v[j]')+'''}
        }
'''+s[pos:]
s=replace(s,'        if (steps == 0)', '''        if constexpr (std::is_same_v<Value,double>)
          if (bounded && start_time==0.)
            {
              '''+output('limited_phase')+'''
              for (const auto &[id,v]:parent)
                for (unsigned int j=0;j<v.size();++j)
                  {'''+emit('limited_phase','id.get_coarse_cell_id()')+emit('limited_phase','j')+emit('limited_phase','v[j]')+'''}
            }
        if (steps == 0)''')
s=replace(s,'          const Exterior<2> parcel_boundary','''          std::ofstream inlet;
          if (source_stress)
            inlet.open(sim.get_output_directory()+"inlet-"+std::to_string(Utilities::MPI::this_mpi_process(sim.get_mpi_communicator()))+".bin",std::ios::binary);
          const Exterior<2> parcel_boundary''')
s=replace(s,'              return true;\n            }, boundary.first_field_name', '''              if (source_stress)
                {'''+''.join(emit('inlet',e) for e in ('id','point[0]','point[1]','time'))+'''
                  for (unsigned int c=0;c<6;++c) '''+emit('inlet','values[c]')+'''}
              return true;
            }, boundary.first_field_name''')
sources[dg]=s
for p,s in sources.items():
    (w/p.name).write_text('#include <fstream>\n'+s)
commands=json.loads((b/'compile_commands.json').read_text())
jobs=[]
for c in commands:
    u=Path(c['file'])
    if 'aspect.exe.release.dir' not in str(u) or not u.name.startswith('unity_'): continue
    src=u.read_text()
    updated=src
    for p in sources: updated=updated.replace(str(p),str(w/p.name))
    if src==updated: continue
    shadow=w/u.name
    shadow.write_text(updated)
    args=shlex.split(c['command'])
    i=args.index('-o')+1
    obj=args[i];args[i]=str(w/(u.name+'.o'))
    args[args.index(str(u))]=str(shadow)
    jobs.append((obj,args[i],args))
assert len(jobs)>0
def compile(job): subprocess.run(job[2],cwd=b,check=True)
with ThreadPoolExecutor(max_workers=2) as pool: list(pool.map(compile,jobs))
args=shlex.split((b/'CMakeFiles/aspect.exe.release.dir/link.txt').read_text())
for obj,new,_ in jobs: args[args.index(obj)]=new
args[args.index('-o')+1]=str(w/'aspect-trace')
subprocess.run([a for a in args if '--dependency-file' not in a],cwd=b,check=True)
