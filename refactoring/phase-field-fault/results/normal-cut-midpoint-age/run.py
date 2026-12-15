"""Generate one fresh private Stage 12D deck using the Stage 12 mesh and load."""
from pathlib import Path
import sys

base=Path(__file__).resolve().parent.parent/"nonuniform-normal-cuts"
sys.path.insert(0,str(base))
__file__=str(base/"run.py")
source=Path(__file__).read_text()
source=source.replace("args = parser.parse_args()",'''parser.add_argument("--old",action="store_true")
parser.add_argument("--projected",action="store_true")
parser.add_argument("--cap",type=float,default=0.)
parser.add_argument("--end",type=float,default=.5)
parser.add_argument("--save",type=int,default=0)
parser.add_argument("--id",type=int,default=1)
parser.add_argument("--budget",type=int,default=7200)
parser.add_argument("--inject",choices=("weight","force","redistribute","bad-check"))
args = parser.parse_args()''')
source=source.replace("dt = .125 if args.clean else .25",'''dt=.5/args.steps
(case/"own").touch()
if not args.old:
    (case/"coupled").touch()
(case/"controller").write_text(f"{dt} {args.cap} {int(args.projected)} {int(args.retry)}\\n")
if args.inject in ("weight","force"):
    (case/"corrupt").write_text("1" if args.inject=="weight" else "2")
elif args.inject:
    (case/args.inject).touch()''')
source=source.replace("set End time = .5","set End time = {args.end}")
source=source.replace("relative increase in time step = 0","relative increase in time step = 35")
source=source[:source.index("subsection Termination criteria")]+"""subsection Time stepping
 set List of model names = section travel
end
"""+source[source.index("subsection Solver parameters"):]
source=source[:source.index("if args.retry:")]+'''if args.save:
    deck+=f"""
subsection Checkpointing
 set Steps between checkpoint = {args.save}
 set Number of checkpoints to keep = 14
end
"""
if args.resume:
    directory=Path("output/restart")/f"{args.id:02d}"
    shutil.copytree(w/args.resume/directory,case/directory)
    deck+=f"""
set Resume computation = true
subsection Checkpointing
 set Resume checkpoint = {args.id}
end
"""
'''+source[source.index('(case/"band.prm")'):]
source=source.replace("timeout=480","timeout=args.budget")
exec(compile(source,__file__,"exec"))
