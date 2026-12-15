"""Reuse the Stage 12 input generator. Each case starts in an absent directory."""
from pathlib import Path
import sys

prior=Path(__file__).resolve().parent.parent/"nonuniform-normal-cuts"
sys.path.insert(0,str(prior))
__file__=str(prior/"run.py")
source=Path(__file__).read_text()
source=source.replace("args = parser.parse_args()",'''parser.add_argument("--dt",type=float)
parser.add_argument("--own",action="store_true")
parser.add_argument("--warm",action="store_true")
parser.add_argument("--inject",choices=("weight","force","redistribute","bad-check","flux","lift"))
args = parser.parse_args()''')
source=source.replace("dt = .125 if args.clean else .25",'''dt=args.dt or (.125 if args.clean else .25)
for name in ("own","warm"):
    if getattr(args,name):
        (case/name).touch()
error=args.inject
if error in ("weight","force"):
    (case/"corrupt").write_text("1" if error=="weight" else "2")
elif error in ("redistribute","bad-check"):
    (case/error).touch()''')
source=source.replace("if args.retry:",'''if error in ("flux","lift"):
    value="1e-6*x" if error=="flux" else "1e-6"
    deck+=f"""
subsection Boundary velocity model
 subsection Function
  set Function expression = {value};0
 end
end
"""
if args.retry:''')
exec(compile(source,__file__,"exec"))
