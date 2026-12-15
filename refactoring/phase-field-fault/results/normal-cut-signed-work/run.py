"""Retain the original mesh, input deck, accepted-state controller and load."""
from pathlib import Path
import sys

prior=Path(__file__).resolve().parent.parent/"nonuniform-normal-cuts"
sys.path.insert(0,str(prior))
__file__=str(prior/"run.py")
source=Path(__file__).read_text()
source=source.replace("args = parser.parse_args()",'''parser.add_argument("--dt",type=float)
parser.add_argument("--corrupt",type=int,choices=(1,2,3))
args = parser.parse_args()''')
source=source.replace("dt = .125 if args.clean else .25",'''dt = args.dt or (.125 if args.clean else .25)
if args.corrupt:
    (case/"corrupt").write_text(str(args.corrupt))''')
exec(compile(source,__file__,"exec"))
