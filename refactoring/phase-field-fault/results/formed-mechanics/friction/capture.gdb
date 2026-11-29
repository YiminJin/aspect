# Linux x86-64 SysV ABI, unstripped Release executable; break on the entry
# instruction. For a 24-byte returned SectionRoot, rdi supplies the result
# address and rsi points to the six-double RateAndStateFriction instance.
set pagination off
set confirm off
set debuginfod enabled off
start
python
import os
out = open(os.environ["RSF_PROBE_CAPTURE"], "x", buffering=1)
seen = set()
class Capture(gdb.Breakpoint):
    def stop(self):
        def hex_value(expr):
            return float(gdb.parse_and_eval(expr)).hex()
        law = [hex_value("((double*)$rsi)[%d]" % i) for i in range(6)]
        args = [hex_value("$xmm%d.v2_double[0]" % i) for i in range(5)]
        row = " ".join(law + args)
        out.write(row + "\n")
        seen.add(row)
        return len(seen) >= 250
bp = Capture("*_ZNK6aspect13MaterialModel8Rheology20RateAndStateFriction11solve_stripEddddd")
end
continue
