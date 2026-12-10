set pagination off
set breakpoint pending on
set disable-randomization off
python
import gdb
class CountReturn(gdb.FinishBreakpoint):
    def stop(self):
        print("MEASURED FGMRES iterations", int(gdb.parse_and_eval("$eax")))
        return False
class CountSteps(gdb.Breakpoint):
    def stop(self):
        caller = gdb.newest_frame().older()
        if caller and "CorrectionSolver" in (caller.name() or ""):
            CountReturn(gdb.newest_frame(), internal=True)
        return False
CountSteps("_ZNK6dealii13SolverControl9last_stepEv", internal=True)
end
run
