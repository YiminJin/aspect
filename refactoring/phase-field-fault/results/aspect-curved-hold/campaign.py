"""The explicit list of retained histories. An interrupted attempt is never a successful block."""
# Each entry gives an absolute marker position in units of the phase length.
passage_windows = {"entryWindow":1.5,"lateWindow":2.0,"outerWindow":2.5}


def series(label,first,last):
    return [f"{label}/{i:02}" for i in range(first,last+1)]


def main_comparisons(first,last):
    return [(f"coarse-{i:02}_fine-{i:02}",f"coarse/{i:02}",f"fine/{i:02}","coarse")
            for i in range(first,last+1)]


def window_comparisons(name,depth):
    tests = []
    for tag,limit in (("even",depth),("shift",1)):
        for i in range(1,limit+1):
            tests.append((f"{name}-{tag}{i}",f"{name}/{tag}{i-1}",f"{name}/{tag}{i}","coarse"))
    for i in range(2):
        tests.append((f"{name}-offset{i}",f"{name}/even{i}",f"{name}/shift{i}","coarse"))
    return tests


def ramp(label,repairs=()):
    # The 36-grid comparison failed in the request that closes its
    # 5.75 microsecond origin. Its complete retry retains that label.
    chain = series(label,1,9)
    for suffix in repairs:
        index = chain.index(f"{label}/{suffix[:2]}")
        chain.insert(index+int(suffix[-1]=="b"),f"{label}/{suffix}")
    return chain


def native_blocks():
    return [f"native/ramp{i:02}" for i in range(34,46)]+["native/free-ramp41","native/free-ramp43"]


# A failed fixed-time comparison is an independent negative control.
# Only the native solver's own event search supplies the 29 µs restart.
failed_match = "native/coarse15"

# Full pairs straddling the peak at 40.5 microseconds.
peak_pairs = {"peakWindow/even0":4,"peakWindow/even1":8,"fine/21":25}


def plan():
    last = 23
    paths = dict(coarse=series("coarse",1,last),fine=series("fine",1,last),
                 mesh48=series("mesh48",10,16),mesh36=series("mesh36",10,12),
                 quad48=series("quad48",10,12),time48=series("time48",10,16),
                 native=[f"native/coarse{i:02}" for i in range(1,15)]
                        +["native/free-coarse15","native/coarse16"])
    loading = dict(mesh48=ramp("mesh48",("07b",)),mesh36=ramp("mesh36",("04a",)),
                   quad48=ramp("quad48",("07b",)),time48=ramp("time48",("07b",)))
    tests = main_comparisons(1,last)
    for a,b in zip(paths["mesh48"],paths["time48"]):
        name = (a+"_"+b).replace("/","-")
        tests.append((name,a,b,"mesh48"))
    for window in ("cornerWindow","switchWindow","longerWindow"):
        tests.extend(window_comparisons(window,3))
    for window in passage_windows:
        tests.extend(window_comparisons(window,2))
    # At the largest late traction difference the second regular
    # split and first displaced split both stopped at the Newton limit.
    tests.append(("peakWindow-even1","peakWindow/even0","peakWindow/even1","coarse"))
    tests.append(("peakWindow-even0_peakWindow-shift0","peakWindow/even0","peakWindow/shift0","coarse"))
    return paths,loading,tests


def histories():
    paths,loading,tests = plan()
    selections = [path for chain in (*paths.values(),*loading.values()) for path in chain]
    selections.extend(item for _,a,b,_ in tests for item in (a,b))
    # The accepted prefix of a failed run is independent evidence. Only
    # its complete replay belongs to the principal trajectory.
    diagnostics = [failed_match,"fine/06a","mesh48/14a","time48/14a","time48/14b",
                   "probes/step32","probes/incoming","probes/graded","probes/wide",
                   "probes/midpoint","probes/secant","probes/root",
                   "peakWindow/even2","peakWindow/shift1"]
    return list(dict.fromkeys(native_blocks()+selections+diagnostics))


def specimens():
    return {(3,6):["coarse/01","coarse/03","fine/03","mesh36/09","mesh36/12",
                   "native/ramp45","native/coarse01","native/coarse07","native/coarse16",
                   "coarse/07","fine/07",
                   "coarse/11","fine/11","coarse/16","fine/16","coarse/23","fine/23"],
            (4,6):["mesh48/09","mesh48/12","mesh48/16","time48/09","time48/12","time48/16"],
            (4,8):["quad48/09","quad48/12"]}


def witnesses():
    return [label for group in specimens().values() for label in group]
