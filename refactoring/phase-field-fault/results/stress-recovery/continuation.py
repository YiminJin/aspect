"""Resume the original mature generation with the candidate on one and two ranks."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()/"benchmarks/fixed_fault/curved_mature"))
from check_restart import OBSERVE, check_clocks, compare, run

root = Path(sys.argv[1]).resolve()
out = root/"continuation"
out.mkdir()
prefix = root/"after/history/prefix"
for ranks, clean in ((1, "curved-clean"), (2, "curved-clean-two")):
    resumed = run(f"curved-r{ranks}", prefix/"benchmarks/fixed_fault/curved_mature/curved_mature.prm",
                  [root/"final/ctest/liblayered_moving_fault.release.so"], root=out, prefix=prefix,
                  settings=OBSERVE, ranks=ranks, checkpoint=root/"before/history/mature/curved-seed/output")
    check_clocks(resumed, [2])
    compare(root/"after/history/mature"/clean/"output", resumed, 2, ranks, ranks, exact=ranks == 1)
