"""Run one private two-rank granite qualification from the step-2567 parent."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "active-set-replay"))
from replay import ROOT, WORK, run

BASE = ROOT / os.environ.get("GRANITE_FOLLOWUP_DIR","build-granite-active-set-followup")
CASES = {
    "warm-long": (2583, {}),
    "warm-block": (2583, {"GRANITE_TEST_BLOCK": "2569"}),
    "warm-retry": (2570, {"GRANITE_TEST_REJECT": "2569"}),
    "cold-control": (2570, {"GRANITE_TEST_CONTROL": "2569"}),
}


def launch(name):
    last, options = CASES[name]
    if name=="cold-control":
        from attempt_history import attempts
        schedule = {f"GRANITE_CONTROL_DT_{r['step']}":repr(r["dt_s"])
                    for r in attempts(BASE/"warm-retry") if r["outcome"]=="accepted" and r["step"]>2568}
        assert len(schedule)==2
        options = dict(options,**schedule)
    exe = WORK/"aspect-release" if name=="warm-long" else BASE/"solver/aspect-release"
    run(name, "2567", last=last, dest=BASE/name, executable=exe, extra_env=options)
    (BASE/name/"probe-environment.json").write_text(json.dumps(options,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=CASES)
    for name in parser.parse_args().names:
        launch(name)
