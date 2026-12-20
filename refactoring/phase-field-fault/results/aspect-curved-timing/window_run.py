"""Rediscover entry from each independent incoming TR state."""
import sys
from timing_paths import root, prior
from incoming_ramp import final
from stages import ActivationPlane, partition
from experiment import Run


def run(o,name):
    source,schedule = name.split("_")
    token,_,limit = schedule.partition("-")
    start = (prior/"fe/e64-4/start.npz" if source=="pending" else final(source))
    study = Run(o,name,start,int(limit or 0))
    study.integrate(partition(token,study.old.time))


if __name__=="__main__":
    plane = ActivationPlane()
    for argument in sys.argv[1:]:
        run(plane,argument)
