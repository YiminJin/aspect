"""Compare a shorter-step late replay with the overlapping nominal trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np

from window import read
from qualification import plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("nominal_parent")
    parser.add_argument("nominal")
    parser.add_argument("short_parent")
    parser.add_argument("short")
    parser.add_argument("--nominal-last-step",type=int)
    parser.add_argument("--write",type=Path)
    parser.add_argument("--plot",type=Path)
    a=parser.parse_args()
    _,t,u=read(a.work/a.nominal,a.work/a.nominal_parent,a.nominal_last_step)
    shorter,q,v=read(a.work/a.short,a.work/a.short_parent)
    # The restored binary must first retry the same pending ASPECT interval.
    # Interpolate midpoint rates only inside both recorded ranges.
    midpoint=(t[:-1]+t[1:])/2
    query=(q[:-1]+q[1:])/2
    finite=(query>=midpoint[0]) & (query<=midpoint[-1])
    common_peak=np.interp(query[finite],midpoint,abs(u[1:,:,4]).max(axis=1))
    common_near=np.interp(query[finite],midpoint,u[1:,35,4])
    fresh_peak=abs(v[1:,:,4]).max(axis=1)[finite]
    fresh_near=v[1:,35,4][finite]
    end=int(np.argmin(abs(t-q[-1])))
    if abs(t[end]-q[-1])>1e-13:
        raise ValueError("The runs must share an accepted physical endpoint")
    match=(midpoint>=q[0]) & (midpoint<=q[-1])
    summary=dict(start_ms=1000*q[0],end_ms=1000*q[-1],nominal_count=int(match.sum()),shorter_count=len(q)-1,
                 nominal_median_dt_us=1e6*np.median(np.diff(t)[match]),shorter_median_dt_us=1e6*np.median(np.diff(q)),
                 nominal_range_dt_us=(1e6*np.array([min(np.diff(t)[match]),max(np.diff(t)[match])])).tolist(),
                 shorter_range_dt_us=(1e6*np.array([min(np.diff(q)),max(np.diff(q))])).tolist(),
                 first_accepted_shorter_dt_us=1e6*(q[1]-q[0]),
                 later_shorter_range_dt_us=(1e6*np.array([min(np.diff(q)[1:]),max(np.diff(q)[1:])])).tolist(),
                 max_paired_peak_difference_percent=100*max(abs(fresh_peak-common_peak)/common_peak),
                 max_paired_near_difference_percent=100*max(abs(fresh_near-common_near)/common_near),
                 last_interpolated_mid_ms=1e3*query[finite][-1],
                 nominal_peak_at_last_interpolated_mid_um_s=1e6*common_peak[-1],
                 shorter_peak_at_last_interpolated_mid_um_s=1e6*fresh_peak[-1],
                 nominal_near_at_last_interpolated_mid_um_s=1e6*common_near[-1],
                 shorter_near_at_last_interpolated_mid_um_s=1e6*fresh_near[-1],
                 max_endpoint_slip_difference_m=max(abs(u[end,:,5]-v[-1,:,5])),
                 max_endpoint_age_difference_s=max(abs(u[end,:,6]-v[-1,:,6])),
                 shorter=shorter)
    if shorter["physical_steps"]<=summary["nominal_count"] or summary["shorter_median_dt_us"]>=summary["nominal_median_dt_us"]:
        raise ValueError("The replay did not take smaller actual timesteps")
    print(json.dumps(summary,indent=2))
    if a.write:
        a.write.write_text(json.dumps(summary,indent=2)+"\n")
    if a.plot:
        fig,(speeds,error)=plt.subplots(2,1,sharex=True,figsize=(7,5),layout="constrained")
        speeds.plot(midpoint[match]*1e3,abs(u[1:,:,4]).max(axis=1)[match]*1e3,"o-",ms=3,
                    mfc="none",label="Standard timestep proposal")
        speeds.plot(query*1e3,abs(v[1:,:,4]).max(axis=1)*1e3,"x",ms=3,
                    label="Quarter-size proposal, 0.08 ms ceiling")
        speeds.set_ylabel("Fastest strip (mm/s)")
        speeds.legend()
        error.axhline(0,color="0.5",lw=.7)
        error.plot(query[finite]*1e3,100*(fresh_peak-common_peak)/common_peak,label="Fastest strip")
        error.plot(query[finite]*1e3,100*(fresh_near-common_near)/common_near,label="Near-tip strip")
        error.set_ylabel("Shorter minus standard (%)")
        error.set_xlabel("Physical midpoint (ms)")
        error.legend()
        fig.savefig(a.plot,dpi=180)


if __name__=="__main__":
    main()
