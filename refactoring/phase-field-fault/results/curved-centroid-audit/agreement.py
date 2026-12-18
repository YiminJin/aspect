"""Independent window and slip-registration checks against both sets of 19B observers."""
from pathlib import Path
import sys

from archive import archived,jobs,table,save
from decide import tags


def check(root,names):
    def index(file):
        return {(r["name"],r["side"],r["tag"]):r for r in table(root/"combined"/file)
                if r.get("order","12")=="12" and r["tag"] in tags}
    windows,samples = index("centroid.csv"),index("samples.csv")
    for n in names:
        gains = table(root/"data"/("parts-"+n+".csv"))
        errors = []
        for r in gains:
            if r["tag"] not in tags:
                continue
            key = n,r["side"],r["tag"]
            c,s = windows[key],samples[key]
            assert int(r["step"])==int(s["step"])
            errors.append(dict(mass_mm2=abs(float(r["mass_mm2"])-1.e6*float(c["mass"])),
                               y_mm=abs(float(r["y_mm"])-float(c["mm"])),
                               us=abs(float(r["us"])-float(s["us"])),
                               fraction=abs(float(r["fraction"])-float(s["alpha"]))))
        assert len(errors)==6
        maxima = {k:max(r[k] for r in errors) for k in errors[0]}
        assert maxima["mass_mm2"]<1.e-6 and maxima["y_mm"]<1.e-5
        assert maxima["fraction"]<1.e-10 and maxima["us"]<1.e-10
        def worst(k):
            return max(float(r[k]) for r in gains)
        yield dict(name=n,**maxima,min_mm2=min(float(r["equal_mm2"]) for r in gains),
                   min_clearance_mm=min(float(r["clearance_mm"]) for r in gains),
                   max_support_mm=worst("support_bound_mm"),
                   **{k:worst(k) for k in ("closure","variance_error","err_y_mm","err_even_y",
                                           "err_normal","err_window","err_odd","err_curvature")})


if __name__=="__main__":
    root = Path(sys.argv[1])
    save(root/"review/agreement.csv",list(check(root,archived+list(jobs.values()))))
