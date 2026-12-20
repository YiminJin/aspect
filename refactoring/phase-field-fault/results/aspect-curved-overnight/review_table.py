"""One row per freely integrated or pending path with a matched independent reference."""
from collections import defaultdict

from collect import store
from fe_stream import data, read, root, tips
from judgments import bucket, rows


def loading_spread():
    historical = [r for r in read(data/"ramp.csv.gz") if r["run"] == "r4" and r["other"] == "r8"]
    assert len(historical) == 331
    old = {"load_force":max(float(r["f"]) for r in historical),
           "load_speed":max(float(r["V"]) for r in historical),
           "handoff_force":historical[-1]["f"], "handoff_speed":historical[-1]["V"]}
    fine = {}
    for row in rows("load_digest"):
        if row["run"] == "i256" and row["other"] == "i512" and row["scope"] in ("all", "handoff"):
            name = "load" if row["scope"] == "all" else "handoff"
            for field in ("force", "speed"):
                fine[name+"_"+field] = row[field]
    return {"r8":old, "i256":fine, "i512":fine}


def summary():
    loading = loading_spread()
    paths = {r["run"]:r for r in rows("paths")}
    load_cost = {r["run"]:r for r in rows("load_cost") if r["knot"] == 100}
    signals = {r["run"]:r for r in rows("load_signals") if r["knot"] == 100}
    events = {r["run"]:r for r in rows("events") if r["stop"] == tips[0]}
    hulls = {r["source"]:r for r in rows("boxes") if r["n"] == 512}
    linked = bucket("linked", lambda r:r["run"])
    old, = [r for r in read(data/"cost.csv.gz") if r["run"] == "r8"]
    for s in hulls:
        name = s+"_a512"
        raw = defaultdict(list)
        for stage in read(root/f"{s}_test_stage.csv.gz"):
            raw[stage["run"]].append(stage)
        for run, stages in raw.items():
            ref = name if run != name else s+"_q512"
            a, b = paths[run], paths[ref]
            event = events[run]
            post = next(r for p, r in zip(stages, stages[1:]) if float(p["time"]) >= hulls[s]["s1"])
            assert int(post["index"]) > 0
            info = dict(run=run, other=ref, steps=a["steps"], attempts=a["attempts"], retries=a["retry"],
                        elapsed=a["elapsed"], factors=a["factors"], peak=a["max_rate"],
                        change=a["max_rate"]-b["max_rate"], origin=a["origin"], low=event["low"], high=event["high"],
                        start_post=float(stages[int(post["index"])-1]["time"]), end_post=post["time"],
                        R=post["r3689"], S=post["r4086"], growth=event["last_growth"],
                        first=event["first_R"], W=a["external"], Q=a["radiation"]+a["friction"],
                        signed=a["signed"], travel=a["distance"], variation=a["local"], numerical=a["numerical"])
            info.update(release=event["r1"], stop=event["s1"], **loading.get(s, {}))
            if s in load_cost:
                c = load_cost[s]
                info.update(full_seconds=c["elapsed"]+a["elapsed"], full_factors=c["factors"]+a["factors"],
                            full_W=signals[s]["external"]+a["external"],
                            full_Q=a["radiation"]+a["friction"]+signals[s]["radiation"]+signals[s]["friction"])
            if s == "r8":
                info.update(old_ramp_seconds=old["wall"], old_ramp_factors=old["corrections"])
            if linked[run]:
                finest = max(r["factor"] for r in linked[run])
                aligned = [r for r in linked[run] if r["row"] == 3689 and r["other"] == name
                           and r["factor"] == finest and r["net"] > 0]
                if aligned:
                    v = max(aligned, key=lambda r:r["time"])
                    info.update(begin=v["start"], end=v["time"], net=v["net"], actual=v["growth"],
                                deficit=v["net"]-v["growth"], missed=v["missing"],
                                relative=abs(v["growth"]/v["net"]-1))
            yield info


if __name__ == "__main__":
    store("review", summary())
