"""Monte-Carlo evaluation against simulator ground truth. Writes app/data/experiments.json"""
import sys, json, random, statistics as st; sys.path.insert(0, ".")
from app.sim import *
N = 60
VAR = {"Naive memory, fixed patrol": (False, False), "Coverage-aware memory, fixed patrol": (True, False), "Coverage-aware memory, agent-directed patrol": (True, True)}

def seen_by(actors, ev):
    """actor -> was it ever in view (needed to separate 'drone never saw it' from 'agent got it wrong')"""
    s = {a.key: [] for a in actors}
    for f, _, _ in ev:
        for a in actors:
            k = a.at(f.t)
            if k and k[2] == f.visible[0]: s[a.key].append(f.t)
    return s

def score(day, ca, cl, miss=0, drop=0, need=1, seed=0):
    ag = Agent(SIM, coverage_aware=ca, miss_needed=need); ev = run(day, ag, closed_loop=cl, miss=miss, drop_attr=drop, seed=seed)
    sv = seen_by(day, ev); al = ag.rules.alerts; r = {}
    # visit counting, vehicles seen at least once; truth = real visits during which the drone saw it
    ok = tot = 0
    for a in day:
        if a.key[0] == "v" and sv[a.key]:
            true = sum(any(s[0] <= t < s[1] for t in sv[a.key]) for s in a.steps)
            e = next((e for e in ag.mem.entities.values() if e.label.replace(" pickup", "") == a.what.replace(" pickup", "")), None)
            tot += 1; ok += e is not None and len(e.visits) == true
    r["visits"] = (ok, tot)
    case = next((a for a in day if a.truth == "casing"), None); c = [x for x in al if x.rule == "casing"]
    good = [x for x in c if "Grey sedan" in x.message]
    r["casing"] = (bool(good) and case is not None, case is not None, len(c) - len(good))
    L = [a for a in day if a.truth == "loitering"]; la = [x for x in al if x.rule == "loitering"]; hit, lat, used = 0, [], set()
    for a in L:
        s = a.steps[0]; m = [x for x in la if x.zone == s[2] and s[0] <= x.t <= s[1] + 60 and a.what.split(" in ")[-1] in x.message or (drop and x.zone == s[2] and s[0] <= x.t < s[1])]
        if m: hit += 1; lat.append((m[0].t - s[0]) / 60); used |= {x.id for x in m}
    air = sum(1 for a in L if sum(airborne(t) for t in range(a.steps[0][0], a.steps[0][1], 60)) >= 8)
    r["loiter"] = (hit, len(L), len([x for x in la if x.id not in used]), lat, air)
    I = [a for a in day if a.truth == "intrusion"]
    r["intr"] = (sum(any(x.rule == "intrusion" and a.steps[0][0] <= x.t < a.steps[0][1] for x in al) for a in I), len(I))
    cov = ag.mem.cover; r["stale"] = max(max((b-a)/60 for a, b in zip(v, v[1:])) for v in cov.values())
    return r

def agg(R):
    S = lambda f: sum(f(r) for r in R); lat = [x for r in R for x in r["loiter"][3]]
    tp, fp = S(lambda r: r["loiter"][0]), S(lambda r: r["loiter"][2]); ctp, cfp = S(lambda r: r["casing"][0]), S(lambda r: r["casing"][2])
    pr = lambda a, b: round(100*a/b, 1) if b else None
    return {"visit_accuracy": pr(S(lambda r: r["visits"][0]), S(lambda r: r["visits"][1])), "casing_recall": pr(ctp, S(lambda r: r["casing"][1])), "casing_precision": pr(ctp, ctp+cfp),
     "casing_false_per_day": round(cfp/len(R), 2), "loiter_recall": pr(tp, S(lambda r: r["loiter"][1])), "loiter_precision": pr(tp, tp+fp), "loiter_false_per_day": round(fp/len(R), 3),
     "loiter_latency_min": round(st.median(lat), 1) if lat else None, "loiter_seen_possible": pr(S(lambda r: r["loiter"][4]), S(lambda r: r["loiter"][1])), "intrusion_recall": pr(S(lambda r: r["intr"][0]), S(lambda r: r["intr"][1])), "n_days": len(R)}

if __name__ == "__main__":
    days = [random_day(random.Random(1000+i)) for i in range(N)]; out = {"main": {}, "noise": []}
    for k, (ca, cl) in VAR.items():
        out["main"][k] = agg([score(d, ca, cl, seed=i) for i, d in enumerate(days)]); print(k, out["main"][k])
    for miss in (0, .1, .2):
        for need in (1, 2):
            a = agg([score(d, True, True, miss=miss, need=need, seed=i) for i, d in enumerate(days[:30])]); out["noise"].append({"miss": miss, "looks_needed": need, **a}); print(miss, need, a)
    import app.sim as W; W.airborne = lambda t: True; airborne = W.airborne          # upper bound: e.g. two drones alternating on one dock
    out["always"] = agg([score(d, True, True, seed=i) for i, d in enumerate(days[:30])]); print("always airborne", out["always"])
    json.dump(out, open("app/data/experiments.json", "w"), indent=1)
