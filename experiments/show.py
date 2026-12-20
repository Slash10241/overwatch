import sys; sys.path.insert(0, ".")
from app.sim import *; from app.schema import hhmm
for cl in (True, False):
    a = Agent(SIM); run(hero_day(), a, closed_loop=cl); print("CLOSED" if cl else "FIXED", len(a.frames), "frames")
    for x in a.rules.alerts: print(" ", x.severity, "|", x.message, "|", x.why)
    if cl:
        for l in a.logs: print("   log", l["text"], l["note"])
        for e in a.entities(): print("   ent", e["label"], [(hhmm(v["start"]), hhmm(v["last"])) for v in e["visits"]], e["status"])
