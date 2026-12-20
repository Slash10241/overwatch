"""Builds an agent for each scene."""
import json, os
from .agent import Agent
from .schema import Frame, Obj, hhmm
from .sim import hero_day, run
from .site import SIM, MEVA
from . import qa
D = os.path.join(os.path.dirname(__file__), "data")

def night(params=None):
    a = Agent(SIM, params); run(hero_day(), a); return a, {}

def video(params=None):
    J = json.load(open(f"{D}/meva.json")); a = Agent(MEVA, params, miss_needed=4)
    for r in J["frames"]:
        a.step(Frame(r["id"], r["t"], r["text"], r["telemetry"], r["visible"], [Obj(**o) for o in r["objects"]], r["flight"], r["img"], r.get("caption", "")))
    return a, {**{k: v for k, v in J.items() if k != "frames"}, "boxes": {r["id"]: r["boxes"] for r in J["frames"]}}

def console(params=None): return Agent(SIM, params), {}
SCENES = {"night": night, "video": video, "console": console}

def state(a, extra, scene):
    al = [{**x.dict()} for x in a.rules.alerts]
    return {"scene": scene, "site": a.site, "params": a.rules.p, "frames": [f.dict() for f in a.frames], "logs": a.logs, "alerts": al, "entities": a.entities(), "coverage": a.coverage(),
            "summary": extra.get("summary") or (qa.summary(a) if a.frames else ""), "summary_by": extra.get("summary_by", "template"), **{k: v for k, v in extra.items() if k not in ("summary", "summary_by")}}
