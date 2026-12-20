import json, os, secrets
from collections import OrderedDict
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import qa
from .schema import Frame
from .scenes import SCENES, state, D
from .rules import RULES, DEFAULTS

app = FastAPI(title="Drone Security Analyst"); app.add_middleware(GZipMiddleware, minimum_size=1000)
S: OrderedDict[str, dict] = OrderedDict(); HERE = os.path.dirname(__file__)      # one private in-memory agent per visitor

class New(BaseModel): scene: str = "night"; params: dict[str, float] = {}
class Ask(BaseModel): session: str; q: str = Field(max_length=400)
class Inject(BaseModel):
    session: str; time: str = Field(pattern=r"^\d{1,2}:\d{2}$"); zone: str; text: str = Field(min_length=1, max_length=500)
    alt: float = 40; battery: float = 80

def get(s):
    if s not in S: raise HTTPException(404, "Session expired. Reload the page.")
    S.move_to_end(s); return S[s]

@app.post("/api/session")
def new(b: New):
    if b.scene not in SCENES: raise HTTPException(404, "Unknown scene")
    p = {k: max(0, min(v, 120)) for k, v in b.params.items() if k in DEFAULTS}
    for k in ("quiet_start", "quiet_end"):
        if k in p: p[k] = int(p[k]) % 24
    a, extra = SCENES[b.scene](p); sid = secrets.token_urlsafe(12); S[sid] = {"a": a, "extra": extra, "scene": b.scene, "ctx": None}
    while len(S) > 20: S.popitem(last=False)
    return {"session": sid, **state(a, extra, b.scene)}

@app.post("/api/frame")
def frame(b: Inject):
    s = get(b.session); a = s["a"]
    if s["scene"] != "console": raise HTTPException(400, "Frames can only be added in the live console")
    if b.zone not in a.site["zones"]: raise HTTPException(422, "Unknown zone")
    if len(a.frames) >= 500: raise HTTPException(429, "Console is full. Reset it to continue.")
    h, m = map(int, b.time.split(":")); 
    if h > 23 or m > 59: raise HTTPException(422, "Time must be HH:MM")
    t = h*3600 + m*60; last = a.frames[-1].t if a.frames else None
    if last is not None:
        while t < last - 60: t += 86400          # times roll over midnight; frames never go backwards
        t = max(t, last)
    f = Frame(len(a.frames)+1, t, b.text, {"zone": b.zone, "alt": b.alt, "battery": b.battery, "mode": "patrol"}, [b.zone], flight="console")
    logs, al = a.step(f)
    return {"parsed": [o.__dict__ for o in f.objects], "new_logs": logs, "new_alerts": [x.dict() for x in al], "task": a.task, "state": state(a, s["extra"], "console")}

@app.get("/api/search")
def search(session: str, q: str = "", kind: str = "", color: str = "", zone: str = "", t0: float | None = None, t1: float | None = None):
    return get(session)["a"].index.search(q[:200], kind or None, color or None, zone or None, t0, t1)

@app.post("/api/ask")
def ask(b: Ask):
    s = get(b.session); r = qa.answer(b.q, s["a"], s["ctx"])
    if r["plan"].get("intent"): s["ctx"] = r["plan"]
    return r

@app.get("/api/info")
def info():
    try: ex = json.load(open(f"{D}/experiments.json"))
    except FileNotFoundError: ex = {}
    return {"experiments": ex, "rules": {k: dict(zip(("severity","title","desc"), v)) for k, v in RULES.items()}, "llm": os.getenv("LLM_MODEL") if os.getenv("LLM_BASE_URL") else None}

@app.get("/")
def home(): return FileResponse(f"{HERE}/static/index.html", headers={"Cache-Control": "no-cache"})
app.mount("/static", StaticFiles(directory=f"{HERE}/static"))
